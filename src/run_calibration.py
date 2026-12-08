"""Compare raw, Platt and isotonic calibration on strict OULAD folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, hazard, sigmoid
from splits import folds, partitions

EPS = 1e-8


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def fit_logistic(p, y, offset_only=False, ridge=0.0):
    if y.min() == y.max():
        return None
    z = logit(p)
    x = np.ones((len(y), 1)) if offset_only else np.column_stack([np.ones(len(y)), z])
    offset = z if offset_only else np.zeros(len(y))
    beta = np.zeros(x.shape[1])
    penalty = np.diag([0.0] if offset_only else [0.0, ridge])

    def loss(coef):
        linear = offset + x @ coef
        return np.logaddexp(0, linear).sum() - y @ linear + coef @ penalty @ coef / 2

    for _ in range(80):
        fitted = sigmoid(offset + x @ beta)
        gradient = x.T @ (fitted - y) + penalty @ beta
        curvature = x.T @ ((fitted * (1 - fitted))[:, None] * x) + penalty
        if np.linalg.matrix_rank(curvature) < len(beta):
            return None
        step = np.linalg.solve(curvature, gradient)
        if gradient @ step < 1e-8:
            return beta if offset_only or ridge or abs(beta[1]) < 20 else None
        value = loss(beta)
        fraction = 1.0
        while fraction > 1e-8:
            candidate = beta - fraction * step
            if loss(candidate) <= value - 1e-4 * fraction * (gradient @ step):
                beta = candidate
                break
            fraction /= 2
        else:
            return None
    return None


def isotonic(calibration, labels, test):
    unique, index, counts = np.unique(calibration, return_inverse=True, return_counts=True)
    positives = np.bincount(index, weights=labels)
    blocks = []
    for i, (n, events) in enumerate(zip(counts, positives)):
        blocks.append((i, i + 1, n, events))
        while len(blocks) > 1 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append((left[0], right[1], left[2] + right[2], left[3] + right[3]))
    values = np.empty(len(unique))
    for start, end, n, events in blocks:
        values[start:end] = events / n
    return np.interp(test, unique, values)


def reliability(y, p):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.searchsorted(edges[1:-1], p, side="left")
    rows = []
    for number in np.unique(bins):
        selected = bins == number
        rows.append(dict(bin=int(number) + 1, rows=int(selected.sum()), events=int(y[selected].sum()),
                         mean_risk=p[selected].mean(), observed_rate=y[selected].mean(),
                         min_risk=p[selected].min(), max_risk=p[selected].max()))
    return rows


def evaluate(y, p, source):
    brier = np.mean((y - p) ** 2)
    target = y.mean()
    references = [np.mean((y - source) ** 2), target * (1 - target)]
    intercept = fit_logistic(p, y, offset_only=True)
    joint = fit_logistic(p, y)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((y[bins == i] - p[bins == i]).sum()) for i in range(10)) / len(y)
    return dict(brier=brier, source_brier_skill=1 - brier / references[0] if references[0] else np.nan,
                target_brier_skill=1 - brier / references[1] if references[1] else np.nan,
                calibration_intercept=intercept[0] if intercept is not None else np.nan,
                calibration_slope=joint[1] if joint is not None else np.nan, ece_10=ece)


def run(raw, features, prediction_path, output):
    base = load_cohort(raw)
    data = pd.read_csv(features)
    columns = [c for c in data if c not in KEY + [LABEL]]
    joined = data.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY,
                        validate="many_to_one")
    if len(joined) != len(data):
        raise ValueError("Feature cohort mismatch")
    fold_key = ["protocol", "heldout", "seed"]
    original = pd.read_csv(prediction_path, usecols=fold_key + KEY + ["landmark", LABEL, "logistic_hazard"])
    target_groups = original.groupby(fold_key).indices
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    splits = [(p, h, s, t) for p in ("module", "presentation") for h, s, t in folds(base, p)]
    splits += [(f"forward_{p}", "_".join(h), s, t) for p, h, _, s, t in forward_folds(base, bounds, 30) if len(s)]
    rows, curves, predictions = [], [], []
    for protocol, held, source, outer_test in splits:
        test_students = set(base.id_student.iloc[outer_test])
        for seed in SEEDS:
            parts = partitions(base, source, seed)
            fit = joined.loc[joined.registration_index.isin(parts["fit"])]
            cal = joined.loc[joined.registration_index.isin(parts["probability_calibration"])].copy()
            if test_students & set(cal.id_student) or set(cal.id_student) & set(fit.id_student):
                raise ValueError("Calibration partition overlap")
            target = original.iloc[target_groups[protocol, held, seed]].copy()
            cal["raw"] = hazard(fit, cal, columns)
            for day in LANDMARKS:
                c = cal.loc[cal.landmark.eq(day)]
                t = target.loc[target.landmark.eq(day)].copy()
                y = t[LABEL].to_numpy()
                cy = c[LABEL].to_numpy()
                cp = c.raw.to_numpy()
                p = t.logistic_hazard.to_numpy()
                coef = fit_logistic(cp, cy, ridge=0.01)
                if coef is None and cy.min() != cy.max():
                    raise ValueError(f"Cannot fit Platt calibration for {protocol}/{held}/{seed}/{day}")
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                # Keep single-class source splits evaluable with a smoothed constant.
                platt = (sigmoid(coef[0] + coef[1] * logit(p)) if coef is not None
                         else np.full(len(p), (cy.sum() + 0.5) / (len(cy) + 1)))
                outputs = dict(raw=p, platt=platt,
                               isotonic=isotonic(cp, cy, p))
                prevalence = fit.loc[fit.landmark.eq(day), LABEL].mean()
                for method, probability in outputs.items():
                    rows.append(dict(**ident, method=method, at_risk=len(y), events=int(y.sum()),
                                     calibration_events=int(cy.sum()), calibration_rows=len(cy),
                                     platt_constant_fallback=method == "platt" and coef is None, **evaluate(y, probability, prevalence)))
                    curves.extend(dict(**ident, method=method, **row) for row in reliability(y, probability))
                predictions.append(t[fold_key + KEY + ["landmark", LABEL]].assign(**outputs))
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(output / "calibration_fold_metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(output / "reliability_bins.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "calibrated_predictions.csv.gz", index=False)
    measures = ["brier", "source_brier_skill", "target_brier_skill", "calibration_intercept", "calibration_slope", "ece_10"]
    summary = scores.groupby(["protocol", "landmark", "method", "heldout"])[measures].mean()
    summary = summary.groupby(level=[0, 1, 2]).mean()
    summary.to_csv(output / "calibration_macro_metrics.csv")
    print(f"{len(scores):,} fold/seed/landmark/method results")
    print(summary.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.predictions, args.output)


