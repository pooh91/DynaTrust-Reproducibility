"""Fit score-free logistic hazard and evaluate fixed heuristic baselines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from splits import folds, partitions

LABEL = "withdrawal_next_7_days"


def hazard(train, target, columns):
    x = train[columns].to_numpy(dtype=float)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    y = train[LABEL].to_numpy()
    beta = np.zeros(x.shape[1])
    penalty = np.eye(len(beta))
    penalty[0, 0] = 0
    for _ in range(100):
        p = sigmoid(x @ beta)
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + penalty,
                               x.T @ (p - y) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            return sigmoid(beta[0] + ((target[columns].to_numpy() - mean) / scale) @ beta[1:])
    raise ValueError("Logistic fit failed to converge")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def metrics(y, score, probability, prevalence):
    order = np.argsort(-score)
    y, score = y[order], score[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]) + 1, len(y)]
    tp = np.cumsum(y)[ends - 1]
    fp = ends - tp
    positives, negatives = tp[-1], fp[-1]
    previous = np.r_[0, tp[:-1]]
    auc = np.sum(np.diff(np.r_[0, fp]) * (tp + previous) / 2) / (positives * negatives) if positives and negatives else np.nan
    ap = np.sum((tp - previous) * tp / ends) / positives if positives else np.nan
    budget = int(np.ceil(.1 * len(y)))
    boundary = np.searchsorted(ends, budget)
    before = np.r_[0, ends[:-1]][boundary]
    caught = previous[boundary] + (tp[boundary] - previous[boundary]) * (budget - before) / (ends[boundary] - before)
    reference = np.mean((y - prevalence) ** 2)
    brier = np.mean((y - score) ** 2) if probability else np.nan
    return dict(roc_auc=auc, average_precision=ap, brier=brier,
                brier_skill=1 - brier / reference if reference else np.nan,
                precision_at_10pct=caught / budget,
                recall_at_10pct=caught / positives if positives else np.nan,
                lift_at_10pct=(caught / budget) / (positives / len(y)) if positives else np.nan)


def run(raw, features, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    no_pre = [c for c in columns if not c.startswith("pre_course_")]
    data = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid feature join")
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    splits = [(p, h, s, t) for p in ("module", "presentation") for h, s, t in folds(base, p)]
    splits += [(f"forward_{p}", "_".join(h), s, t) for p, h, _, s, t in forward_folds(base, bounds, 30) if len(s)]
    rows, predictions = [], []
    for protocol, held, source, test in splits:
        target = data.loc[data.registration_index.isin(test)].copy()
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            train = data.loc[data.registration_index.isin(fit)]
            if set(train.id_student) & set(target.id_student):
                raise ValueError("Student overlap")
            target["logistic_hazard"] = hazard(train, target, columns)
            target["logistic_no_pre_course"] = hazard(train, target, no_pre)
            for day in LANDMARKS:
                t = target.loc[target.landmark.eq(day)]
                y = t[LABEL].to_numpy()
                prevalence = train.loc[train.landmark.eq(day), LABEL].mean()
                if not len(t) or pd.isna(prevalence):
                    raise ValueError(f"Missing rows for {protocol}/{held}/{seed}/{day}")
                scores = {
                    "source_prevalence": np.full(len(t), prevalence),
                    "recency": t.vle_days_since_last_activity.to_numpy(),
                    "inactivity_7d": t.vle_inactive_7d.to_numpy(),
                    "inactivity_14d": t.vle_inactive_14d.to_numpy(),
                    "overdue_assessment": t.has_overdue_assessment.to_numpy(),
                    "logistic_hazard": t.logistic_hazard.to_numpy(),
                    "logistic_no_pre_course": t.logistic_no_pre_course.to_numpy(),
                }
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                for model, score in scores.items():
                    probability = model.startswith("logistic") or model == "source_prevalence"
                    rows.append(dict(**ident, model=model, at_risk=len(t), events=int(y.sum()),
                                     **metrics(y, score, probability, prevalence)))
                predictions.append(t[KEY + [LABEL]].assign(**ident, **scores))
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv.gz", index=False)
    by_domain = result.drop(columns=["seed", "events", "at_risk"]).groupby(
        ["protocol", "landmark", "model", "heldout"],
    ).mean()
    group = by_domain.groupby(level=[0, 1, 2])
    summary = group.mean().assign(worst_domain_auc=group.roc_auc.min(),
                                  domains_with_auc=group.roc_auc.count())
    summary.to_csv(output / "macro_metrics.csv")
    print(f"{len(splits)} folds and {len(rows)} model/seed/landmark evaluations")
    print(summary.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.output)

