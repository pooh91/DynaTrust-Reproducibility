"""Fit a separate penalized Cox model at each OULAD landmark."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, metrics
from splits import folds, partitions


def cox(train, target, columns, day):
    x = train[columns].to_numpy(float)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    durations = train.date_unregistration.to_numpy(float) - day
    event = train[LABEL].to_numpy(bool)
    if not event.any() or not np.isin(durations[event], np.arange(1, 8)).all():
        raise ValueError("Invalid seven-day survival events")
    # Censor all non-events at the end of the seventh day.
    durations = np.where(event, durations, 7)
    times, counts = np.unique(durations[event], return_counts=True)

    event_sum = x[event].sum(axis=0)
    penalty = np.eye(x.shape[1])
    beta = np.zeros(x.shape[1])
    order = np.argsort(durations)
    risk_starts = np.searchsorted(durations[order], times)
    x = x[order]

    def objective(coef):
        linear = x @ coef
        offset = linear.max()
        weighted = np.exp(linear - offset)
        totals = np.cumsum(weighted[::-1])[::-1][risk_starts]
        value = counts @ (np.log(totals) + offset) - event_sum @ coef + coef @ coef / 2
        return value, weighted, totals, offset

    for _ in range(100):
        value, weight, totals, _ = objective(beta)
        gradient = beta - event_sum
        hessian = penalty.copy()
        for n, start, total in zip(counts, risk_starts, totals):
            risk = x[start:]
            weights = weight[start:] / total
            expected = weights @ risk
            gradient += n * expected
            hessian += n * (risk.T @ (weights[:, None] * risk) - np.outer(expected, expected))
        step = np.linalg.solve(hessian, gradient)
        if gradient @ step < 1e-9:
            break
        fraction = 1.0
        while fraction > 1e-8:
            candidate = beta - fraction * step
            if objective(candidate)[0] <= value - 1e-4 * fraction * (gradient @ step):
                beta = candidate
                break
            fraction /= 2
        else:
            raise RuntimeError(f"Cox line search failed (Newton decrement squared {gradient @ step:g})")
    else:
        raise RuntimeError("Cox optimizer did not converge")
    _, _, totals, offset = objective(beta)
    baseline = np.sum(counts / totals) * np.exp(-offset)
    eta = ((target[columns].to_numpy(float) - mean) / scale) @ beta
    return -np.expm1(-baseline * np.exp(np.clip(eta, -50, 50)))


def run(raw, features, reference_path, output):
    base = load_cohort(raw)
    data = pd.read_csv(features)
    columns = [c for c in data if c not in KEY + [LABEL, "landmark"]]
    joined = data.merge(base[KEY + ["date_unregistration"]].assign(
        registration_index=np.arange(len(base))), on=KEY, validate="many_to_one")
    joined["date_unregistration"] = pd.to_numeric(joined.date_unregistration)
    if len(joined) != len(data) or joined.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid cohort join")
    indexed = {day: frame for day, frame in joined.groupby("landmark")}
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    splits = [(p, h, s, t) for p in ("module", "presentation") for h, s, t in folds(base, p)]
    splits += [(f"forward_{p}", "_".join(h), s, t) for p, h, _, s, t in forward_folds(base, bounds, 30) if len(s)]
    rows, predictions = [], []
    for protocol, held, source, test in splits:
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            for day in LANDMARKS:
                frame = indexed[day]
                train = frame.loc[frame.registration_index.isin(fit)]
                target = frame.loc[frame.registration_index.isin(test)]
                y = target[LABEL].to_numpy()
                try:
                    probability = cox(train, target, columns, day)
                except RuntimeError as error:
                    raise RuntimeError(f"{protocol}/{held}/{seed}/Day {day}: {error}") from error
                prevalence = train[LABEL].mean()
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                rows.append(dict(**ident, model="cox_landmark", at_risk=len(y), events=int(y.sum()),
                                 **metrics(y, probability, True, prevalence)))
                predictions.append(target[KEY + [LABEL]].assign(**ident, cox_landmark=probability))
    result = pd.DataFrame(rows)
    key = ["protocol", "heldout", "seed", "landmark"]
    counts = ["at_risk", "events"]
    reference = pd.read_csv(reference_path).query("model == 'source_prevalence'")
    pd.testing.assert_frame_equal(result.set_index(key)[counts].sort_index(),
                                  reference.set_index(key)[counts].sort_index())
    prediction = pd.concat(predictions, ignore_index=True)
    if prediction.duplicated(key + KEY).any() or not prediction.cox_landmark.between(0, 1).all():
        raise ValueError("Invalid prediction keys or probabilities")
    domains = result.drop(columns=["seed", *counts]).groupby(
        ["protocol", "landmark", "model", "heldout"],
    ).mean()
    groups = domains.groupby(level=[0, 1, 2])
    summary = groups.mean().assign(worst_domain_auc=groups.roc_auc.min(),
                                   domains_with_auc=groups.roc_auc.count())
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "cox_fold_metrics.csv", index=False)
    summary.to_csv(output / "cox_macro_metrics.csv")
    prediction.to_csv(output / "cox_predictions.csv.gz", index=False)
    print(f"Verified matching cohort counts for {len(result):,} fold/seed/landmark groups")
    print(summary.xs("forward_new_module").round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "reference_metrics", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.reference_metrics, args.output)



