"""Audit subgroup outcomes at equal alert workload on forward OULAD folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from run_baselines import LABEL

ATTRIBUTES = ["gender", "age_band", "disability", "region", "imd_band"]
SCORE = "logistic_hazard"
FOLD = ["protocol", "heldout", "landmark"]


def flags(score, fraction=.10):
    order = np.argsort(-score)
    ordered = score[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(score)]
    starts = np.r_[0, ends[:-1]]
    weights = np.clip((fraction * len(score) - starts) / (ends - starts), 0, 1)
    result = np.empty(len(score))
    result[order] = np.repeat(weights, ends - starts)
    return result


def allocate(data, grouping=None):
    if grouping is None:
        return flags(data[SCORE].to_numpy())
    aggregation = np.empty(len(data))
    for indices in data.groupby(grouping).indices.values():
        aggregation[indices] = flags(data[SCORE].iloc[indices].to_numpy())
    return aggregation


def totals(data, alert):
    y = data[LABEL].to_numpy()
    return np.column_stack([np.ones(len(y)), y, alert, alert * y, alert * (1 - y), data[SCORE]])


def rates(values):
    n, events, alerts, tp, fp, risk = values.T
    numerators = np.array([tp, fp, tp, alerts, risk, events, risk - events]).T
    denominators = np.array([events, n - events, alerts, n, n, n, n]).T
    return np.divide(numerators, denominators, out=np.full(numerators.shape, np.nan), where=denominators > 0)


def run(raw, prediction_path, output):
    keys = FOLD + KEY + [LABEL]
    source = pd.read_csv(prediction_path, usecols=keys + [SCORE])
    data = source.loc[source.protocol.str.startswith("forward_")].groupby(keys, as_index=False)[SCORE].mean()
    demographics = pd.read_csv(raw / "studentInfo.csv", usecols=KEY + ATTRIBUTES, na_values=["?"])
    data = data.merge(demographics, on=KEY, how="left", validate="many_to_one", indicator=True)
    if not data._merge.eq("both").all():
        raise ValueError("Missing demographics join")
    data[ATTRIBUTES] = data[ATTRIBUTES].fillna("Missing")
    metrics = ["tpr", "fpr", "precision", "selection_rate", "mean_risk", "event_rate", "risk_minus_event_rate"]
    rows, workloads = [], []
    rng = np.random.default_rng(2026)
    for (protocol, day), frame in data.groupby(["protocol", "landmark"]):
        frame = frame.reset_index(drop=True)
        students, inverse = np.unique(frame.id_student, return_inverse=True)
        pooled = allocate(frame)
        within_domain = allocate(frame, "heldout")
        for attribute in ATTRIBUTES:
            policies = {"pooled": pooled, "within_domain": within_domain,
                        "within_subgroup": allocate(frame, attribute)}
            groups = frame.groupby(attribute).indices
            vectors = {}
            for policy, alert in policies.items():
                if not np.isclose(alert.sum(), len(frame) * .1):
                    raise ValueError("Alert policies must have equal workload")
                values = totals(frame, alert)
                workloads.append(dict(protocol=protocol, landmark=day, attribute=attribute, policy=policy,
                                      registrations=len(frame), expected_alerts=alert.sum(),
                                      events=int(values[:, 1].sum()), events_captured=values[:, 3].sum()))
                # Group rows from the same student before applying bootstrap weights.
                for group, positions in groups.items():
                    local_students, idx = np.unique(inverse[positions], return_inverse=True)
                    sums = np.zeros((len(local_students), values.shape[1]))
                    np.add.at(sums, idx, values[positions])
                    vectors[policy, group] = (local_students, sums)
            samples = {key: [] for key in vectors}
            for start in range(0, 1000, 50):
                weight = rng.exponential(size=(min(50, 1000 - start), len(students)))
                for key, (local, sums) in vectors.items():
                    samples[key].append(rates(weight[:, local] @ sums))
            for (policy, group), (local, sums) in vectors.items():
                point = sums.sum(axis=0)
                draws = np.concatenate(samples[policy, group])
                for i, (metric, estimate) in enumerate(zip(metrics, rates(point[None])[0])):
                    lower, upper = np.quantile(draws[:, i], [.025, .975]) if np.isfinite(estimate) else (np.nan, np.nan)
                    rows.append(dict(protocol=protocol, landmark=day, attribute=attribute, group=group,
                                     policy=policy, metric=metric, estimate=estimate, lower_95=lower, upper_95=upper,
                                     registrations=int(point[0]), students=len(local), events=int(point[1]),
                                     expected_alerts=point[2], expected_events_captured=point[3]))
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    workload = pd.DataFrame(workloads)
    result.to_csv(output / "fairness_subgroup_metrics.csv", index=False)
    workload.to_csv(output / "fairness_policy_workload.csv", index=False)
    print(f"{len(result):,} subgroup metrics; {len(workload)} matched workload summaries")
    print(workload.query("protocol == 'forward_new_module' and landmark == 42 and attribute == 'region'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.predictions, args.output)


