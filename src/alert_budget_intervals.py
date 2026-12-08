"""Student-clustered uncertainty for matched forward-fold alert budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from run_alert_budgets import BUDGETS
from run_baselines import LABEL

MODELS = ["logistic_hazard", "recency"]


def prepare(score, y, student):
    order = np.argsort(-score)
    values = score[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    return student[order], y[order], starts


def draw_alerts(prepared, weights):
    student, y, starts = prepared
    weight = weights[:, student]
    cumulative = np.cumsum(np.add.reduceat(weight, starts, axis=1), axis=1)
    events = np.cumsum(np.add.reduceat(weight * y, starts, axis=1), axis=1)
    previous = np.column_stack((np.zeros(len(weights)), cumulative[:, :-1]))
    previous_events = np.column_stack((np.zeros(len(weights)), events[:, :-1]))
    n = len(y)
    result = []
    for percent in BUDGETS:
        workload = (percent * n + 99) // 100
        capacity = cumulative[:, -1] * (workload / n)
        boundary = (cumulative < capacity[:, None]).sum(axis=1)
        row = np.arange(len(weights))
        before = previous[row, boundary]
        fraction = (capacity - before) / (cumulative[row, boundary] - before)
        captured = previous_events[row, boundary] + fraction * (events[row, boundary] - previous_events[row, boundary])
        precision = captured / capacity
        recall = np.divide(captured, events[:, -1], out=np.full(len(weights), np.nan), where=events[:, -1] > 0)
        result.append(np.column_stack([precision, recall, precision * workload]))
    return np.stack(result, axis=1)


def run(prediction_path, output):
    keys = ["protocol", "heldout", "landmark"] + KEY + [LABEL]
    data = pd.read_csv(prediction_path, usecols=keys + MODELS)
    data = data.loc[data.protocol.str.startswith("forward_")].groupby(keys, as_index=False)[MODELS].mean()
    rng = np.random.default_rng(2026)
    rows = []
    for (protocol, day), frame in data.groupby(["protocol", "landmark"]):
        ids, inverse = np.unique(frame.id_student, return_inverse=True)
        domains = []
        for positions in frame.groupby("heldout").indices.values():
            domain = frame.iloc[positions]
            y = domain[LABEL].to_numpy()
            domains.append([prepare(domain[model].to_numpy(), y, inverse[positions]) for model in MODELS])
        draws = []
        for start in range(0, 1001, 25):
            weights = rng.exponential(size=(min(25, 1001 - start), len(ids)))
            if start == 0:
                weights[0] = 1
            values = [np.stack([draw_alerts(model, weights) for model in domain], axis=1) for domain in domains]
            draws.append(np.nanmean(values, axis=0))
        results = np.concatenate(draws, axis=0)
        results = np.concatenate([results, results[:, :1] - results[:, 1:2]], axis=1)
        for i, model in enumerate(MODELS + ["logistic_minus_recency"]):
            for j, budget in enumerate(BUDGETS):
                for k, metric in enumerate(("precision", "recall", "events_captured")):
                    sample = results[:, i, j, k]
                    low, high = np.quantile(sample[1:], [.025, .975])
                    rows.append(dict(protocol=protocol, landmark=day, model=model, budget_pct=budget,
                                     metric=metric, estimate=sample[0], lower_95=low, upper_95=high))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.query("protocol == 'forward_new_module' and landmark == 42 and budget_pct == 10").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.output)

