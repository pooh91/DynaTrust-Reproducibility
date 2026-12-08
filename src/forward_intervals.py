"""Student-clustered intervals for forward-fold macro ROC AUC."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY

MODELS = ["logistic_hazard", "recency", "logistic_no_pre_course"]
LABEL = "withdrawal_next_7_days"


def weighted_auc(score, y, weights):
    order = np.argsort(score)
    ordered = score[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    weight = weights[:, order]
    positives = np.add.reduceat(weight * y[order], starts, axis=1)
    negatives = np.add.reduceat(weight * (1 - y[order]), starts, axis=1)
    numerator = (positives * (negatives.cumsum(axis=1) - negatives / 2)).sum(axis=1)
    denominator = positives.sum(axis=1) * negatives.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(weight), np.nan), where=denominator > 0)


def run(predictions, output, replicates):
    keys = ["protocol", "heldout", "landmark"] + KEY + [LABEL]
    data = pd.read_csv(predictions, usecols=keys + MODELS)
    data = data.loc[data.protocol.str.startswith("forward_")].groupby(keys, as_index=False)[MODELS].mean()
    rng = np.random.default_rng(2026)
    rows = []
    for (protocol, day), frame in data.groupby(["protocol", "landmark"]):
        _, indices = np.unique(frame.id_student, return_inverse=True)
        domains = [(positions, frame.iloc[positions]) for positions in frame.groupby("heldout").indices.values()
                   if frame.iloc[positions][LABEL].nunique() == 2]
        draws = []
        for start in range(0, replicates + 1, 16):
            count = min(16, replicates + 1 - start)
            cluster_weights = rng.exponential(size=(count, indices.max() + 1))
            if start == 0:
                cluster_weights[0] = 1
            aucs = []
            for positions, domain in domains:
                weights = cluster_weights[:, indices[positions]]
                y = domain[LABEL].to_numpy()
                aucs.append(np.column_stack([weighted_auc(domain[m].to_numpy(), y, weights) for m in MODELS]))
            # Positive Bayesian bootstrap weights preserve the evaluable domain set.
            matrix = np.stack(aucs)
            draws.append(matrix.mean(axis=0))
        values = np.concatenate(draws)
        contrasts = np.column_stack([values, values[:, 0] - values[:, 1], values[:, 0] - values[:, 2]])
        labels = MODELS + ["logistic_minus_recency", "logistic_minus_no_pre_course"]
        for model, samples in zip(labels, contrasts.T):
            retained = samples[1:][np.isfinite(samples[1:])]
            lower, upper = np.quantile(retained, [.025, .975])
            rows.append(dict(protocol=protocol, landmark=day, comparison=model, auc=samples[0],
                             lower_95=lower, upper_95=upper, domains=len(domains), valid_replicates=len(retained)))
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    run(args.predictions, args.output, args.replicates)


