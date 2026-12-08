"""Compare MLP and logistic scores with paired forward macro AUC intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from forward_intervals import weighted_auc
from run_baselines import LABEL

MODELS = ["mlp_hazard", "logistic_hazard"]
FOLD = ["protocol", "heldout", "landmark"]


def run(mlp_path, logistic_path, output):
    key = FOLD + KEY + [LABEL]
    inputs = key + ["seed"]
    mlp = pd.read_csv(mlp_path, usecols=inputs + MODELS[:1])
    logistic = pd.read_csv(logistic_path, usecols=inputs + MODELS[1:])
    logistic = logistic.loc[logistic.protocol.str.startswith("forward_")]
    joined = mlp.merge(logistic, on=inputs, validate="one_to_one")
    if len(joined) != len(mlp) or len(joined) != len(logistic):
        raise ValueError("Forward baseline prediction rows differ")
    data = joined.groupby(key, as_index=False)[MODELS].mean()
    rng = np.random.default_rng(2026)
    rows = []
    for (protocol, landmark), frame in data.groupby(["protocol", "landmark"]):
        students, inverse = np.unique(frame.id_student, return_inverse=True)
        domains = [(idx, frame.iloc[idx]) for idx in frame.groupby("heldout").indices.values()
                   if frame.iloc[idx][LABEL].nunique() == 2]
        batches = []
        for start in range(0, 1001, 16):
            weight = rng.exponential(size=(min(16, 1001 - start), len(students)))
            if start == 0:
                weight[0] = 1
            domain_auc = []
            for idx, domain in domains:
                y = domain[LABEL].to_numpy()
                domain_auc.append(np.column_stack([
                    weighted_auc(domain[model].to_numpy(), y, weight[:, inverse[idx]]) for model in MODELS
                ]))
            batches.append(np.mean(domain_auc, axis=0))
        estimates = np.concatenate(batches)
        estimates = np.column_stack([estimates, estimates[:, 0] - estimates[:, 1]])
        for comparison, values in zip(MODELS + ["mlp_minus_logistic"], estimates.T):
            lower, upper = np.quantile(values[1:], [.025, .975])
            rows.append(dict(protocol=protocol, landmark=landmark, comparison=comparison,
                             auc=values[0], lower_95=lower, upper_95=upper, domains=len(domains)))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.query("protocol == 'forward_new_module' and landmark == 42").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mlp_predictions", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.mlp_predictions, args.baseline_predictions, args.output)

