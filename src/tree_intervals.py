"""Compare tree and logistic scores with paired forward macro AUC intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from forward_intervals import weighted_auc
from run_baselines import LABEL

TREES = ["wu_hgb_raw", "wu_hgb_platt", "random_forest"]
REFERENCE = "logistic_hazard"
FOLD = ["protocol", "heldout", "landmark"]


def run(tree_path, logistic_path, output, tree_columns=TREES):
    key = FOLD + KEY + [LABEL]
    inputs = key + ["seed"]
    tree = pd.read_csv(tree_path, usecols=inputs + tree_columns)
    tree = tree.loc[tree.protocol.str.startswith("forward_")]
    logistic = pd.read_csv(logistic_path, usecols=inputs + [REFERENCE])
    logistic = logistic.loc[logistic.protocol.str.startswith("forward_")]
    joined = tree.merge(logistic, on=inputs, validate="one_to_one")
    if len(joined) != len(tree) or len(joined) != len(logistic):
        raise ValueError("Forward baseline prediction rows differ")
    compare(joined, tree_columns, output)


def compare(joined, tree_columns, output):
    models = [REFERENCE, *tree_columns]
    key = FOLD + KEY + [LABEL]
    data = joined.groupby(key, as_index=False)[models].mean()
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
                    weighted_auc(domain[model].to_numpy(), y, weight[:, inverse[idx]]) for model in models
                ]))
            batches.append(np.mean(domain_auc, axis=0))
        estimates = np.concatenate(batches)
        estimates = np.column_stack([estimates, estimates[:, 1:] - estimates[:, :1]])
        for comparison, values in zip(models + [f"{model}_minus_logistic" for model in tree_columns], estimates.T):
            lower, upper = np.quantile(values[1:], [.025, .975])
            rows.append(dict(protocol=protocol, landmark=landmark, comparison=comparison,
                             auc=values[0], lower_95=lower, upper_95=upper, domains=len(domains)))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(result.query("protocol == 'forward_new_module' and landmark == 42").round(4).to_string(index=False))


    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree_predictions", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--models", nargs="+", default=TREES)
    args = parser.parse_args()
    run(args.tree_predictions, args.baseline_predictions, args.output, args.models)





