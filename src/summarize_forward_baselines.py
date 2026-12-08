"""Generate a single matched table of all completed forward baselines."""
import argparse
from pathlib import Path

import pandas as pd

FILES = (
    "fold_metrics.csv", "first_assessment_fold_metrics.csv", "cox_fold_metrics.csv",
    "mlp_fold_metrics.csv", "tree_fold_metrics.csv", "boosted_fold_metrics.csv", "sequence_fold_metrics.csv",
)
KEY = ["protocol", "heldout", "seed", "landmark"]
METRICS = ["roc_auc", "average_precision", "brier", "brier_skill",
           "precision_at_10pct", "recall_at_10pct", "lift_at_10pct"]


def run(baselines, output):
    data = []
    for name in FILES:
        table = pd.read_csv(baselines / name)
        table = table.loc[table.protocol.str.startswith("forward_")]
        data.append(table.reindex(columns=KEY + ["model", "at_risk", "events"] + METRICS))
    result = pd.concat(data, ignore_index=True)
    if result.duplicated(KEY + ["model"]).any():
        raise ValueError("Duplicate baseline rows")
    grouped = result.groupby(KEY)
    if not grouped.model.nunique().eq(result.model.nunique()).all():
        raise ValueError("Baseline coverage differs")
    if not grouped[["at_risk", "events"]].nunique().eq(1).all().all():
        raise ValueError("Baseline target counts differ")
    keys = ["protocol", "landmark", "model"]
    domain = result.groupby(keys + ["heldout"])[METRICS].mean()
    macro = domain.groupby(level=[0, 1, 2])
    combined = macro.mean().assign(worst_domain_auc=macro.roc_auc.min(),
                                   domains_with_auc=macro.roc_auc.count())
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output)
    print(f"Verified {result.model.nunique()} models across {len(grouped)} matched fold/seed/landmark groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.baselines, args.output)


