"""Complete and consolidate forward AUC intervals for all baseline configurations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN, KEY
from run_baselines import LABEL
from run_first_assessment import FOLD, first_assessment
from tree_intervals import compare

HEURISTICS = ["source_prevalence", "inactivity_7d", "inactivity_14d",
              "overdue_assessment", "first_assessment_non_submission"]
REFERENCE = "logistic_hazard"
FILES = ("forward_auc_intervals.csv", "mlp_auc_intervals.csv", "tree_auc_intervals.csv",
         "boosted_auc_intervals.csv", "sequence_auc_intervals.csv", "cox_auc_intervals.csv")


def run(raw, baselines, output):
    key = FOLD + KEY + [LABEL]
    base = pd.read_csv(baselines / "predictions.csv.gz", usecols=key + [REFERENCE] + HEURISTICS[:-1])
    base = base.loc[base.protocol.str.startswith("forward_")]
    first, earliest = first_assessment(raw)
    joined = base.merge(first, how="left", on=DOMAIN, validate="many_to_one")
    joined = joined.merge(earliest, how="left", on=KEY, validate="many_to_one")
    joined[HEURISTICS[-1]] = (
        joined.date.le(joined.landmark) & ~joined.date_submitted.le(joined.landmark)
    ).astype(int)
    if len(joined) != len(base) or joined.duplicated(key).any():
        raise ValueError("Unmatched heuristic rows")
    output.mkdir(parents=True, exist_ok=True)
    heuristic = compare(joined, HEURISTICS, output / "heuristic_auc_intervals.csv")
    all_intervals = pd.concat([heuristic, *(pd.read_csv(baselines / name) for name in FILES)], ignore_index=True)
    point = pd.read_csv(baselines / "forward_baseline_table.csv")
    index = ["protocol", "landmark", "model"]
    all_intervals = all_intervals.rename(columns={"comparison": "model"})
    results = all_intervals.loc[all_intervals.model.isin(point.model)].copy()
    if results.groupby(index).domains.nunique().gt(1).any():
        raise ValueError("Inconsistent number of evaluable domains")
    grouped = results.groupby(index).auc.agg(["min", "max"])
    if not np.allclose(grouped["min"], grouped["max"]):
        raise ValueError("Duplicate model AUC estimates disagree")
    # Keep the canonical original forward intervals for shared reference models.
    priority = pd.read_csv(baselines / FILES[0]).rename(columns={"comparison": "model"})
    results = pd.concat([priority.loc[priority.model.isin(point.model)], results], ignore_index=True)
    results = results.drop_duplicates(index).rename(columns={
        "auc": "ensemble_auc", "lower_95": "ensemble_auc_lower_95",
        "upper_95": "ensemble_auc_upper_95", "domains": "ensemble_domains_with_auc",
    })
    final = point.merge(results, on=index, validate="one_to_one")
    if len(final) != len(point) or len(results) != len(final):
        raise ValueError("The unified table lacks intervals for some models")
    if not final.domains_with_auc.eq(final.ensemble_domains_with_auc).all():
        raise ValueError("Seed and ensemble domain counts differ")
    final.to_csv(output / "forward_baseline_table_with_intervals.csv", index=False)
    print(f"Verified coverage for {len(final)} protocol/landmark/model rows")
    print(final.query("protocol == 'forward_new_module' and landmark == 42")[
        ["model", "ensemble_auc", "ensemble_auc_lower_95", "ensemble_auc_upper_95"]
    ].sort_values("ensemble_auc", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baselines", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.baselines, args.output)

