"""Evaluate the first scheduled assessment heuristic on saved strict test folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN, KEY
from build_landmarks import assessment_data
from run_baselines import LABEL, metrics

FOLD = ["protocol", "heldout", "seed", "landmark"]


def first_assessment(data):
    schedule, attempts = assessment_data(data)
    dated = schedule.loc[schedule.date.ge(0)].copy()
    first = dated.loc[dated.date.eq(dated.groupby(DOMAIN).date.transform("min"))]
    submissions = attempts.merge(first[["id_assessment"]], on="id_assessment", validate="many_to_one")
    earliest = submissions.groupby(KEY, as_index=False).date_submitted.min()
    return first.groupby(DOMAIN, as_index=False).date.min(), earliest


def run(data, prediction_path, output):
    first, earliest = first_assessment(data)
    columns = KEY + FOLD + [LABEL, "source_prevalence"]
    predictions = pd.read_csv(prediction_path, usecols=columns)
    if predictions.duplicated(KEY + FOLD).any():
        raise ValueError("Duplicate prediction rows")
    predictions = predictions.merge(first, how="left", on=DOMAIN, validate="many_to_one")
    predictions = predictions.merge(earliest, how="left", on=KEY, validate="many_to_one")
    predictions["assessment_due"] = predictions.date.le(predictions.landmark)
    predictions["first_assessment_non_submission"] = (
        predictions.assessment_due & ~predictions.date_submitted.le(predictions.landmark)
    ).astype(int)
    rows = []
    for fold, target in predictions.groupby(FOLD):
        y = target[LABEL].to_numpy()
        score = target.first_assessment_non_submission.to_numpy()
        prevalence = target.source_prevalence.iloc[0]
        if not np.allclose(target.source_prevalence, prevalence, rtol=0, atol=0):
            raise ValueError(f"Inconsistent source prevalence in {fold}")
        rows.append(dict(zip(FOLD, fold), model="first_assessment_non_submission",
                         at_risk=len(target), events=int(y.sum()),
                         assessment_due_rows=int(target.assessment_due.sum()),
                         flagged_rows=int(score.sum()), **metrics(y, score, False, prevalence)))
    result = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "first_assessment_fold_metrics.csv", index=False)
    measures = ["roc_auc", "average_precision", "precision_at_10pct", "recall_at_10pct", "lift_at_10pct"]
    domains = result.groupby(["protocol", "landmark", "heldout"])[measures].mean()
    grouped = domains.groupby(level=[0, 1])
    summary = grouped.mean().assign(
        worst_domain_auc=grouped.roc_auc.min(), domains_with_auc=grouped.roc_auc.count(),
        domains_with_first_assessment_due=result.assign(due=result.assessment_due_rows.gt(0))
        .groupby(["protocol", "landmark", "heldout"]).due.any().groupby(level=[0, 1]).sum(),
    )
    summary.to_csv(output / "first_assessment_macro_metrics.csv")
    print(f"{len(predictions):,} prediction rows and {len(result):,} fold/seed/landmark groups")
    print(summary.loc["forward_new_module"].round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.predictions, args.output)

