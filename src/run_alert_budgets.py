"""Compare matched alert budgets on the saved OULAD baseline predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN, KEY
from run_baselines import LABEL
from run_first_assessment import FOLD, first_assessment

BUDGETS = (1, 2, 5, 10, 20)
MODELS = (
    "source_prevalence", "recency", "inactivity_7d", "inactivity_14d",
    "overdue_assessment", "first_assessment_non_submission", "logistic_hazard", "cox_landmark",
)


def alert_counts(y, score):
    order = np.argsort(-score)
    score, y = score[order], y[order]
    ends = np.r_[np.flatnonzero(score[1:] != score[:-1]) + 1, len(y)]
    captured = np.r_[0, np.cumsum(y)[ends - 1]]
    starts = np.r_[0, ends[:-1]]
    for percent in BUDGETS:
        alerts = (percent * len(y) + 99) // 100
        boundary = np.searchsorted(ends, alerts)
        fraction = (alerts - starts[boundary]) / (ends[boundary] - starts[boundary])
        events = captured[boundary] + fraction * (captured[boundary + 1] - captured[boundary])
        yield percent, alerts, events


def run(raw, baseline_dir, output):
    keys = KEY + FOLD + [LABEL]
    data = pd.read_csv(baseline_dir / "predictions.csv.gz", usecols=keys + list(MODELS[:5]) + ["logistic_hazard"])
    cox = pd.read_csv(baseline_dir / "cox_predictions.csv.gz", usecols=keys + ["cox_landmark"])
    pd.testing.assert_frame_equal(data[keys], cox[keys])
    data["cox_landmark"] = cox.cox_landmark
    del cox
    first, earliest = first_assessment(raw)
    data = data.merge(first, how="left", on=DOMAIN, validate="many_to_one")
    data = data.merge(earliest, how="left", on=KEY, validate="many_to_one")
    data["first_assessment_non_submission"] = (
        data.date.le(data.landmark) & ~data.date_submitted.le(data.landmark)
    ).astype(int)
    rows = []
    for key, target in data.groupby(FOLD):
        y = target[LABEL].to_numpy()
        n_events = y.sum()
        identifiers = dict(zip(FOLD, key))
        for model in MODELS:
            for budget, alerts, captured in alert_counts(y, target[model].to_numpy()):
                rows.append(dict(**identifiers, model=model, budget_pct=budget, at_risk=len(y),
                                 events=n_events, alerts=alerts, events_captured=captured,
                                 precision=captured / alerts,
                                 recall=captured / n_events if n_events else np.nan,
                                 lift=captured / alerts / (n_events / len(y)) if n_events else np.nan,
                                 reviews_per_event=alerts / captured if captured else np.nan))
    result = pd.DataFrame(rows)
    check = result.loc[result.budget_pct.eq(10) & result.model.isin(MODELS[:5] + ("logistic_hazard",))]
    reference = pd.read_csv(baseline_dir / "fold_metrics.csv")
    index = FOLD + ["model"]
    compare = check.merge(reference[index + ["precision_at_10pct"]], on=index, validate="one_to_one")
    if len(compare) != len(check) or not np.allclose(compare.precision, compare.precision_at_10pct):
        raise ValueError("Ten-percent metrics failed to reproduce")
    group_keys = ["protocol", "landmark", "model", "budget_pct"]
    measures = ["alerts", "events_captured", "precision", "recall", "lift", "reviews_per_event"]
    domain = result.groupby(group_keys + ["heldout"])[measures].mean()
    macro = domain.groupby(level=list(range(len(group_keys)))).mean()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "alert_budget_folds.csv", index=False)
    macro.to_csv(output / "alert_budget_macro.csv")
    print(f"{len(result):,} matched evaluations; the 10% baseline precision reproduced")
    print(macro.xs(("forward_new_module", 42, 10), level=["protocol", "landmark", "budget_pct"]).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baselines", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.baselines, args.output)

