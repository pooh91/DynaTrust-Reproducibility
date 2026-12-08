"""Compare prespecified score-free feature subsets on matched forward folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, hazard, metrics
from splits import partitions
from tree_intervals import compare

REQUIRED = {"landmark", "vle_days_since_last_activity", "vle_no_activity_since_start",
            "vle_inactive_7d", "vle_inactive_14d", "has_overdue_assessment"}
ASSESSMENT_FEATURES = {"assessment_attempts", "assessments_due", "overdue_assessments",
                            "has_overdue_assessment"}


def feature_sets(columns):
    if not (REQUIRED | ASSESSMENT_FEATURES).issubset(columns):
        raise ValueError("Expected feature columns missing")
    return {
        "all_score_free": columns,
        "vle_only": [c for c in columns if c == "landmark" or c.startswith(("vle_", "pre_course_vle_"))],
        "assessment_only": [c for c in columns if c in ASSESSMENT_FEATURES or c == "landmark"],
        "no_weekly": [c for c in columns if not c.startswith("vle_week_")],
        "no_pre_course": [c for c in columns if not c.startswith("pre_course_")],
        "no_recency": [c for c in columns if c not in {"vle_days_since_last_activity", "vle_no_activity_since_start"}],
        "minimal_heuristic_features": [c for c in columns if c in REQUIRED],
    }


def run(raw, feature_path, predictions, output, intervals=False):
    base = load_cohort(raw)
    frame = pd.read_csv(feature_path)
    sets = feature_sets([c for c in frame if c not in KEY + [LABEL]])
    data = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Landmark features failed cohort join")
    fields = ["logistic_hazard", "logistic_no_pre_course"]
    keys = ["protocol", "heldout", "seed"] + KEY + ["landmark", LABEL]
    original = pd.read_csv(predictions, usecols=keys + fields)
    original = original.loc[original.protocol.str.startswith("forward_")].set_index(keys)
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    rows = []
    paired = []
    for protocol, domain, _, source, test in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        name, held = f"forward_{protocol}", "_".join(domain)
        target = data.loc[data.registration_index.isin(test)]
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            train = data.loc[data.registration_index.isin(fit)]
            reference = original.reindex(target.assign(protocol=name, heldout=held, seed=seed).set_index(keys).index)
            if reference.isna().any().any():
                raise ValueError("Missing matched baseline predictions")
            prevalence = train.groupby("landmark")[LABEL].mean()
            paired_target = target[KEY + ["landmark", LABEL]].assign(protocol=name, heldout=held, seed=seed)
            for variant, predictors in sets.items():
                p = hazard(train, target, predictors)
                existing = {"all_score_free": "logistic_hazard", "no_pre_course": "logistic_no_pre_course"}.get(variant)
                if existing and not np.allclose(p, reference[existing], rtol=1e-7, atol=1e-10):
                    raise ValueError(f"{variant} does not reproduce for {name}/{held}/{seed}")
                if intervals:
                    paired_target["logistic_hazard" if variant == "all_score_free" else variant] = p
                for day in LANDMARKS:
                    select = target.landmark.eq(day).to_numpy()
                    y = target.loc[select, LABEL].to_numpy()
                    rows.append(dict(protocol=name, heldout=held, seed=seed, landmark=day, variant=variant,
                                     predictors=len(predictors), at_risk=len(y), events=int(y.sum()),
                                     **metrics(y, p[select], True, prevalence.loc[day])))
            if intervals:
                paired.append(paired_target)
    result = pd.DataFrame(rows)
    ident = ["protocol", "landmark", "variant", "predictors"]
    values = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    macro = result.groupby(ident + ["heldout"])[values].mean().groupby(level=[0, 1, 2, 3]).mean()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "ablation_fold_metrics.csv", index=False)
    macro.to_csv(output / "ablation_macro_metrics.csv")
    pd.DataFrame([dict(variant=name, predictors=len(columns), position=i, predictor=column)
                  for name, columns in sets.items() for i, column in enumerate(columns, 1)]).to_csv(
        output / "ablation_feature_sets.csv", index=False,
    )
    if intervals:
        variants = [name for name in sets if name != "all_score_free"]
        estimates = compare(pd.concat(paired, ignore_index=True), variants, output / "ablation_paired_auc_intervals.csv")
        if len(estimates) != 156:
            raise ValueError("Incomplete paired ablation intervals")
    print(f"{len(result):,} matched ablation runs")
    print(macro.xs(("forward_new_module", 42)).round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--intervals", action="store_true")
    args = parser.parse_args()
    run(args.data, args.features, args.predictions, args.output, args.intervals)


