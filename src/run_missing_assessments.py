"""Measure forward-model robustness to missing raw assessment records."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from build_landmarks import assessment_data
from run_baselines import LABEL, hazard, metrics
from splits import partitions

LEVELS = (0, 10, 20, 30)


def rebuild_assessments(frame, attempts):
    result = frame.copy()
    for day in LANDMARKS:
        mask = result.landmark.eq(day)
        index = pd.MultiIndex.from_frame(result.loc[mask, KEY])
        observed = attempts.loc[attempts.date_submitted.le(day)]
        counts = observed.groupby(KEY).id_assessment.nunique()
        completed_due = observed.loc[observed.date.le(day)].groupby(KEY).id_assessment.nunique()
        result.loc[mask, "assessment_attempts"] = counts.reindex(index, fill_value=0).to_numpy()
        overdue = result.loc[mask, "assessments_due"].to_numpy() - completed_due.reindex(index, fill_value=0).to_numpy()
        if (overdue < 0).any():
            raise ValueError("Negative overdue count")
        result.loc[mask, "overdue_assessments"] = overdue
        result.loc[mask, "has_overdue_assessment"] = (overdue > 0).astype(int)
    return result


def run(raw, feature_path, prediction_path, output):
    frame = pd.read_csv(feature_path)
    base = load_cohort(raw)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    rows = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))),
                       on=KEY, validate="many_to_one")
    if len(rows) != len(frame) or rows.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid cohort join")
    _, attempts = assessment_data(raw)
    rng = np.random.default_rng(2026)
    draws = rng.random(len(attempts))
    variants = {}
    for level in LEVELS:
        retained = draws >= level / 100
        variants[level] = rebuild_assessments(rows, attempts.loc[retained])
        print(f"{level}% scenario retained {retained.sum():,}/{len(retained):,} eligible submissions", flush=True)
    pd.testing.assert_frame_equal(variants[0], rows, check_dtype=False)
    inputs = ["assessment_attempts", "overdue_assessments", "has_overdue_assessment"]
    for lower, upper in zip(LEVELS, LEVELS[1:]):
        assert variants[upper].assessment_attempts.le(variants[lower].assessment_attempts).all()
        assert variants[upper].overdue_assessments.ge(variants[lower].overdue_assessments).all()
        pd.testing.assert_frame_equal(variants[lower].drop(columns=inputs), variants[upper].drop(columns=inputs))

    evaluate_variants(raw, prediction_path, output, base, rows, columns, variants, "missing_assessment")


def evaluate_variants(raw, prediction_path, output, base, rows, columns, variants, prefix):
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    ref_keys = ["protocol", "heldout", "seed"] + KEY + ["landmark", LABEL]
    ref = pd.read_csv(prediction_path, usecols=ref_keys + ["logistic_hazard"])
    ref = ref.loc[ref.protocol.str.startswith("forward_")].set_index(ref_keys).logistic_hazard
    results = []
    for protocol, domain, _, source, test in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        protocol = f"forward_{protocol}"
        held = "_".join(domain)
        mask = rows.registration_index.isin(test)
        targets = pd.concat([variant.loc[mask].assign(drop_pct=level) for level, variant in variants.items()],
                            ignore_index=True)
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            train = rows.loc[rows.registration_index.isin(fit)]
            targets["probability"] = hazard(train, targets, columns)
            clean = targets.loc[targets.drop_pct.eq(0)]
            match = clean.assign(protocol=protocol, heldout=held, seed=seed).set_index(ref_keys)
            if not np.allclose(match.probability, ref.reindex(match.index), rtol=1e-7, atol=1e-10):
                raise ValueError(f"Clean predictions do not reproduce: {protocol}/{held}/{seed}")
            source_rates = train.groupby("landmark")[LABEL].mean()
            for (level, day), target in targets.groupby(["drop_pct", "landmark"]):
                y = target[LABEL].to_numpy()
                prob = target.probability.to_numpy()
                results.append(dict(protocol=protocol, heldout=held, seed=seed, landmark=day,
                                    drop_pct=level, at_risk=len(y), events=int(y.sum()),
                                    **metrics(y, prob, True, source_rates.loc[day])))
    result = pd.DataFrame(results)
    keys = ["protocol", "landmark", "drop_pct"]
    values = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    means = result.groupby(keys + ["heldout"])[values].mean().groupby(level=[0, 1, 2]).mean()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / f"{prefix}_fold_metrics.csv", index=False)
    means.to_csv(output / f"{prefix}_macro_metrics.csv")
    print(f"{len(result):,} evaluations with matched clean predictions", flush=True)
    print(means.xs(("forward_new_module", 42)).round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.predictions, args.output)



