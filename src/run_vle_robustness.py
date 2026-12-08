"""Rebuild VLE features under missing event rows and reduced click counts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, load_cohort
from build_landmarks import assessment_data, features
from run_baselines import LABEL
from run_missing_assessments import LEVELS, evaluate_variants


def daily_scenarios(data):
    generator = np.random.default_rng(2026)
    daily = []
    columns = KEY + ["date"]
    for chunk in pd.read_csv(data / "studentVle.csv", usecols=columns + ["sum_click"], chunksize=500_000):
        frame = chunk.loc[chunk.date.le(max(LANDMARKS))].copy()
        click = frame.sum_click.to_numpy()
        missing = generator.random(len(frame))
        thin = click
        for level in LEVELS[1:]:
            thin = generator.binomial(thin, (100 - level) / (110 - level))
            frame[f"missing_{level}"] = np.where(missing >= level / 100, click, 0)
            frame[f"thinned_{level}"] = thin
        daily.append(frame.groupby(columns).sum())
    combined = pd.concat(daily).groupby(level=list(range(len(columns)))).sum().reset_index()
    print(f"Reconstructed {len(combined):,} registration-days for seven VLE scenarios", flush=True)
    return combined


def rebuild(rows, daily, column, schedule, attempts):
    clicks = daily.loc[daily[column].gt(0), KEY + ["date", column]].rename(columns={column: "sum_click"})
    frames = []
    for day, active in rows.groupby("landmark", sort=False):
        features_at_day = features(active, clicks, schedule, attempts, day)
        frames.append(features_at_day)
    rebuilt = pd.concat(frames, ignore_index=True)
    keys = KEY + ["landmark"]
    vle = [name for name in rebuilt if name.startswith(("vle_", "pre_course_vle_"))]
    merged = rows.drop(columns=vle).merge(rebuilt[keys + vle], on=keys, validate="one_to_one")
    if len(merged) != len(rows):
        raise ValueError("VLE reconstruction changed the feature cohort")
    return merged[rows.columns]


def run(raw, feature_path, prediction_path, output):
    frame = pd.read_csv(feature_path)
    base = load_cohort(raw)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    rows = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))),
                       on=KEY, validate="many_to_one")
    if len(rows) != len(frame) or rows.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid feature cohort")
    daily = daily_scenarios(raw)
    schedule, attempts = assessment_data(raw)
    clean = rebuild(rows, daily, "sum_click", schedule, attempts)
    pd.testing.assert_frame_equal(clean, rows)
    for mode in ("missing", "thinned"):
        variants = {0: clean}
        for level in LEVELS[1:]:
            column = f"{mode}_{level}"
            variants[level] = rebuild(rows, daily, column, schedule, attempts)
            total = daily[column].sum()
            print(f"{mode} {level}% retained {total / daily.sum_click.sum():.2%} of all observed clicks", flush=True)
        for lower, upper in zip(LEVELS, LEVELS[1:]):
            assert variants[upper].vle_clicks.le(variants[lower].vle_clicks).all()
            assert variants[upper].pre_course_vle_clicks.le(variants[lower].pre_course_vle_clicks).all()
        evaluate_variants(raw, prediction_path, output, base, rows, columns, variants, f"vle_{mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.predictions, args.output)

