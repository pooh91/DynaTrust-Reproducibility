"""Exercise seven-day scoring on a fictional institution with known outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS
from build_landmarks import run as build_landmarks
from run_baselines import LABEL, hazard, metrics


def generate(output):
    rng = np.random.default_rng(20261207)
    output.mkdir(parents=True, exist_ok=True)
    info, registration, clicks, submissions, schedule = [], [], [], [], []
    for course, module in enumerate(("SIM_A", "SIM_B")):
        for index, deadline in enumerate((12, 26, 40)):
            schedule.append((module, "2026J", 10 * course + index, deadline))
        for n in range(1000):
            student = 10_000_000 + course * 1000 + n
            key = (module, "2026J", student)
            start = int(rng.integers(-12, 7))
            disengagement = rng.normal()
            withdrawal = None
            for day in range(max(-14, start), 57):
                if day >= 1 and rng.random() < min(.1, .003 * np.exp(.7 * disengagement)):
                    withdrawal = day
                    break
                count = rng.poisson(np.exp(.65 - .55 * disengagement - .15 * course))
                if count:
                    clicks.append((*key, day, count))
                if day in (12, 26, 40) and rng.random() < 1 / (1 + np.exp(disengagement - .6)):
                    submissions.append((10 * course + (day - 12) // 14, student, day, 0))
            info.append((*key, "Withdrawn" if withdrawal is not None else "Pass"))
            registration.append((*key, start, withdrawal))
    tables = {
        "studentInfo": (info, KEY + ["final_result"]),
        "studentRegistration": (registration, KEY + ["date_registration", "date_unregistration"]),
        "studentVle": (clicks, KEY + ["date", "sum_click"]),
        "assessments": (schedule, KEY[:2] + ["id_assessment", "date"]),
        "studentAssessment": (submissions, ["id_assessment", "id_student", "date_submitted", "is_banked"]),
    }
    for name, (rows, columns) in tables.items():
        pd.DataFrame(rows, columns=columns).to_csv(output / f"{name}.csv", index=False)


def run(source, output):
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "synthetic_inputs"
    generate(raw)
    build_landmarks(raw, output)
    train = pd.read_csv(source)
    target = pd.read_csv(output / "landmark_features.csv.gz")
    if set(train.id_student) & set(target.id_student):
        raise ValueError("Synthetic and historical student identifiers overlap")
    inputs = [c for c in train if c not in KEY + [LABEL]]
    target["logistic_hazard"] = hazard(train, target, inputs)
    source_rates = train.groupby("landmark")[LABEL].mean()
    rows = []
    for (module, day), frame in target.groupby(["code_module", "landmark"]):
        y = frame[LABEL].to_numpy()
        ref = source_rates.loc[day]
        scores = {
            "logistic_hazard": frame.logistic_hazard.to_numpy(),
            "source_prevalence": np.full(len(y), ref),
            "recency": frame.vle_days_since_last_activity.to_numpy(),
        }
        for model, score in scores.items():
            rows.append(dict(data_origin="synthetic", module=module, landmark=day, model=model,
                             registrations=len(y), events=int(y.sum()),
                             **metrics(y, score, model != "recency", ref)))
    results = pd.DataFrame(rows)
    assert len(results) == 2 * len(LANDMARKS) * 3
    assert results.events.gt(0).all() and target.logistic_hazard.between(0, 1).all()
    results.to_csv(output / "synthetic_metrics.csv", index=False)
    target[KEY + ["landmark", LABEL, "logistic_hazard"]].assign(data_origin="synthetic").to_csv(
        output / "synthetic_predictions.csv.gz", index=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)

