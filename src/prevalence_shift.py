"""Stress-test forward calibration over hypothetical withdrawal prevalences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from run_baselines import LABEL

METHODS = ["raw", "platt", "isotonic"]
SCENARIOS = (.005, .01, .02, .04)
GROUP = ["protocol", "heldout", "landmark"]


def evaluate(p, y, prevalence):
    positive = p[y == 1]
    negative = p[y == 0]
    brier = prevalence * np.mean((1 - positive) ** 2) + (1 - prevalence) * np.mean(negative ** 2)
    mean_risk = prevalence * positive.mean() + (1 - prevalence) * negative.mean()
    return brier, 1 - brier / (prevalence * (1 - prevalence)), mean_risk - prevalence


def run(path, output):
    keys = GROUP + KEY + [LABEL]
    data = pd.read_csv(path, usecols=keys + METHODS + ["seed"])
    data = data.loc[data.protocol.str.startswith("forward_")]
    if data.duplicated(keys + ["seed"]).any() or not data.groupby(keys).seed.nunique().eq(5).all():
        raise ValueError("Expected five scores for each forward prediction row")
    data = data.groupby(keys, as_index=False)[METHODS].mean()
    rows = []
    for group, frame in data.groupby(GROUP):
        y = frame[LABEL].to_numpy()
        if np.unique(y).size != 2:
            continue
        for method in METHODS:
            p = frame[method].to_numpy()
            for scenario, prevalence in [("observed", y.mean()), *((f"{q:.3f}", q) for q in SCENARIOS)]:
                brier, skill, gap = evaluate(p, y, prevalence)
                if scenario == "observed":
                    np.testing.assert_allclose(brier, np.mean((y - p) ** 2))
                rows.append(dict(zip(GROUP, group), method=method,
                                 scenario=scenario,
                                 prevalence=prevalence, registrations=len(y), events=int(y.sum()),
                                 brier=brier, target_brier_skill=skill, mean_risk_minus_prevalence=gap))
    result = pd.DataFrame(rows)
    summary = result.groupby(["protocol", "landmark", "method", "scenario"], as_index=False).agg(
        brier=("brier", "mean"), target_brier_skill=("target_brier_skill", "mean"),
        mean_risk_minus_prevalence=("mean_risk_minus_prevalence", "mean"),
        domains=("heldout", "nunique"),
    )
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "prevalence_shift_domains.csv", index=False)
    summary.to_csv(output / "prevalence_shift_macro.csv", index=False)
    print(summary.query("protocol == 'forward_new_module' and landmark == 42").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.output)

