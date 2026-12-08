"""Audit calendar-safe source eligibility for fixed six-landmark OULAD folds."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN
from audit_splits import load_cohort, LANDMARKS, SEEDS
from splits import partitions

BUFFERS = (0, 7, 30)


def calendar_bounds(courses, base):
    latest_withdrawal = (
        base.loc[base.final_result.eq("Withdrawn")]
        .groupby(DOMAIN).date_unregistration.max()
    )
    bounds = {}
    for row in courses.itertuples(index=False):
        key = row.code_module, row.code_presentation
        year = int(row.code_presentation[:4])
        month = {"B": 2, "J": 10}[row.code_presentation[-1]]
        first = date(year, month, 1)
        last = date(year, month, monthrange(year, month)[1])
        observed = latest_withdrawal.get(key, 0)
        close_day = max(int(row.module_presentation_length), max(LANDMARKS) + 7)
        if pd.notna(observed):
            close_day = max(close_day, int(observed))
        bounds[key] = first, last + timedelta(days=close_day)
    return bounds


def forward_folds(base, bounds, buffer_days):
    groups = base.groupby(DOMAIN).indices
    students = base.id_student.to_numpy()
    if set(groups) - bounds.keys():
        raise ValueError("Cohort contains presentations missing from courses.csv")
    for target, test in groups.items():
        first, _ = bounds[target]
        cutoff = first + timedelta(days=min(LANDMARKS))
        eligible = [
            key for key in groups
            if bounds[key][0] < first
            and bounds[key][1] + timedelta(days=buffer_days) < cutoff
        ]
        # A shared source pool keeps the training calendar fixed across landmarks.
        for protocol in ("sibling", "new_module"):
            candidates = (eligible if protocol == "sibling" else
                          [key for key in eligible if key[0] != target[0]])
            source = np.sort(np.concatenate([groups[key] for key in candidates])) if candidates else np.array([], dtype=int)
            source = source[~np.isin(students[source], students[test])]
            if protocol == "sibling" and not base.code_module.iloc[source].eq(target[0]).any():
                source = np.array([], dtype=int)
            yield protocol, target, cutoff, source, test


def run(data, output):
    base = load_cohort(data)
    courses = pd.read_csv(data / "courses.csv")
    bounds = calendar_bounds(courses, base)
    students = base.id_student.to_numpy()
    rows = []
    for buffer in BUFFERS:
        for protocol, target, cutoff, source, test in forward_folds(base, bounds, buffer):
            source_domains = sorted(set(base.iloc[source][DOMAIN].itertuples(index=False, name=None)))
            latest = max((bounds[key][1] for key in source_domains), default=None)
            if latest is not None:
                assert latest + timedelta(days=buffer) < cutoff
                for seed in SEEDS:
                    seen = set(students[test])
                    for indices in partitions(base, source, seed).values():
                        part = set(students[indices])
                        assert not seen & part
                        seen.update(part)
            rows.append({
                "buffer_days": buffer, "protocol": protocol, "target_module": target[0],
                "target_presentation": target[1], "earliest_day7_prediction": cutoff,
                "latest_source_close_proxy": latest, "source_registrations": len(source),
                "test_registrations": len(test), "verified_seeds": len(SEEDS) if len(source) else 0,
                "source_domains": " ".join("_".join(key) for key in source_domains),
            })
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.assign(eligible=result.source_registrations.gt(0)).groupby(
        ["buffer_days", "protocol", "target_presentation"],
    ).eligible.sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)

