"""Verify strict domain folds and source partitions on the local OULAD cohort."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from splits import folds, partitions

SEEDS = (42, 123, 2026, 3407, 7777)
LANDMARKS = (7, 14, 21, 28, 35, 42)


def load_cohort(data):
    info = pd.read_csv(data / "studentInfo.csv", usecols=KEY + ["final_result"])
    registrations = pd.read_csv(
        data / "studentRegistration.csv", usecols=KEY + ["date_unregistration"],
        na_values=["?"],
    )
    base = info.merge(registrations, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not base._merge.eq("both").all():
        raise ValueError("Student info and registration keys differ")
    dates = pd.to_numeric(base.date_unregistration)
    withdrawn = base.final_result.eq("Withdrawn")
    base = base.loc[
        base.final_result.isin(["Withdrawn", "Pass", "Distinction", "Fail"])
        & ~(withdrawn & (dates.isna() | dates.le(7)))
    ].reset_index(drop=True)
    return base


def run(data, output):
    base = load_cohort(data)
    students = base.id_student.to_numpy()
    dates = pd.to_numeric(base.date_unregistration).to_numpy()
    withdrawn = base.final_result.eq("Withdrawn").to_numpy()
    rows = []
    for protocol in ("module", "presentation"):
        for held, source, test in folds(base, protocol):
            for seed in SEEDS:
                parts = partitions(base, source, seed)
                if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), source):
                    raise AssertionError(f"Incomplete source partition: {protocol}/{held}/{seed}")
                parts["test"] = test
                student_sets = {name: set(students[idx]) for name, idx in parts.items()}
                for left, right in combinations(parts, 2):
                    if student_sets[left] & student_sets[right]:
                        raise AssertionError(f"Student overlap: {protocol}/{held}/{seed}/{left}/{right}")
                for name, idx in parts.items():
                    for day in LANDMARKS:
                        active = ~withdrawn[idx] | (dates[idx] > day)
                        events = withdrawn[idx] & (dates[idx] > day) & (dates[idx] <= day + 7)
                        rows.append({
                            "protocol": protocol, "heldout": held, "seed": seed,
                            "partition": name, "landmark": day, "registrations": len(idx),
                            "students": len(student_sets[name]), "at_risk": int(active.sum()),
                            "events": int(events.sum()),
                        })
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Verified {result[['protocol', 'heldout', 'seed']].drop_duplicates().shape[0]} fold/seed combinations")
    print(result.assign(zero_events=result.events.eq(0)).groupby(
        ["protocol", "partition"],
    ).agg(min_events=("events", "min"), zero_event_rows=("zero_events", "sum")).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)

