"""Reconcile regenerated CSV artifacts against a reference results archive."""
import argparse
import gzip
from hashlib import file_digest
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-6
ATOL = 1e-9


def csv_files(root):
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path.name.endswith((".csv", ".csv.gz"))
    }


def content_digest(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as file:
        return file_digest(file, "sha256").hexdigest()


def reconcile(reference, current):
    if content_digest(reference) == content_digest(current):
        return dict(status="exact", differing_rows=0, max_numeric_difference=0.0, columns=[])
    differences, maximum, changed_columns = 0, 0.0, set()
    with pd.read_csv(reference, chunksize=50_000) as left, pd.read_csv(current, chunksize=50_000) as right:
        for a, b in zip_longest(left, right):
            if a is None or b is None or a.shape != b.shape or not a.columns.equals(b.columns):
                return dict(status="schema_or_row_count_changed", differing_rows=None,
                            max_numeric_difference=None, columns=sorted(changed_columns))
            changed = np.zeros(len(a), dtype=bool)
            for name in a:
                first, second = a[name], b[name]
                floats = pd.api.types.is_float_dtype(first) and pd.api.types.is_float_dtype(second)
                if floats:
                    x, y = first.to_numpy(float), second.to_numpy(float)
                    same = np.isclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True)
                    finite = np.isfinite(x) & np.isfinite(y)
                    if finite.any():
                        maximum = max(maximum, np.max(np.abs(x[finite] - y[finite])).item())
                else:
                    same = (first.eq(second) | (first.isna() & second.isna())).fillna(False).to_numpy(bool)
                if not same.all():
                    changed_columns.add(name)
                    changed |= ~same
            differences += int(changed.sum())
    return dict(status="within_tolerance" if not differences else "values_changed",
                differing_rows=differences, max_numeric_difference=maximum,
                columns=sorted(changed_columns))


def run(reference, current, report, subset=False):
    archive = csv_files(reference)
    regenerated = csv_files(current)
    missing = sorted(archive.keys() - regenerated.keys())
    extra = sorted(regenerated.keys() - archive.keys())
    comparisons = {name: reconcile(archive[name], regenerated[name])
                   for name in sorted(archive.keys() & regenerated.keys())}
    counts = pd.Series([item["status"] for item in comparisons.values()]).value_counts().to_dict()
    result = dict(relative_tolerance=RTOL, absolute_tolerance=ATOL, counts=counts,
                  missing_from_run=missing, extra_in_run=extra, files=comparisons)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(comparisons)} CSV artifacts: {counts}")
    failed = any(item["status"] not in {"exact", "within_tolerance"} for item in comparisons.values())
    if failed or extra or (missing and not subset) or not comparisons:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "current", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.current, args.report, args.allow_subset)

