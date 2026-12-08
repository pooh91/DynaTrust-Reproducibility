"""Audit local OULAD CSVs and the original notebook's outer holdouts."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

DOMAIN = ["code_module", "code_presentation"]
KEY = DOMAIN + ["id_student"]
TABLE_KEYS = {
    "courses": DOMAIN,
    "assessments": ["id_assessment"],
    "vle": DOMAIN + ["id_site"],
    "studentInfo": KEY,
    "studentRegistration": KEY,
    "studentAssessment": ["id_assessment", "id_student"],
    "studentVle": KEY + ["id_site", "date"],
}
EXPECTED = {
    "registrations": 32593, "students": 28785, "modules": 7,
    "module_presentations": 22, "withdrawals": 10156,
    "missing_withdrawal_dates": 93,
}


def audit_files(root):
    summaries, missing, tables = [], [], {}
    for name, key in TABLE_KEYS.items():
        path = root / f"{name}.csv"
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        frame = pd.read_csv(path, na_values=["?"])
        summaries.append({
            "table": name, "rows": len(frame), "sha256": digest,
            "duplicate_rows_beyond_first": int(frame.duplicated().sum()),
            "duplicate_keys_beyond_first": int(frame.duplicated(key).sum()),
            "missing_key_rows": int(frame[key].isna().any(axis=1).sum()),
        })
        missing.extend(
            {"table": name, "column": column, "missing": int(count)}
            for column, count in frame.isna().sum().items()
        )
        if name != "studentVle":
            tables[name] = frame
    return tables, pd.DataFrame(summaries), pd.DataFrame(missing)


def outer_overlap(cohort):
    rows = []
    domains = {
        "module": cohort.code_module,
        "presentation": cohort.code_module + "_" + cohort.code_presentation,
    }
    for protocol, domain in domains.items():
        for held in sorted(domain.unique()):
            target = cohort.loc[domain.eq(held), "id_student"]
            source = cohort.loc[domain.ne(held), "id_student"]
            shared = set(source) & set(target)
            strict_source = source.loc[~source.isin(target)]
            assert not set(strict_source) & set(target)
            rows.append({
                "protocol": protocol, "heldout": held,
                "source_registrations": len(source), "test_registrations": len(target),
                "source_students": source.nunique(), "test_students": target.nunique(),
                "shared_students": len(shared),
                "student_disjoint_source_registrations": len(strict_source),
                "test_registrations_with_shared_student": int(target.isin(shared).sum()),
                "source_registrations_to_remove": int(source.isin(shared).sum()),
            })
    return pd.DataFrame(rows)


def run(root, output):
    tables, audit, missing = audit_files(root)
    base = tables["studentInfo"].merge(
        tables["studentRegistration"], on=KEY, how="outer",
        validate="one_to_one", indicator=True,
    )
    if not base._merge.eq("both").all():
        raise ValueError(f"Registration join mismatch: {base._merge.value_counts().to_dict()}")
    withdrawn = base.final_result.eq("Withdrawn")
    base["date_unregistration"] = pd.to_numeric(base.date_unregistration)
    base["date_registration"] = pd.to_numeric(base.date_registration)
    dates = base.date_unregistration
    cohort = base.loc[
        base.final_result.isin(["Withdrawn", "Pass", "Distinction", "Fail"])
        & ~(withdrawn & (dates.isna() | dates.le(7)))
    ]
    actual = {
        "registrations": len(base), "students": base.id_student.nunique(),
        "modules": base.code_module.nunique(),
        "module_presentations": len(base[DOMAIN].drop_duplicates()),
        "withdrawals": int(withdrawn.sum()),
        "missing_withdrawal_dates": int((withdrawn & dates.isna()).sum()),
    }
    checks = pd.DataFrame([
        {"metric": name, "observed": count, "plan_expected": EXPECTED[name],
         "matches": count == EXPECTED[name]}
        for name, count in actual.items()
    ])
    consistency = pd.DataFrame([
        {"metric": "non_withdrawn_with_unregistration_date",
         "count": int((~withdrawn & dates.notna()).sum())},
        {"metric": "unregistration_before_registration",
         "count": int(dates.lt(base.date_registration).sum())},
        {"metric": "missing_registration_date",
         "count": int(base.date_registration.isna().sum())},
        {"metric": "assessment_records_with_missing_score",
         "count": int(tables["studentAssessment"].score.isna().sum())},
    ])
    rows = []
    for domain, group in [(("ALL", "ALL"), base), *base.groupby(DOMAIN)]:
        is_withdrawn = group.final_result.eq("Withdrawn")
        day = group.date_unregistration
        for landmark in range(7, 43, 7):
            active = ~is_withdrawn | day.gt(landmark)
            events = is_withdrawn & day.gt(landmark) & day.le(landmark + 7)
            rows.append({
                "code_module": domain[0], "code_presentation": domain[1],
                "landmark": landmark, "window_end": landmark + 7,
                "registrations": len(group), "at_risk": int(active.sum()),
                "events": int(events.sum()), "event_rate": events.sum() / active.sum()
                if active.any() else None,
                "withdrawn_missing_date": int((is_withdrawn & day.isna()).sum()),
                "withdrawn_through_landmark": int((is_withdrawn & day.le(landmark)).sum()),
            })
    accounting = pd.DataFrame(rows)
    overlap = outer_overlap(cohort)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "dataset_audit": audit, "missing_values": missing,
        "benchmark_checks": checks, "date_label_checks": consistency,
        "cohort_accounting": accounting, "student_overlap": overlap,
        "domain_outcomes": base.groupby(DOMAIN + ["final_result"]).size().reset_index(name="registrations"),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(checks.to_string(index=False))
    print(accounting.loc[accounting.code_module.eq("ALL"), ["landmark", "at_risk", "events"]].to_string(index=False))
    print(overlap.groupby("protocol").shared_students.agg(["size", "min", "max"]).to_string())
    print(consistency.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing the seven OULAD CSVs")
    parser.add_argument("output", type=Path, help="Directory for aggregate CSV audit results")
    args = parser.parse_args()
    run(args.data, args.output)

