"""Audit OULAD label sensitivity and pre-course feature availability."""
import argparse
from pathlib import Path

import pandas as pd

from audit_oulad import DOMAIN, KEY
from audit_splits import LANDMARKS

PRE_COURSE = ["pre_course_vle_clicks", "pre_course_vle_active_days"]


def run(data, features_path, output):
    info = pd.read_csv(data / "studentInfo.csv", usecols=KEY + ["final_result"])
    reg = pd.read_csv(data / "studentRegistration.csv", na_values=["?"])
    base = info.merge(reg, on=KEY, validate="one_to_one")
    base = base.loc[base.final_result.isin(["Withdrawn", "Pass", "Distinction", "Fail"])]
    enrolled = pd.to_numeric(base.date_registration)
    withdraw = base.final_result.eq("Withdrawn")
    actual = pd.to_numeric(base.date_unregistration)
    missing = withdraw & actual.isna()
    saved = pd.read_csv(features_path)
    rows, exposure = [], []
    for day in LANDMARKS:
        registered = enrolled.le(day)
        primary = registered & (~withdraw | actual.gt(day))
        true_event = withdraw & actual.gt(day) & actual.le(day + 7)
        feature_rows = saved.loc[saved.landmark.eq(day)]
        expected = base.loc[primary, KEY].assign(label=true_event.loc[primary].astype(int))
        observed = feature_rows[KEY + ["withdrawal_next_7_days"]].rename(
            columns={"withdrawal_next_7_days": "label"},
        )
        join_key = KEY + ["label"]
        matched = expected.merge(observed, on=join_key, validate="one_to_one")
        if len(matched) != len(expected) or len(matched) != len(observed):
            raise ValueError(f"E05 keys or labels differ at Day {day}")

        for delay in (0, 3, 7):
            reported = actual + delay
            at_risk = registered & (~withdraw | reported.gt(day))
            report_event = withdraw & reported.gt(day) & reported.le(day + 7)
            rows.append({
                "landmark": day, "scenario": f"report_delay_{delay}d",
                "at_risk": int(at_risk.sum()), "events": int((at_risk & report_event).sum()),
                "actual_events_in_reported_risk_set": int((at_risk & true_event).sum()),
                "already_withdrawn_in_reported_risk_set": int((at_risk & withdraw & actual.le(day)).sum()),
                "eligible_missing_withdrawal_dates": int((registered & missing).sum()),
            })
        bound_risk = primary | (registered & missing)
        for upper in (False, True):
            events = (primary & true_event) | (registered & missing & upper)
            rows.append({
                "landmark": day, "scenario": "missing_upper" if upper else "missing_lower",
                "at_risk": int(bound_risk.sum()), "events": int(events.sum()),
                "eligible_missing_withdrawal_dates": int((registered & missing).sum()),
            })
        has_pre = feature_rows[PRE_COURSE[1]].gt(0)
        exposure.append({
            "landmark": day, "at_risk": len(feature_rows),
            "rows_with_pre_course_activity": int(has_pre.sum()),
            "events_with_pre_course_activity": int(feature_rows.loc[has_pre, "withdrawal_next_7_days"].sum()),
            "events_without_pre_course_activity": int(feature_rows.loc[~has_pre, "withdrawal_next_7_days"].sum()),
        })

    assessments = pd.read_csv(data / "assessments.csv", na_values=["?"])
    deadlines = assessments.loc[assessments.date.between(1, 21)]
    calendar = []
    for domain, group in base.groupby(DOMAIN):
        same_domain = deadlines.code_module.eq(domain[0]) & deadlines.code_presentation.eq(domain[1])
        eligible = group.date_registration.le(7)
        for day in range(8, 15):
            withdrawals = group.final_result.eq("Withdrawn") & group.date_unregistration.eq(day)
            calendar.append({
                "code_module": domain[0], "code_presentation": domain[1], "day": day,
                "withdrawals_registered_by_day_7": int((eligible & withdrawals).sum()),
                "assessment_deadlines": int((same_domain & deadlines.date.eq(day)).sum()),
                "assessment_deadlines_days_1_to_7": int((same_domain & deadlines.date.between(1, 7)).sum()),
            })

    output.mkdir(parents=True, exist_ok=True)
    sensitivity = pd.DataFrame(rows)
    sensitivity["event_rate"] = sensitivity.events / sensitivity.at_risk
    sensitivity.to_csv(output / "label_sensitivity.csv", index=False)
    pd.DataFrame(exposure).to_csv(output / "pre_course_activity.csv", index=False)
    calendar = pd.DataFrame(calendar)
    calendar.to_csv(output / "week2_calendar.csv", index=False)
    # Same rows and labels for the eventual paired model comparison.
    saved.drop(columns=PRE_COURSE).to_csv(output / "landmark_features_no_pre_course.csv.gz", index=False)
    print(sensitivity.pivot(index="landmark", columns="scenario", values="events").to_string())
    print(pd.DataFrame(exposure).to_string(index=False))
    print(calendar.groupby("day")[["withdrawals_registered_by_day_7", "assessment_deadlines"]].sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.output)

