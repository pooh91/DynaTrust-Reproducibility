"""Build end-of-day, score-free OULAD landmark features and seven-day labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN, KEY
from audit_splits import LANDMARKS, load_cohort


def daily_clicks(data):
    totals = []
    for chunk in pd.read_csv(
        data / "studentVle.csv", usecols=KEY + ["date", "sum_click"], chunksize=500_000,
    ):
        observed = chunk.loc[chunk.date.le(max(LANDMARKS))]
        totals.append(observed.groupby(KEY + ["date"]).sum_click.sum())
    return pd.concat(totals).groupby(level=list(range(len(KEY) + 1))).sum().reset_index()


def assessment_data(data):
    schedule = pd.read_csv(
        data / "assessments.csv", usecols=DOMAIN + ["id_assessment", "date"], na_values=["?"],
    )
    submissions = pd.read_csv(
        data / "studentAssessment.csv",
        usecols=["id_assessment", "id_student", "date_submitted", "is_banked"],
        na_values=["?"],
    )
    attempts = submissions.loc[submissions.is_banked.eq(0)].merge(
        schedule, on="id_assessment", validate="many_to_one",
    )
    return schedule, attempts


def features(active, clicks, schedule, attempts, day):
    result = active[KEY + ["withdrawal_next_7_days"]].set_index(KEY)
    daily = clicks.loc[clicks.date.le(day)]
    regular = daily.loc[daily.date.ge(0)]
    groups = regular.groupby(KEY)
    result["vle_clicks"] = groups.sum_click.sum()
    result["vle_active_days"] = groups.date.nunique()
    result["vle_days_since_last_activity"] = day - groups.date.max()
    result["vle_no_activity_since_start"] = result.vle_days_since_last_activity.isna().astype(int)
    result["vle_days_since_last_activity"] = result.vle_days_since_last_activity.fillna(day + 1)
    for window in (7, 14):
        # Before a full post-start window exists, use the observed post-start days.
        recent = regular.loc[regular.date.gt(day - window)].groupby(KEY).sum_click.sum()
        result[f"vle_inactive_{window}d"] = recent.reindex(result.index).fillna(0).eq(0).astype(int)
    for week in range(1, 7):
        start = 0 if week == 1 else 7 * (week - 1) + 1
        interval = regular.date.between(start, 7 * week)
        result[f"vle_week_{week}_clicks"] = regular.loc[interval].groupby(KEY).sum_click.sum()
    pre = daily.loc[daily.date.lt(0)].groupby(KEY)
    result["pre_course_vle_clicks"] = pre.sum_click.sum()
    result["pre_course_vle_active_days"] = pre.date.nunique()

    observed = attempts.loc[attempts.date_submitted.le(day)]
    result["assessment_attempts"] = observed.groupby(KEY).id_assessment.nunique()
    due = schedule.loc[schedule.date.le(day)].groupby(DOMAIN).id_assessment.nunique()
    result["assessments_due"] = due.reindex(result.index.droplevel("id_student")).fillna(0).to_numpy()
    submitted_due = observed.loc[observed.date.le(day)].groupby(KEY).id_assessment.nunique()
    result["overdue_assessments"] = result.assessments_due - submitted_due.reindex(result.index).fillna(0)
    result["has_overdue_assessment"] = result.overdue_assessments.gt(0).astype(int)
    result["landmark"] = day
    return result.fillna(0).astype("int64").reset_index()


def run(data, output):
    cohort = load_cohort(data)
    registration = pd.read_csv(
        data / "studentRegistration.csv", usecols=KEY + ["date_registration"], na_values=["?"],
    )
    cohort = cohort.merge(registration, on=KEY, validate="one_to_one")
    withdrawn = cohort.final_result.eq("Withdrawn")
    withdrawal_day = pd.to_numeric(cohort.date_unregistration)
    enrolled_day = pd.to_numeric(cohort.date_registration)
    clicks = daily_clicks(data)
    schedule, attempts = assessment_data(data)
    frames, counts = [], []
    for day in LANDMARKS:
        notebook_risk = ~withdrawn | withdrawal_day.gt(day)
        known_enrolled = enrolled_day.le(day)
        active = cohort.loc[notebook_risk & known_enrolled, KEY].copy()
        event = withdrawn & withdrawal_day.gt(day) & withdrawal_day.le(day + 7)
        active["withdrawal_next_7_days"] = event.loc[active.index].astype(int)
        frame = features(active, clicks, schedule, attempts, day)
        if frame.duplicated(KEY).any() or frame.overdue_assessments.lt(0).any():
            raise ValueError(f"Invalid feature rows at Day {day}")
        frames.append(frame)
        counts.append({
            "landmark": day, "notebook_at_risk": int(notebook_risk.sum()),
            "notebook_events": int(event.sum()),
            "excluded_missing_registration_date": int((notebook_risk & enrolled_day.isna()).sum()),
            "excluded_later_registration": int((notebook_risk & enrolled_day.gt(day)).sum()),
            "at_risk": len(frame), "events": int(frame.withdrawal_next_7_days.sum()),
        })
    result = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "landmark_features.csv.gz", index=False)
    summary = pd.DataFrame(counts)
    summary.to_csv(output / "landmark_feature_counts.csv", index=False)
    print(summary.to_string(index=False))
    print(f"{len(result):,} rows; {len(result.columns) - len(KEY) - 1} predictors including landmark")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)

