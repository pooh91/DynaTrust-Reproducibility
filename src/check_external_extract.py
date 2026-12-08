
"""Check an independent institutional extract and report aggregate outcome eligibility."""
import argparse
from pathlib import Path
import pandas as pd

DAYS = (7, 14, 21, 28, 35, 42)
KEY = ["student_id", "presentation_id"]

def read(path, required, dates):
    frame = pd.read_csv(path, dtype="string")
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}")
    for name in dates:
        frame[name] = pd.to_datetime(frame[name], format="%Y-%m-%d", errors="raise")
    return frame

def require_key(frame, keys, name, unique=True):
    if frame[keys].isna().any().any() or (unique and frame.duplicated(keys).any()):
        raise ValueError(f"{name}: missing or duplicate key")

def run(folder, output):
    dates = ["start_date", "end_date", "outcomes_through"]
    presentations = read(folder/"presentations.csv", ["presentation_id", *dates], dates)
    dates = ["enrollment_date", "withdrawal_date"]
    registrations = read(folder/"registrations.csv", KEY+dates+["withdrawn"], dates)
    activity = read(folder/"activity.csv", KEY+["date", "interactions"], ["date"])
    require_key(presentations, ["presentation_id"], "presentations")
    require_key(registrations, KEY, "registrations")
    require_key(activity, KEY+["date"], "activity")
    if presentations.empty or registrations.empty or activity.empty:
        raise ValueError("All three tables must contain records")
    if presentations[["start_date","end_date","outcomes_through"]].isna().any().any():
        raise ValueError("Presentations require start, end and outcome follow-up dates")
    if (presentations.end_date < presentations.start_date).any():
        raise ValueError("Presentation end precedes start")
    flag = registrations.withdrawn
    if not flag.isin(["0","1"]).all() or registrations.enrollment_date.isna().any():
        raise ValueError("Enrollment dates and binary withdrawal status are required")
    if not flag.eq("1").equals(registrations.withdrawal_date.notna().astype("boolean")):
        raise ValueError("Withdrawal dates must be available for withdrawn registrations only")
    if (registrations.withdrawal_date < registrations.enrollment_date).any():
        raise ValueError("Withdrawal precedes enrollment")
    if not registrations.presentation_id.isin(presentations.presentation_id).all():
        raise ValueError("Unknown presentation in registration table")
    if not pd.MultiIndex.from_frame(activity[KEY]).isin(pd.MultiIndex.from_frame(registrations[KEY])).all():
        raise ValueError("Activity without a mapped registration")
    clicks = pd.to_numeric(activity.interactions, errors="raise")
    if clicks.isna().any() or (clicks < 0).any() or (clicks % 1 != 0).any():
        raise ValueError("Activity counts must be nonnegative integers")
    merged = registrations.merge(presentations,on="presentation_id",validate="many_to_one")
    stats = []
    for day in DAYS:
        cutoff = merged.start_date + pd.Timedelta(days=day)
        horizon = cutoff + pd.Timedelta(days=7)
        eligible = merged.enrollment_date.le(cutoff) & (
            merged.withdrawal_date.isna() | merged.withdrawal_date.gt(cutoff)
        )
        complete = horizon.le(merged.outcomes_through) & cutoff.le(merged.end_date)
        events = merged.withdrawal_date.gt(cutoff) & merged.withdrawal_date.le(horizon)
        stats.append(dict(landmark=day, eligible=int((eligible&complete).sum()),
                          withdrawals=int((eligible&complete&events).sum()),
                          incomplete_followup=int((eligible&~complete).sum())))
    pd.DataFrame(stats).to_csv(output,index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    run(**vars(p.parse_args()))

