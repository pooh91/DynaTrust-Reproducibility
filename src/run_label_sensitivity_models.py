"""Evaluate a fixed forward model under withdrawal-date scenarios."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from build_landmarks import assessment_data, daily_clicks, features
from run_baselines import LABEL, hazard, metrics
from splits import partitions


def run(raw, feature_path, output):
    base = load_cohort(raw)
    training = pd.read_csv(feature_path)
    predictors = [c for c in training if c not in KEY + [LABEL]]
    training = training.merge(base[KEY].assign(idx=np.arange(len(base))), on=KEY, validate="many_to_one")
    roster = pd.read_csv(raw / "studentInfo.csv", usecols=KEY + ["final_result"]).merge(
        pd.read_csv(raw / "studentRegistration.csv", na_values=["?"]), on=KEY, validate="one_to_one",
    )
    roster = roster.loc[roster.final_result.isin(["Withdrawn", "Pass", "Distinction", "Fail"])].copy()
    for name in ("date_registration", "date_unregistration"):
        roster[name] = pd.to_numeric(roster[name])
    roster["withdrawn"] = roster.final_result.eq("Withdrawn")
    clicks = daily_clicks(raw)
    schedule, attempts = assessment_data(raw)
    cohorts = []
    for day in LANDMARKS:
        eligible = roster.date_registration.le(day)
        potentially_active = ~roster.withdrawn | roster.date_unregistration.isna() | roster.date_unregistration.gt(day - 7)
        active = roster.loc[eligible & potentially_active, KEY].assign(**{LABEL: 0})
        cohorts.append(features(active, clicks, schedule, attempts, day).drop(columns=LABEL))
    target_features = pd.concat(cohorts, ignore_index=True).merge(
        roster[KEY + ["withdrawn", "date_unregistration"]], on=KEY, validate="many_to_one",
    )
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    rows = []
    for protocol, domain, _, source, _ in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        module, presentation = domain
        target = target_features.loc[target_features.code_module.eq(module) & target_features.code_presentation.eq(presentation)]
        target_students = roster.loc[roster.code_module.eq(module) & roster.code_presentation.eq(presentation), "id_student"]
        source = source[~base.id_student.iloc[source].isin(target_students).to_numpy()]
        if not len(source):
            raise ValueError("No source left after full-roster student exclusion")
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            train = training.loc[training.idx.isin(fit)]
            assert not set(train.id_student) & set(target_students)
            scores = hazard(train, target, predictors)
            prevalence = train.groupby("landmark")[LABEL].mean()
            for day in LANDMARKS:
                index = target.landmark.eq(day).to_numpy()
                t = target.loc[index]
                date = t.date_unregistration.to_numpy()
                withdrawn = t.withdrawn.to_numpy()
                actual_event = withdrawn & (date > day) & (date <= day + 7)
                clean = ~withdrawn | (date > day)
                missing = withdrawn & np.isnan(date)
                scenarios = {
                    "original": (clean, actual_event),
                    "missing_lower": (clean | missing, actual_event),
                    "missing_upper": (clean | missing, actual_event | missing),
                }
                for delay in (3, 7):
                    reported = date + delay
                    apparent = ~withdrawn | (reported > day)
                    scenarios[f"delay_{delay}d_actual_endpoint"] = (apparent, actual_event)
                    scenarios[f"delay_{delay}d_report_endpoint"] = (
                        apparent, withdrawn & (reported > day) & (reported <= day + 7),
                    )
                for scenario, (active, events) in scenarios.items():
                    y, p = events[active].astype(int), scores[index][active]
                    rows.append(dict(protocol=f"forward_{protocol}", heldout="_".join(domain), seed=seed,
                                     landmark=day, scenario=scenario, at_risk=len(y), events=int(y.sum()),
                                     **metrics(y, p, True, prevalence.loc[day])))
        print(f"Completed {protocol}/{'_'.join(domain)}", flush=True)
    result = pd.DataFrame(rows)
    keys = ["protocol", "landmark", "scenario"]
    fields = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    macro = result.groupby(keys + ["heldout"])[fields].mean().groupby(level=[0, 1, 2]).mean()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "label_shift_fold_metrics.csv", index=False)
    macro.to_csv(output / "label_shift_macro_metrics.csv")
    print(macro.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.output)

