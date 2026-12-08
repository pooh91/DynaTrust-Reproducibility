"""Run the matched-risk-set 16-cell logistic factorial on OULAD."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import DOMAIN, KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from run_baselines import LABEL, hazard, metrics

EVENTUAL = "eventual_withdrawal"
SCORES = ["assessment_mean_observed_score", "assessment_observed_score_count"]


def attach_scores(raw, frame):
    schedule = pd.read_csv(raw / "assessments.csv", usecols=DOMAIN + ["id_assessment"])
    records = pd.read_csv(raw / "studentAssessment.csv", na_values=["?"],
                          usecols=["id_assessment", "id_student", "score", "date_submitted", "is_banked"])
    records = records.loc[records.is_banked.eq(0) & records.score.notna()].merge(
        schedule, on="id_assessment", validate="many_to_one",
    )
    parts = []
    for day, rows in frame.groupby("landmark", sort=False):
        observed = records.loc[records.date_submitted.le(day)]
        scores = observed.groupby(KEY).score.agg(["mean", "count"]).reset_index()
        scores = scores.rename(columns=dict(zip(["mean", "count"], SCORES)))
        parts.append(rows.merge(scores, on=KEY, how="left", validate="one_to_one"))
    expanded = pd.concat(parts, ignore_index=True)
    expanded[SCORES] = expanded[SCORES].fillna(0)
    return expanded


def split_indices(base, protocol, grouped, seed):
    student = base.id_student.to_numpy()
    if protocol == "random":
        units, binding = np.unique(student, return_inverse=True) if grouped else (np.arange(len(base)), np.arange(len(base)))
        shuffled = np.random.default_rng(seed).permutation(len(units))
        test_folds = [(str(i), np.isin(binding, indices)) for i, indices in enumerate(np.array_split(shuffled, 5), 1)]
    else:
        domain = base.code_module + "_" + base.code_presentation
        test_folds = [(str(name), domain.eq(name).to_numpy()) for name in sorted(domain.unique())]
    for held, mask in test_folds:
        test = np.flatnonzero(mask)
        eligible = ~mask
        if grouped:
            eligible &= ~np.isin(student, student[test])
        source = np.flatnonzero(eligible)
        overlap = len(set(student[source]) & set(student[test]))
        if grouped and overlap:
            raise ValueError(f"Grouped student overlap in {protocol}/{held}/{seed}")
        yield held, source, test, overlap


def interaction_effects(cells, levels):
    effects = []
    for first, second in combinations(levels, 2):
        others = [name for name in levels if name not in (first, second)]
        paired = cells.pivot(index=others + ["landmark"], columns=[first, second], values="roc_auc")
        a_low, a_high = levels[first]
        b_low, b_high = levels[second]
        delta = paired[a_high, b_high] - paired[a_low, b_high] - paired[a_high, b_low] + paired[a_low, b_low]
        for day, value in delta.groupby(level="landmark").mean().items():
            effects.append(dict(factor_a=first, factor_b=second, landmark=day, auc_difference_in_differences=value))
    return pd.DataFrame(effects)


def run(raw, features, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    primary = [c for c in frame if c not in KEY + [LABEL]]
    data = attach_scores(raw, frame)
    base[EVENTUAL] = base.final_result.eq("Withdrawn").astype(int)
    data = data.merge(base[KEY + [EVENTUAL]].assign(registration_index=np.arange(len(base))),
                      on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid matched landmark data")
    results = []
    for seed, protocol, grouped in product(SEEDS, ("random", "domain"), (False, True)):
        for held, source, test, overlap in split_indices(base, protocol, grouped, seed):
            source_rows = data.loc[data.registration_index.isin(source)]
            target_rows = data.loc[data.registration_index.isin(test)]
            for target, with_scores in product(("eventual", "prospective"), (False, True)):
                train = source_rows if target == "prospective" else source_rows.assign(
                    **{LABEL: source_rows[EVENTUAL]},
                )
                test_frame = target_rows if target == "prospective" else target_rows.assign(
                    **{LABEL: target_rows[EVENTUAL]},
                )
                columns = primary + SCORES if with_scores else primary
                probability = hazard(train, test_frame, columns)
                prevalence = train.groupby("landmark")[LABEL].mean()
                for day in LANDMARKS:
                    mask = test_frame.landmark.eq(day).to_numpy()
                    y = test_frame.loc[mask, LABEL].to_numpy()
                    if not len(y):
                        raise ValueError(f"Empty target: {protocol}/{held}/{seed}/{day}")
                    results.append(dict(seed=seed, split=protocol, grouped=grouped, heldout=held, target=target,
                                        with_scores=with_scores, landmark=day, at_risk=len(y), events=int(y.sum()),
                                        source_registrations=len(source), shared_students=overlap,
                                        **metrics(y, probability[mask], True, prevalence.loc[day])))
    folds = pd.DataFrame(results)
    factors = ["target", "split", "grouped", "with_scores"]
    measure = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    cells = folds.groupby(factors + ["seed", "landmark"], as_index=False)[measure].mean()
    summary = cells.groupby(factors + ["landmark"], as_index=False)[measure].mean()
    levels = {
        "target": ("eventual", "prospective"), "split": ("random", "domain"),
        "grouped": (False, True), "with_scores": (False, True),
    }
    effects = []
    for factor, (low, high) in levels.items():
        others = [name for name in factors if name != factor]
        paired = cells.pivot(index=others + ["seed", "landmark"], columns=factor, values="roc_auc")
        difference = (paired[high] - paired[low]).rename("auc_change").reset_index()
        for day, rows in difference.groupby("landmark"):
            effects.append(dict(factor=factor, from_level=low, to_level=high, landmark=day,
                                mean_auc_change=rows.auc_change.mean(), comparisons=rows.auc_change.count()))
    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / "factorial_fold_metrics.csv", index=False)
    summary.to_csv(output / "factorial_cells.csv", index=False)
    pd.DataFrame(effects).to_csv(output / "factorial_main_effects.csv", index=False)
    interaction_effects(summary, levels).to_csv(output / "factorial_interactions.csv", index=False)
    print(f"{len(folds):,} fold/seed/landmark evaluations")
    print(pd.DataFrame(effects).query("landmark == 42").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.output)


