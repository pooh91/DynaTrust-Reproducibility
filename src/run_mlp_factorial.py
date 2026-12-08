"""Run the MLP replication of the matched-risk-set factorial."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from run_baselines import LABEL, metrics
from run_factorial import EVENTUAL, SCORES, attach_scores, interaction_effects, split_indices
from run_mlp import mlp


def development_split(source, student, grouped, seed):
    units = student[source] if grouped else source
    unique = np.unique(units)
    holdout = np.random.default_rng(seed).permutation(unique)[:int(np.ceil(.2 * len(unique)))]
    validation = np.isin(units, holdout)
    return source[~validation], source[validation]


def run(raw, features, logistic_metrics, output):
    base = load_cohort(raw)
    student = base.id_student.to_numpy()
    frame = pd.read_csv(features)
    primary = [c for c in frame if c not in KEY + [LABEL]]
    base[EVENTUAL] = base.final_result.eq("Withdrawn").astype(int)
    data = attach_scores(raw, frame).merge(
        base[KEY + [EVENTUAL]].assign(registration_index=np.arange(len(base))), on=KEY, validate="many_to_one",
    )
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid feature cohort")
    rows = []
    for seed, protocol, grouped in product(SEEDS, ("random", "domain"), (False, True)):
        for held, source, test, overlap in split_indices(base, protocol, grouped, seed):
            fit, validation = development_split(source, student, grouped, seed)
            if grouped:
                sets = [set(student[part]) for part in (fit, validation, test)]
                if sets[0] & sets[1] or (sets[0] | sets[1]) & sets[2]:
                    raise ValueError("Grouped development split overlap")
            fit_rows = data.loc[data.registration_index.isin(fit)]
            valid_rows = data.loc[data.registration_index.isin(validation)]
            test_rows = data.loc[data.registration_index.isin(test)]
            for target, with_scores in product(("eventual", "prospective"), (False, True)):
                if target == "eventual":
                    train = fit_rows.assign(**{LABEL: fit_rows[EVENTUAL]})
                    early = valid_rows.assign(**{LABEL: valid_rows[EVENTUAL]})
                    target_frame = test_rows.assign(**{LABEL: test_rows[EVENTUAL]})
                else:
                    train, early, target_frame = fit_rows, valid_rows, test_rows
                columns = primary + SCORES if with_scores else primary
                probabilities, epoch, loss = mlp(train, early, target_frame, columns, seed,
                                                  batch_size=2048, max_epochs=10)
                source_rates = train.groupby("landmark")[LABEL].mean()
                for day in LANDMARKS:
                    mask = target_frame.landmark.eq(day).to_numpy()
                    y = target_frame.loc[mask, LABEL].to_numpy()
                    p = probabilities[mask]
                    rows.append(dict(seed=seed, split=protocol, grouped=grouped, heldout=held, target=target,
                                     with_scores=with_scores, landmark=day, at_risk=len(y), events=int(y.sum()),
                                     source_registrations=len(source), shared_students=overlap, epoch=epoch,
                                     validation_loss=loss, **metrics(y, p, True, source_rates.loc[day])))
        print(f"Finished seed {seed} / {protocol} / grouped={grouped}", flush=True)
    result = pd.DataFrame(rows)
    levels = {"target": ("eventual", "prospective"), "split": ("random", "domain"),
              "grouped": (False, True), "with_scores": (False, True)}
    factors = list(levels)
    index = factors + ["seed", "heldout", "landmark"]
    counts = ["at_risk", "events", "source_registrations", "shared_students"]
    comparison = pd.read_csv(logistic_metrics).set_index(index).sort_index()[counts]
    pd.testing.assert_frame_equal(result.set_index(index).sort_index()[counts], comparison)
    measures = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    by_seed = result.groupby(factors + ["landmark", "seed"], as_index=False)[measures].mean()
    cells = by_seed.groupby(factors + ["landmark"], as_index=False)[measures].mean()
    effects = []
    for factor, (low, high) in levels.items():
        rest = [c for c in factors if c != factor]
        paired = by_seed.pivot(index=rest + ["seed", "landmark"], columns=factor, values="roc_auc")
        delta = (paired[high] - paired[low]).groupby(level="landmark")
        for day, values in delta:
            effects.append(dict(factor=factor, from_level=low, to_level=high, landmark=day,
                                mean_auc_change=values.mean(), comparisons=values.count()))
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "mlp_factorial_fold_metrics.csv", index=False)
    cells.to_csv(output / "mlp_factorial_cells.csv", index=False)
    pd.DataFrame(effects).to_csv(output / "mlp_factorial_main_effects.csv", index=False)
    interaction_effects(cells, levels).to_csv(output / "mlp_factorial_interactions.csv", index=False)
    print(f"Verified {len(result):,} matched fold/seed/landmark evaluations")
    print(pd.DataFrame(effects).query("landmark == 42").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "logistic_metrics", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.logistic_metrics, args.output)

