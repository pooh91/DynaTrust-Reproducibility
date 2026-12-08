
"""Paired student bootstrap for the logistic endpoint contrast on presentation holdouts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from forward_intervals import weighted_auc
from run_baselines import LABEL, hazard
from run_factorial import EVENTUAL, split_indices

def run(raw, features, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    frame = frame.merge(
        base[KEY].assign(idx=np.arange(len(base)), **{EVENTUAL: base.final_result.eq("Withdrawn").astype(int)}),
        on=KEY, validate="many_to_one",
    )
    folds = []
    for held, source, test, _ in split_indices(base, "domain", True, SEEDS[0]):
        train = frame.loc[frame.idx.isin(source)]
        target = frame.loc[frame.idx.isin(test)]
        folds.append(target[["id_student", "landmark", LABEL, EVENTUAL]].assign(
            heldout=held, seven_day=hazard(train, target, columns),
            eventual=hazard(train.assign(**{LABEL: train[EVENTUAL]}), target, columns),
        ))
    predictions = pd.concat(folds, ignore_index=True)
    rng = np.random.default_rng(2026)
    results = []
    for day in LANDMARKS:
        test = predictions.loc[predictions.landmark.eq(day)]
        ids, inverse = np.unique(test.id_student, return_inverse=True)
        domains = [(idx, test.iloc[idx]) for idx in test.groupby("heldout").indices.values()]
        domains = [(idx, group) for idx, group in domains if group[LABEL].nunique()==group[EVENTUAL].nunique()==2]
        batches = []
        for start in range(0, 1001, 16):
            weights = rng.exponential(size=(min(16, 1001-start), len(ids)))
            if not start:
                weights[0] = 1
            batches.append(np.mean([
                np.column_stack([
                    weighted_auc(group[score].to_numpy(), group[label].to_numpy(), weights[:, inverse[idx]])
                    for score, label in (("seven_day", LABEL), ("eventual", EVENTUAL))
                ]) for idx, group in domains
            ], axis=0))
        estimates = np.concatenate(batches)
        delta = estimates[:, 0] - estimates[:, 1]
        lower, upper = np.quantile(delta[1:], [.025, .975])
        results.append(dict(landmark=day, domains=len(domains), seven_day_auc=estimates[0,0],
                            eventual_auc=estimates[0,1], difference=delta[0], lower_95=lower,
                            upper_95=upper, replicates=1000))
    pd.DataFrame(results).to_csv(output, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "features", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

