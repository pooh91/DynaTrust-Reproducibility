"""Estimate paired student uncertainty for the prospective assessment score contrast."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from forward_intervals import weighted_auc
from run_baselines import LABEL, hazard
from run_factorial import SCORES, attach_scores, split_indices


def run(raw, feature_path, output):
    base = load_cohort(raw)
    data = pd.read_csv(feature_path)
    columns = [c for c in data if c not in KEY + [LABEL]]
    data = attach_scores(raw, data).merge(base[KEY].assign(idx=np.arange(len(base))), on=KEY, validate="many_to_one")
    if data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Duplicate landmark rows")
    scored = []
    for with_scores in (False, True):
        predictors = columns + SCORES if with_scores else columns
        for held, source, test, overlap in split_indices(base, "domain", True, SEEDS[0]):
            train = data.loc[data.idx.isin(source)]
            target = data.loc[data.idx.isin(test)]
            scored.append(target[KEY + ["landmark", LABEL]].assign(
                heldout=held, with_scores=with_scores, probability=hazard(train, target, predictors),
            ))
    pred = pd.concat(scored, ignore_index=True)
    pred = pred.pivot(index=["heldout", "landmark"] + KEY + [LABEL],
                     columns="with_scores", values="probability").reset_index()
    if pred[False].isna().any() or pred[True].isna().any():
        raise ValueError("Score contrasts must use identical test rows")
    rng = np.random.default_rng(2026)
    rows = []
    for day in LANDMARKS:
        frame = pred.loc[pred.landmark.eq(day)]
        students, inverse = np.unique(frame.id_student, return_inverse=True)
        domains = [idx for idx in frame.groupby("heldout").indices.values()
                   if frame.iloc[idx][LABEL].nunique() == 2]
        batches = []
        for start in range(0, 1001, 16):
            weights = rng.exponential(size=(min(16, 1001 - start), len(students)))
            if start == 0:
                weights[0] = 1
            scores = []
            for idx in domains:
                domain = frame.iloc[idx]
                y = domain[LABEL].to_numpy()
                local = weights[:, inverse[idx]]
                scores.append(np.column_stack([weighted_auc(domain[g].to_numpy(), y, local)
                                               for g in (False, True)]))
            batches.append(np.mean(scores, axis=0))
        estimates = np.concatenate(batches)
        estimates = np.column_stack((estimates, estimates[:, 1] - estimates[:, 0]))
        for name, values in zip(("score_free", "score_inclusive", "score_inclusive_minus_score_free"), estimates.T):
            low, high = np.quantile(values[1:], [.025, .975])
            rows.append(dict(landmark=day, comparison=name, auc=values[0], lower_95=low,
                             upper_95=high, domains=len(domains), replicates=1000))
    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.loc[result.landmark.eq(42)].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.output)



