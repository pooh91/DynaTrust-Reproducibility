"""Compute paired seed-resampling intervals for factorial AUC contrasts."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = {"target": ("eventual", "prospective"), "split": ("random", "domain"),
          "grouped": (False, True), "with_scores": (False, True)}


def contrasts(metrics):
    factors = list(LEVELS)
    cells = metrics.groupby(factors + ["seed", "landmark"], as_index=False).roc_auc.mean()
    for size in (1, 2):
        for selected in combinations(factors, size):
            others = [factor for factor in factors if factor not in selected]
            index = others + ["seed", "landmark"]
            pivot = cells.pivot(index=index, columns=list(selected), values="roc_auc")
            first = selected[0]
            lo, hi = LEVELS[first]
            if size == 1:
                delta = pivot[hi] - pivot[lo]
            else:
                a, b = LEVELS[selected[1]]
                delta = pivot[hi, b] - pivot[lo, b] - pivot[hi, a] + pivot[lo, a]
            yield selected, delta.groupby(level=["seed", "landmark"]).mean()


def run(directory, output):
    rows = []
    for model, file in (("logistic", "factorial_fold_metrics.csv"), ("mlp", "mlp_factorial_fold_metrics.csv")):
        metrics = pd.read_csv(directory / file)
        seed_order = sorted(metrics.seed.unique())
        if len(seed_order) != 5:
            raise ValueError("Expected five fitted seeds")
        draws = np.array(list(product(range(len(seed_order)), repeat=len(seed_order))))
        for factors, values in contrasts(metrics):
            for day, local in values.groupby(level="landmark"):
                values_by_seed = local.droplevel("landmark").reindex(seed_order).to_numpy()
                if not np.isfinite(values_by_seed).all():
                    raise ValueError("Missing seed contrast")
                interval = np.quantile(values_by_seed[draws].mean(axis=1), [.025, .975])
                rows.append(dict(model=model, factor_a=factors[0], factor_b=factors[1] if len(factors) == 2 else "",
                                 landmark=day, auc_change=values_by_seed.mean(),
                                 seed_interval_lower=interval[0], seed_interval_upper=interval[1],
                                 seed_min=values_by_seed.min(), seed_max=values_by_seed.max(),
                                 n_seeds=len(seed_order), bootstrap_draws=len(draws)))
    result = pd.DataFrame(rows)
    if len(result) != 120:
        raise ValueError("Unexpected contrast count")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.loc[result.landmark.eq(42) & result.factor_b.eq("")].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factorial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.factorial, args.output)

