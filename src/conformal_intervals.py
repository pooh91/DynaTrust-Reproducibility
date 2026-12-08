"""Student-clustered intervals for saved forward conformal policies."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_oulad import KEY
from run_baselines import LABEL

FOLD = ["protocol", "heldout", "landmark", "seed"]
GROUP = FOLD[:1] + FOLD[2:3] + ["alpha", "method"]


def run(predictions, thresholds, output):
    pred = pd.read_csv(predictions, float_precision="round_trip", usecols=KEY + FOLD + [LABEL, "logistic_hazard"])
    pred = pred.loc[pred.protocol.str.startswith("forward_")]
    config = pd.read_csv(thresholds, float_precision="round_trip")
    config = config.loc[config.protocol.str.startswith("forward_")]
    rng = np.random.default_rng(2026)
    rows = []
    for (protocol, day), cohort in pred.groupby(["protocol", "landmark"]):
        identities, global_index = np.unique(cohort.id_student, return_inverse=True)
        positions = cohort.groupby("heldout").indices
        draws = rng.exponential(size=(1000, len(identities)))
        options = config.loc[config.protocol.eq(protocol) & config.landmark.eq(day)]
        for (alpha, method), selected in options.groupby(["alpha", "method"]):
            domain_values = []
            for held, idx in positions.items():
                domain = cohort.iloc[idx]
                params = selected.loc[selected.heldout.eq(held)].set_index("seed")
                p = domain.logistic_hazard.to_numpy()
                y = domain[LABEL].to_numpy()
                positive = 1 - p <= domain.seed.map(params.threshold_withdrawal).to_numpy()
                negative = p <= domain.seed.map(params.threshold_nonwithdrawal).to_numpy()
                singleton = positive & ~negative
                actual = domain.groupby("seed").size()
                assert actual.eq(params.at_risk.reindex(actual.index)).all()
                unique, mapping = np.unique(global_index[idx], return_inverse=True)
                values = np.column_stack((np.ones(len(y)), y, positive, positive * y,
                                          singleton, singleton * y, np.where(y, positive, negative)))
                counts = np.zeros((len(unique), 7))
                np.add.at(counts, mapping, values)
                estimate = np.vstack((counts.sum(axis=0), draws[:, unique] @ counts))
                n, events, reviewed, flagged, single, single_flagged, covered = estimate.T
                rates = [covered / n, reviewed / n, single / n, flagged / n * len(y) / 5, single_flagged / n * len(y) / 5]
                rates += [flagged / events, single_flagged / events] if events[0] else [np.full(len(n), np.nan)] * 2
                domain_values.append(rates)
            averages = np.nanmean(domain_values, axis=0)
            names = ["coverage", "review_rate", "singleton_review_rate", "withdrawals_flagged",
                     "singleton_withdrawals_flagged", "withdrawal_coverage", "singleton_recall"]
            for metric, values in zip(names, averages):
                low, high = np.quantile(values[1:], [.025, .975])
                rows.append(dict(zip(GROUP, (protocol, day, alpha, method)), metric=metric,
                                 estimate=values[0], lower_95=low, upper_95=high))
    result = pd.DataFrame(rows)
    assert len(result) == 756 and result.lower_95.le(result.upper_95).all()
    result.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "thresholds", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.predictions, args.thresholds, args.output)


