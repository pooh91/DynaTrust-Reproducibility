"""Evaluate split conformal sets for withdrawal triage."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, hazard
from splits import folds, partitions

ALPHAS = (0.05, 0.10, 0.20)


def threshold(scores, alpha):
    # The extra rank represents a virtual infinite calibration score.
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.partition(scores, rank - 1)[rank - 1] if rank <= len(scores) else np.inf


def summarize(y, negative, positive):
    withdrawn = y.astype(bool)
    singleton = positive & ~negative
    ambiguous = positive & negative
    return dict(
        at_risk=len(y), events=int(withdrawn.sum()),
        covered=int(np.where(withdrawn, positive, negative).sum()),
        withdrawn_covered=int((withdrawn & positive).sum()),
        nonwithdrawn_covered=int((~withdrawn & negative).sum()),
        empty=int((~positive & ~negative).sum()),
        ambiguous=int(ambiguous.sum()),
        positive_review=int(positive.sum()),
        positive_review_events=int((positive & withdrawn).sum()),
        singleton_review=int(singleton.sum()),
        singleton_review_events=int((singleton & withdrawn).sum()),
    )


def add_rates(result):
    measures = {
        "coverage": ("covered", "at_risk"),
        "withdrawal_coverage": ("withdrawn_covered", "events"),
        "nonwithdrawal_coverage": ("nonwithdrawn_covered", "nonevents"),
        "ambiguity_rate": ("ambiguous", "at_risk"),
        "empty_rate": ("empty", "at_risk"),
        "positive_review_rate": ("positive_review", "at_risk"),
        "positive_review_precision": ("positive_review_events", "positive_review"),
        "singleton_review_rate": ("singleton_review", "at_risk"),
        "singleton_review_recall": ("singleton_review_events", "events"),
        "singleton_review_precision": ("singleton_review_events", "singleton_review"),
    }
    result["nonevents"] = result.at_risk - result.events
    for name, (numerator, denominator) in measures.items():
        result[name] = result[numerator] / result[denominator].replace(0, np.nan)
    return list(measures)


def run(raw, features, prediction_path, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    joined = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))),
                         on=KEY, validate="many_to_one")
    if len(joined) != len(frame) or joined.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid feature cohort")
    key = ["protocol", "heldout", "seed"]
    original = pd.read_csv(prediction_path, usecols=key + KEY + ["landmark", LABEL, "logistic_hazard"])
    groups = original.groupby(key).indices
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    splits = [(p, h, s, t) for p in ("module", "presentation") for h, s, t in folds(base, p)]
    splits += [(f"forward_{p}", "_".join(h), s, t) for p, h, _, s, t in forward_folds(base, bounds, 30) if len(s)]
    rows = []
    for protocol, held, source, outer_test in splits:
        test_students = set(base.id_student.iloc[outer_test])
        for seed in SEEDS:
            parts = partitions(base, source, seed)
            fit = joined.loc[joined.registration_index.isin(parts["fit"])]
            cal = joined.loc[joined.registration_index.isin(parts["conformal"])].copy()
            target = original.iloc[groups[protocol, held, seed]]
            if test_students & set(cal.id_student) or set(cal.id_student) & set(fit.id_student):
                raise ValueError("Conformal partition overlap")
            cal["p"] = hazard(fit, cal, columns)
            for day in LANDMARKS:
                c = cal.loc[cal.landmark.eq(day)]
                t = target.loc[target.landmark.eq(day)]
                cy, cp = c[LABEL].to_numpy(bool), c.p.to_numpy()
                y, p = t[LABEL].to_numpy(), t.logistic_hazard.to_numpy()
                if not len(c) or not len(t):
                    raise ValueError("Missing calibration or target rows")
                for alpha in ALPHAS:
                    common = threshold(np.where(cy, 1 - cp, cp), alpha)
                    class_negative = threshold(cp[~cy], alpha)
                    class_positive = threshold(1 - cp[cy], alpha)
                    pairs = {
                        "global": (common, common),
                        "mondrian": (class_negative, class_positive),
                        "conservative_union": (max(common, class_negative), max(common, class_positive)),
                    }
                    for method, (q0, q1) in pairs.items():
                        rows.append(dict(protocol=protocol, heldout=held, seed=seed, landmark=day,
                                         alpha=alpha, method=method, calibration_rows=len(c),
                                         calibration_events=int(cy.sum()), threshold_nonwithdrawal=q0,
                                         threshold_withdrawal=q1,
                                         **summarize(y, p <= q0, 1 - p <= q1)))
    result = pd.DataFrame(rows)
    names = add_rates(result)
    keys = ["protocol", "landmark", "alpha", "method"]
    domains = result.groupby(keys + ["heldout"])[names].mean()
    macro = domains.groupby(level=list(range(len(keys))))
    overview = macro.mean().assign(worst_domain_coverage=macro.coverage.min(),
                                   worst_domain_withdrawal_coverage=macro.withdrawal_coverage.min(),
                                   domains_with_withdrawals=macro.withdrawal_coverage.count())
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "conformal_fold_metrics.csv", index=False)
    overview.to_csv(output / "conformal_macro_metrics.csv")
    print(f"{len(result):,} conformal evaluations")
    print(overview.xs(("forward_new_module", 42, .1)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.predictions, args.output)

