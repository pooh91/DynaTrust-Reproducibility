"""Evaluate XGBoost and LightGBM on the existing forward risk sets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, metrics
from splits import partitions

MODELS = ("xgboost_hazard", "lightgbm_hazard")
FOLD = ["protocol", "heldout", "seed", "landmark"]


def classifiers(seed):
    return (
        XGBClassifier(n_estimators=80, learning_rate=.05, max_depth=4, subsample=.9,
                      colsample_bytree=.9, eval_metric="logloss", tree_method="hist",
                      random_state=seed, n_jobs=2),
        LGBMClassifier(n_estimators=80, learning_rate=.05, max_depth=-1, num_leaves=31,
                       random_state=seed, n_jobs=2, verbosity=-1),
    )


def run(raw, features, predictions, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    data = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))),
                       on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid matched landmark cohort")
    key = FOLD + KEY + [LABEL]
    reference = pd.read_csv(predictions, usecols=key)
    reference = reference.loc[reference.protocol.str.startswith("forward_")].reset_index(drop=True)
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    rows, scores = [], []
    for protocol, domain, _, source, test in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        protocol, held = f"forward_{protocol}", "_".join(domain)
        target = data.loc[data.registration_index.isin(test)].copy()
        for seed in SEEDS:
            fit = partitions(base, source, seed)["fit"]
            train = data.loc[data.registration_index.isin(fit)]
            if set(train.id_student) & set(target.id_student):
                raise ValueError("Student overlap")
            rates = train.groupby("landmark")[LABEL].mean()
            for name, estimator in zip(MODELS, classifiers(seed)):
                estimator.fit(train[columns], train[LABEL])
                target[name] = estimator.predict_proba(target[columns])[:, 1]
                if not target[name].between(0, 1).all():
                    raise ValueError(f"Invalid probability for {name}")
            for day in LANDMARKS:
                t = target.loc[target.landmark.eq(day)]
                y = t[LABEL].to_numpy()
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                for model in MODELS:
                    p = t[model].to_numpy()
                    rows.append(dict(**ident, model=model, at_risk=len(t), events=int(y.sum()),
                                     **metrics(y, p, True, rates.loc[day])))
                scores.append(t[KEY + [LABEL, *MODELS]].assign(**ident))
        print(f"Finished {protocol}/{held}", flush=True)
    matched = pd.concat(scores, ignore_index=True)
    pd.testing.assert_frame_equal(matched[key], reference[key])
    result = pd.DataFrame(rows)
    fields = ["roc_auc", "average_precision", "brier", "brier_skill",
              "precision_at_10pct", "recall_at_10pct", "lift_at_10pct"]
    index = ["protocol", "landmark", "model"]
    groups = result.groupby(index + ["heldout"])[fields].mean().groupby(level=[0, 1, 2])
    macro = groups.mean().assign(worst_domain_auc=groups.roc_auc.min(),
                                 domains_with_auc=groups.roc_auc.count())
    output.mkdir(parents=True, exist_ok=True)
    matched.to_csv(output / "boosted_predictions.csv.gz", index=False)
    result.to_csv(output / "boosted_fold_metrics.csv", index=False)
    macro.to_csv(output / "boosted_macro_metrics.csv")
    print(f"Verified {len(matched):,} matched prediction rows")
    print(macro.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.baseline_predictions, args.output)

