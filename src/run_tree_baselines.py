"""Evaluate matched histogram boosting and random forest baselines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, metrics, sigmoid
from run_calibration import fit_logistic, logit
from splits import partitions


def run(raw, features, predictions, output):
    base = load_cohort(raw)
    frame = pd.read_csv(features)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    joined = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY,
                         validate="many_to_one")
    if len(joined) != len(frame) or joined.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid matched feature data")
    identifiers = ["protocol", "heldout", "seed", "landmark"]
    prediction_key = identifiers + KEY + [LABEL]
    baseline = pd.read_csv(predictions, usecols=prediction_key)
    baseline = baseline.loc[baseline.protocol.str.startswith("forward_")].reset_index(drop=True)
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    splits = [(f"forward_{p}", "_".join(h), s, t) for p, h, _, s, t in forward_folds(base, bounds, 30) if len(s)]
    rows, predictions = [], []
    for protocol, held, source, test in splits:
        target = joined.loc[joined.registration_index.isin(test)].copy()
        for seed in SEEDS:
            roles = partitions(base, source, seed)
            fit = joined.loc[joined.registration_index.isin(roles["fit"])]
            cal = joined.loc[joined.registration_index.isin(roles["probability_calibration"])]
            sets = [set(part.id_student) for part in (fit, cal, target)]
            if sets[0] & sets[1] or (sets[0] | sets[1]) & sets[2]:
                raise ValueError("Student overlap in tree baseline")
            hgb = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=.05, max_depth=6, early_stopping=False, random_state=seed,
            ).fit(fit[columns], fit[LABEL])
            rf = RandomForestClassifier(
                n_estimators=150, min_samples_leaf=2, class_weight="balanced_subsample",
                random_state=seed, n_jobs=1,
            ).fit(fit[columns], fit[LABEL])
            target["wu_hgb_raw"] = hgb.predict_proba(target[columns])[:, 1]
            target["random_forest"] = rf.predict_proba(target[columns])[:, 1]
            cal_raw = hgb.predict_proba(cal[columns])[:, 1]
            prevalence = fit.groupby("landmark")[LABEL].mean()
            for day in LANDMARKS:
                t = target.loc[target.landmark.eq(day)].copy()
                mask = cal.landmark.eq(day).to_numpy()
                cy = cal.loc[mask, LABEL].to_numpy()
                coef = fit_logistic(cal_raw[mask], cy, ridge=.01)
                if coef is None and cy.min() != cy.max():
                    raise ValueError(f"Platt fit failed for {protocol}/{held}/{seed}/{day}")
                probability = (sigmoid(coef[0] + coef[1] * logit(t.wu_hgb_raw.to_numpy())) if coef is not None
                               else np.full(len(t), (cy.sum() + .5) / (len(cy) + 1)))
                t["wu_hgb_platt"] = probability
                y = t[LABEL].to_numpy()
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                models = ["wu_hgb_raw", "wu_hgb_platt", "random_forest"]
                for model in models:
                    p = t[model].to_numpy()
                    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                        raise ValueError("Invalid tree probabilities")
                    rows.append(dict(**ident, model=model, at_risk=len(y), events=int(y.sum()),
                                     platt_constant_fallback=model == "wu_hgb_platt" and coef is None,
                                     **metrics(y, p, True, prevalence.loc[day])))
                predictions.append(t[KEY + [LABEL] + models].assign(**ident))
        print(f"Completed {protocol}/{held}", flush=True)
    scored = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(scored[prediction_key], baseline[prediction_key])
    result = pd.DataFrame(rows)
    values = ["roc_auc", "average_precision", "brier", "brier_skill", "precision_at_10pct", "recall_at_10pct"]
    index = ["protocol", "landmark", "model"]
    domain = result.groupby(index + ["heldout"])[values].mean()
    groups = domain.groupby(level=list(range(len(index))))
    summary = groups.mean().assign(worst_domain_auc=groups.roc_auc.min(), domains_with_auc=groups.roc_auc.count())
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "tree_fold_metrics.csv", index=False)
    summary.to_csv(output / "tree_macro_metrics.csv")
    scored.to_csv(output / "tree_predictions.csv.gz", index=False)
    print(f"Verified {len(scored):,} matched prediction rows")
    print(summary.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.baseline_predictions, args.output)


