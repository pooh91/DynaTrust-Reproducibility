"""Train a score-free MLP hazard baseline on strict forward OULAD folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from audit_splits import LANDMARKS, SEEDS, load_cohort
from audit_forward import calendar_bounds, forward_folds
from run_baselines import LABEL, metrics, sigmoid
from splits import partitions


def mlp(fit, validation, target, columns, seed, batch_size=512, max_epochs=20):
    rng = np.random.default_rng(seed)
    fit_x = fit[columns].to_numpy(np.float32)
    mean, scale = fit_x.mean(0), fit_x.std(0)
    scale[scale == 0] = 1
    fit_x = (fit_x - mean) / scale
    valid_x = (validation[columns].to_numpy(np.float32) - mean) / scale
    test_x = (target[columns].to_numpy(np.float32) - mean) / scale
    fit_y = fit[LABEL].to_numpy(np.float32)
    valid_y = validation[LABEL].to_numpy(np.float32)
    hidden = 24
    weights = [
        rng.normal(0, np.sqrt(2 / len(columns)), size=(len(columns), hidden)).astype(np.float32),
        np.zeros(hidden, dtype=np.float32),
        rng.normal(0, np.sqrt(1 / hidden), size=hidden).astype(np.float32),
        np.array(np.log(fit_y.mean() / (1 - fit_y.mean())), dtype=np.float32),
    ]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    best_loss, best_epoch, best = np.inf, 0, None
    step = 0

    def forward(x, parameters):
        w, b, v, c = parameters
        h = np.maximum(x @ w + b, 0)
        return h, h @ v + c

    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(fit_x))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            x, y = fit_x[indices], fit_y[indices]
            h, z = forward(x, weights)
            error = (sigmoid(z) - y) / len(y)
            upstream = (error[:, None] * weights[2]) * (h > 0)
            gradients = [x.T @ upstream + 1e-4 * weights[0], upstream.sum(0),
                         h.T @ error + 1e-4 * weights[2], error.sum()]
            step += 1
            for j, gradient in enumerate(gradients):
                first[j] = .9 * first[j] + .1 * gradient
                second[j] = .999 * second[j] + .001 * gradient ** 2
                update = (first[j] / (1 - .9 ** step)) / (np.sqrt(second[j] / (1 - .999 ** step)) + 1e-8)
                weights[j] -= .001 * update
        _, valid_z = forward(valid_x, weights)
        loss = np.mean(np.logaddexp(0, valid_z) - valid_y * valid_z)
        if loss < best_loss - 1e-6:
            best_loss, best_epoch = float(loss), epoch
            best = [w.copy() for w in weights]
        if epoch - best_epoch >= 4:
            break
    if best is None:
        raise RuntimeError("MLP failed to reach a finite validation loss")
    return sigmoid(forward(test_x, best)[1]), best_epoch, best_loss


def run(raw, feature_path, baseline_path, output):
    frame = pd.read_csv(feature_path)
    base = load_cohort(raw)
    columns = [c for c in frame if c not in KEY + [LABEL]]
    data = frame.merge(base[KEY].assign(registration_index=np.arange(len(base))), on=KEY, validate="many_to_one")
    if len(data) != len(frame) or data.duplicated(KEY + ["landmark"]).any():
        raise ValueError("Invalid landmark cohort")
    key = ["protocol", "heldout", "seed", "landmark"]
    prediction_key = key + KEY + [LABEL]
    baseline = pd.read_csv(baseline_path, usecols=prediction_key)
    baseline = baseline.loc[baseline.protocol.str.startswith("forward_"), prediction_key].reset_index(drop=True)
    bounds = calendar_bounds(pd.read_csv(raw / "courses.csv"), base)
    results, predictions = [], []
    for protocol, domain, _, source, test in forward_folds(base, bounds, 30):
        if not len(source):
            continue
        protocol, held = f"forward_{protocol}", "_".join(domain)
        target = data.loc[data.registration_index.isin(test)]
        test_students = set(target.id_student)
        for seed in SEEDS:
            parts = partitions(base, source, seed)
            fit = data.loc[data.registration_index.isin(parts["fit"])]
            early = data.loc[data.registration_index.isin(parts["early_stop"])]
            if test_students & (set(fit.id_student) | set(early.id_student)) or set(fit.id_student) & set(early.id_student):
                raise ValueError("MLP partition overlap")
            p, epoch, loss = mlp(fit, early, target, columns, seed)
            prevalence = fit.groupby("landmark")[LABEL].mean()
            for day in LANDMARKS:
                select = target.landmark.eq(day).to_numpy()
                t = target.loc[select]
                y = t[LABEL].to_numpy()
                ident = dict(protocol=protocol, heldout=held, seed=seed, landmark=day)
                results.append(dict(**ident, model="mlp_hazard", at_risk=len(y), events=int(y.sum()),
                                    selected_epoch=epoch, source_validation_loss=loss,
                                    **metrics(y, p[select], True, prevalence.loc[day])))
                predictions.append(t[KEY + [LABEL]].assign(**ident, mlp_hazard=p[select]))
        print(f"Finished {protocol}/{held}", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(predictions[prediction_key], baseline)
    if not predictions.mlp_hazard.between(0, 1).all():
        raise ValueError("Invalid MLP probability")
    result = pd.DataFrame(results)
    domains = result.drop(columns=["seed", "at_risk", "events"]).groupby(
        ["protocol", "landmark", "model", "heldout"],
    ).mean()
    groups = domains.groupby(level=[0, 1, 2])
    summary = groups.mean().assign(worst_domain_auc=groups.roc_auc.min(),
                                   domains_with_auc=groups.roc_auc.count())
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "mlp_fold_metrics.csv", index=False)
    summary.to_csv(output / "mlp_macro_metrics.csv")
    predictions.to_csv(output / "mlp_predictions.csv.gz", index=False)
    print(summary.xs(("forward_new_module", 42)).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.data, args.features, args.baseline_predictions, args.output)


