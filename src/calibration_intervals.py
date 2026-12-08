"""Estimate rare-event calibration error and reliability intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_oulad import KEY
from run_baselines import LABEL
from run_calibration import logit

METHODS = ["raw", "platt", "isotonic"]
KEYS = ["protocol", "heldout", "landmark"]


def integrated_calibration_index(p, y):
    # Local-constant Gaussian smoother over predicted log odds, evaluated on a grid.
    z = logit(p)
    if np.ptp(z) <= 1e-10:
        return float(np.mean(np.abs(p - y.mean()))), 0.0
    bandwidth = max(.15, 1.06 * z.std() * len(z) ** (-.2))
    edges = np.linspace(z.min(), z.max(), 257)
    centers = (edges[:-1] + edges[1:]) / 2
    count = np.histogram(z, edges)[0]
    events = np.histogram(z, edges, weights=y)[0]
    occupied = count > 0
    distance = (centers[:, None] - centers[None, occupied]) / bandwidth
    log_kernel = -.5 * distance ** 2
    kernel = np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True))
    estimate = (kernel @ events[occupied]) / (kernel @ count[occupied])
    smooth = np.interp(z, centers, estimate)
    return float(np.mean(np.abs(p - smooth))), bandwidth


def reliability(p, y, students, rng, simultaneous=False):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.searchsorted(edges[1:-1], p, side="left")
    labels, inverse_bins = np.unique(bins, return_inverse=True)
    unique, inverse_students = np.unique(students, return_inverse=True)
    counts = np.zeros((len(unique), len(labels)))
    event_counts = np.zeros_like(counts)
    np.add.at(counts, (inverse_students, inverse_bins), 1)
    np.add.at(event_counts, (inverse_students, inverse_bins), y)
    draws = []
    for start in range(0, 1000, 100):
        weights = rng.exponential(size=(min(100, 1000 - start), len(unique)))
        draws.append((weights @ event_counts) / (weights @ counts))
    draws = np.concatenate(draws)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    point = event_counts.sum(axis=0) / counts.sum(axis=0)
    radius = np.quantile(np.max(np.abs(draws - point), axis=1), .95) if simultaneous else None
    for i, label in enumerate(labels):
        mask = bins == label
        yield dict(bin=int(label) + 1, highest_risk=i == len(labels) - 1,
                   at_risk=int(mask.sum()), events=int(y[mask].sum()),
                   distinct_students=int(counts[:, i].astype(bool).sum()),
                   mean_risk=p[mask].mean(), observed_rate=y[mask].mean(),
                   observed_lower_95=low[i], observed_upper_95=high[i],
                   **({"simultaneous_lower_95": max(0, point[i] - radius),
                       "simultaneous_upper_95": min(1, point[i] + radius)} if simultaneous else {}))


def run(path, output, simultaneous=False):
    cols = KEYS + KEY + [LABEL]
    raw = pd.read_csv(path, usecols=cols + ["seed"] + METHODS)
    if raw.duplicated(cols + ["seed"]).any() or not raw.groupby(cols).seed.nunique().eq(5).all():
        raise ValueError("Missing or duplicate seed predictions")
    data = raw.groupby(cols, as_index=False)[METHODS].mean()
    del raw
    scores, bins = [], []
    for ident, frame in data.groupby(KEYS):
        y = frame[LABEL].to_numpy()
        student = frame.id_student.to_numpy()
        for method in METHODS:
            p = frame[method].to_numpy()
            if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
                raise ValueError("Invalid probabilities")
            prefix = dict(zip(KEYS, ident), method=method)
            ici, bandwidth = integrated_calibration_index(p, y)
            scores.append(dict(**prefix, at_risk=len(y), events=int(y.sum()), ici=ici, bandwidth=bandwidth))
            # Common random weights across methods within a held-out domain.
            bins.extend(dict(**prefix, **row) for row in reliability(p, y, student, np.random.default_rng(2026), simultaneous))
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(scores)
    curves = pd.DataFrame(bins)
    if simultaneous:
        curves.to_csv(output / "reliability_simultaneous_bands.csv", index=False)
        return
    result.to_csv(output / "ici_domain_metrics.csv", index=False)
    curves.to_csv(output / "reliability_ensemble_intervals.csv", index=False)
    curves.loc[curves.highest_risk].to_csv(output / "highest_risk_bins.csv", index=False)
    summary = result.groupby(["protocol", "landmark", "method"]).ici.agg(["mean", "count"])
    summary.to_csv(output / "ici_macro_metrics.csv")
    print(f"{len(result):,} domain/landmark/method estimates and {len(curves):,} reliability intervals")
    print(summary.xs(("forward_new_module", 42)).round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--simultaneous", action="store_true")
    args = parser.parse_args()
    run(args.predictions, args.output, args.simultaneous)



