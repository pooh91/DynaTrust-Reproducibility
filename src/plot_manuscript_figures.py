"""Generate manuscript figures from the verified DynaTrust tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

DAYS = [7, 14, 21, 28, 35, 42]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#703F8C"]


def export(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=320)
    plt.close(fig)


def run(results, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.constrained_layout.use": True})

    cohort = pd.read_csv(results / "features/landmark_feature_counts.csv").sort_values("landmark")
    assert cohort.landmark.tolist() == DAYS
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    bars = ax.bar(cohort.landmark, cohort.events, width=4.5, color=PALETTE[0])
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set(xlabel="Prediction day", ylabel="Withdrawals within seven days",
           xticks=DAYS, ylim=(0, cohort.events.max() * 1.18))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    export(fig, output, "figure_1_withdrawal_counts")

    data = pd.read_csv(results / "baselines/forward_baseline_table_with_intervals.csv")
    models = {"recency": "Recency", "logistic_hazard": "Logistic hazard",
              "wu_hgb_raw": "Wu-style HGB", "lightgbm_hazard": "LightGBM"}
    panels = {"forward_new_module": "A  Target module excluded",
              "forward_sibling": "B  Earlier same-module presentation available"}
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.0, 6.0))
    for ax, (protocol, title) in zip(axes, panels.items()):
        for color, marker, (model, label) in zip(PALETTE, ("o", "s", "^", "D"), models.items()):
            rows = data.loc[data.protocol.eq(protocol) & data.model.eq(model)].sort_values("landmark")
            assert rows.landmark.tolist() == DAYS
            ax.plot(rows.landmark, rows.ensemble_auc, color=color, marker=marker, label=label, lw=1.7, ms=4)
            ax.fill_between(rows.landmark, rows.ensemble_auc_lower_95, rows.ensemble_auc_upper_95,
                            color=color, alpha=.10, linewidth=0)
        ax.axhline(.5, color="#666666", ls=":", lw=1)
        ax.set(title=title, ylabel="Macro ROC AUC", xticks=DAYS, ylim=(.49, .89))
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(loc="upper center", ncol=4, fontsize=8, frameon=False)
    axes[-1].set_xlabel("Prediction day")
    export(fig, output, "figure_2_forward_auc")

    utility = pd.read_csv(results / "utility/alert_budget_intervals.csv")
    selected = utility.loc[utility.protocol.eq("forward_new_module") & utility.landmark.eq(42)]
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(7.0, 3.2))
    for ax, metric in zip(axes, ("recall", "precision")):
        for color, marker, (model, label) in zip(PALETTE, ("o", "s"), {
            "logistic_hazard": "Logistic hazard", "recency": "Recency",
        }.items()):
            rows = selected.loc[selected.model.eq(model) & selected.metric.eq(metric)].sort_values("budget_pct")
            assert rows.budget_pct.tolist() == [1, 2, 5, 10, 20]
            lower = (rows.estimate - rows.lower_95).clip(lower=0)
            upper = (rows.upper_95 - rows.estimate).clip(lower=0)
            ax.errorbar(rows.budget_pct, rows.estimate, yerr=[lower, upper], color=color, marker=marker,
                        label=label, lw=1.5, ms=4, capsize=3)
        ax.set(xlabel="Alert budget (%)", ylabel=metric.capitalize(), xticks=[1, 2, 5, 10, 20], ylim=(0, None))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    export(fig, output, "figure_3_alert_workload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.results, args.output)

