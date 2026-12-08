"""Generate manuscript tables directly from a completed evidence directory."""
import argparse
from pathlib import Path

import pandas as pd

PROTOCOLS = {
    "forward_new_module": "Target module excluded",
    "forward_sibling": "Earlier presentation of target module available",
}
DISPLAY = {
    "source_prevalence": "Source prevalence", "recency": "Recency",
    "inactivity_7d": "Seven-day inactivity", "inactivity_14d": "Fourteen-day inactivity",
    "overdue_assessment": "Overdue assessment", "first_assessment_non_submission": "First assessment not submitted",
    "logistic_hazard": "Logistic hazard", "logistic_no_pre_course": "Logistic without pre-course activity",
    "cox_landmark": "Landmark Cox", "mlp_hazard": "MLP", "lstm_hazard": "LSTM",
    "gru_hazard": "GRU", "tcn_hazard": "TCN", "wu_hgb_raw": "Wu-style HGB, raw",
    "wu_hgb_platt": "Wu-style HGB, Platt", "random_forest": "Random forest",
    "xgboost_hazard": "XGBoost", "lightgbm_hazard": "LightGBM",
}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def ci(value, lower, upper, scale=1):
    p = 1 if scale == 100 else 3
    return f"{value * scale:.{p}f} ({lower * scale:.{p}f} to {upper * scale:.{p}f})"


def run(results, output):
    cohort = pd.read_csv(results / "features" / "landmark_feature_counts.csv")
    base = pd.read_csv(results / "baselines" / "forward_baseline_table_with_intervals.csv")
    utility = pd.read_csv(results / "utility" / "alert_budget_intervals.csv")
    calibration = pd.read_csv(results / "calibration" / "calibration_macro_metrics.csv")
    ici = pd.read_csv(results / "calibration" / "ici_macro_metrics.csv")
    conformal = pd.read_csv(results / "conformal" / "conformal_macro_metrics.csv")
    if len(base) != 216 or set(base.model) != DISPLAY.keys():
        raise ValueError("Incomplete forward baseline table")
    blocks = [
        "# DynaTrust manuscript evidence tables",
        "All tables are generated from the same results directory. The study concerns recorded "
        "withdrawals in the 2013–2014 Open University benchmark. It measures forecasting and review "
        "workload in those cohorts.",
        "## Six landmark cohort counts",
        table(["Day", "Registrations at risk", "Seven-day withdrawals", "Event rate"],
              [(r.landmark, f"{r.at_risk:,}", f"{r.events:,}", f"{r.events / r.at_risk:.2%}")
               for r in cohort.itertuples()]),
        "## Forward discrimination",
        "Each AUC is the equal-weight domain macro estimate for the five-seed ensemble. Intervals "
        "use student-clustered Bayesian bootstrap draws. Every model appears for every prediction day.",
    ]
    for protocol, title in PROTOCOLS.items():
        blocks.append(f"### {title}")
        data = base.loc[base.protocol.eq(protocol)]
        rows = []
        for model, label in DISPLAY.items():
            selected = data.loc[data.model.eq(model)].sort_values("landmark")
            rows.append([label, *(ci(r.ensemble_auc, r.ensemble_auc_lower_95, r.ensemble_auc_upper_95)
                                  for r in selected.itertuples())])
        blocks.append(table(["Configuration", *[f"Day {d}" for d in sorted(data.landmark.unique())]], rows))
    blocks.extend([
        "## Probability reliability",
        "The comparison covers the logistic hazard model under the target-module-excluded forward protocol. "
        "Brier skill is a seed-averaged domain macro estimate against source prevalence. ICI is based on "
        "the seed ensemble and is reported as a distinct estimand.",
    ])
    index = ["protocol", "landmark", "method"]
    cal = calibration.merge(ici[index + ["mean"]], on=index, validate="one_to_one")
    blocks.append(table(["Day", "Method", "Brier skill", "ICI"],
                        [(r.landmark, r.method, f"{r.source_brier_skill:.3f}", f"{r.mean:.4f}")
                         for r in cal.loc[cal.protocol.eq("forward_new_module")].itertuples()]))
    blocks.extend([
        "## Alerts at a ten percent budget",
        "Day 42, target module excluded. Point estimates and intervals apply to the model ensembles "
        "or to the paired difference shown. Precision and recall are percentages.",
    ])
    selected = utility.query("protocol == 'forward_new_module' and landmark == 42 and budget_pct == 10")
    blocks.append(table(["Model or comparison", "Precision", "Recall"],
                        [(DISPLAY.get(model, "Logistic minus recency"),
                          *(ci(row.estimate, row.lower_95, row.upper_95, 100)
                            for row in (group.set_index("metric").loc[metric] for metric in ("precision", "recall"))))
                         for model, group in selected.groupby("model", sort=False)]))
    blocks.extend([
        "## Conformal triage",
        "Day 42, target module excluded. The nominal source calibration level is 90%. "
        "The observed target class coverage describes this benchmark.",
    ])
    conformal = conformal.query("protocol == 'forward_new_module' and landmark == 42 and alpha == .1")
    blocks.append(table(["Conformal rule", "Withdrawal coverage", "Review if withdrawal admitted",
                         "Review singleton withdrawals", "Withdrawals flagged by singleton rule"],
                        [(r.method.replace("_", " "), f"{r.withdrawal_coverage:.1%}",
                          f"{r.positive_review_rate:.1%}", f"{r.singleton_review_rate:.1%}",
                          f"{r.singleton_review_recall:.1%}") for r in conformal.itertuples()]))
    blocks.extend([
        "## Factorial AUC contrasts",
        "Each cell holds the architecture fixed. The values average each controlled contrast over the "
        "other factors. Changing the endpoint changes the prediction task. Estimates have no paired intervals.",
    ])
    labels = {
        "target": "Next seven days versus eventual", "split": "Presentation holdout versus random",
        "grouped": "With versus without student grouping", "with_scores": "With versus without scores",
    }
    effect_rows = []
    for model, source in [("Logistic", "factorial_main_effects.csv"), ("MLP", "mlp_factorial_main_effects.csv")]:
        effects = pd.read_csv(results / "factorial" / source)
        for factor, group in effects.groupby("factor", sort=False):
            contrast = group.sort_values("landmark").mean_auc_change
            effect_rows.append([model, labels[factor], *(f"{value:+.3f}" for value in contrast)])
    blocks.append(table(["Model", "Contrast", *[f"Day {d}" for d in cohort.landmark]], effect_rows))
    blocks.extend([
        "## Robustness to thirty percent event loss",
        "Day 42, target module excluded. The same fitted logistic model is evaluated on the original "
        "and perturbed test rows. These are point estimates from one nested loss simulation.",
    ])
    robustness = []
    for label, name in [("Missing assessment records", "missing_assessment"),
                        ("Missing VLE records", "vle_missing"), ("Reduced recorded clicks", "vle_thinned")]:
        data = pd.read_csv(results / "robustness" / f"{name}_macro_metrics.csv")
        selected = data.query("protocol == 'forward_new_module' and landmark == 42").set_index("drop_pct")
        clean, degraded = selected.loc[0], selected.loc[30]
        robustness.append([label, f"{clean.roc_auc:.3f}", f"{degraded.roc_auc:.3f}",
                           f"{clean.recall_at_10pct:.1%}", f"{degraded.recall_at_10pct:.1%}"])
    blocks.append(table(["Scenario", "Clean AUC", "Perturbed AUC", "Clean recall", "Perturbed recall"], robustness))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.results, args.output)


