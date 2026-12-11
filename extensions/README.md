# DynaTrust extended analyses

Run from the repository root using the pinned base environment. The specific Python scripts below expect the original seven OULAD files in data/oulad and the fresh pipeline output in results under a working directory. Keep this working directory outside the checkout. The published tables are aggregates. Do not upload raw inputs, individual scores or derived feature files.

Use a fresh working directory with no results subfolder. Copy the repository src folder to WORK/src, put the seven OULAD CSVs in WORK/data/oulad and replace WORK with its absolute path. The two matched references for verification are copied from the original release after the main run.

    python src/reproduce.py run WORK/data/oulad WORK/results

Copy results/reviewer_addendum from the checkout into WORK/results/reviewer_addendum. Use a separate empty local scratch directory as the current folder for the next commands. Replace REPO and WORK with absolute paths. Matplotlib 3.11.2 was used for figures.

    python REPO/extensions/fit_extended.py WORK
    python REPO/extensions/compare_extended.py WORK
    python REPO/extensions/plot_extended.py
    python REPO/extensions/workload.py WORK
    python REPO/extensions/loss_repeat.py WORK
    python REPO/extensions/reliability.py WORK

The first script regenerates private_scores.csv.gz locally and verifies raw LightGBM scores against the pipeline. It uses five seeds per fold, the fixed source fit split and separate probability-calibration split. Platt maps use clipped logits and a ridge penalty of 0.01 on the slope. Single-class source splits use a smoothed constant for Platt. Calibration is fitted separately by seed, landmark and source fold before averaging. The raw model determines review rankings. No KU Leuven data enter this withdrawal analysis.

The second script validates all original workload point estimates and the reduced logistic ensemble AUROC at every landmark in both protocols. Reduced logistic removes six weekly counts. Capacity uses the ceiling of the budget times the size of each presentation, with fractional credit at ties. Precision includes all presentations. Recall, AUROC and average precision omit single-class presentations. mean_cases is the mean number detected per presentation. Multiply by 13 or 9 for totals. The 1,000-draw original comparison is retained in the original aggregate folder. New intervals use 2,000 exponential draws shared across all observations of each student. Pointwise bounds are percentiles. sim_lo and sim_hi use the 95th percentile of the maximum absolute standardized deviation across the five budgets around the unweighted estimate for one contrast, metric and protocol. They do not adjust across models, protocols or landmarks. Coefficients are held fixed.

In skill.csv, platt and isotonic refer to recalibrated LightGBM. ensemble_calibration.csv from the earlier reliability script instead reports logistic recalibration. Group stability is baseline AUROC minus AUROC after shuffling a group together within a presentation. Five permutations per group describe reliance and do not estimate causal effects. The precision–recall plot takes the first score threshold reaching each target recall level. risk_bins.csv uses pooled quantile groups. cost_scenarios.csv is illustrative and uses a hypothetical hourly cost of 30.

The historical subgroup and companion analyses use src/run_historical_transfer.py with WORK/results/baselines and an output folder, and src/run_inactivity_transfer.py with the inputs described in inactivity/README.md. KU Leuven measures platform inactivity. No independent administrative withdrawal outcomes were available there.
