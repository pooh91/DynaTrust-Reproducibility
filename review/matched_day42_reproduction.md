# Reproduce the Day 42 workload comparison

The local archive bundles the experiment code, aggregate estimates and input references. Download the official OULAD tables from https://doi.org/10.24432/C5KK69 and follow the archive README to set up the environment.

    python src/reproduce.py run path/to/oulad runs/reproduction
    python src/matched_day42_workload.py runs/reproduction/baselines results/matched_day42

The second command checks one-to-one prediction alignment by protocol, held-out fold, seed, registration and outcome. It then averages five seed predictions and computes matched student-weighted intervals. The outputs are matched_day42_primary.csv and matched_day42_budget.csv. The latter includes both forward protocols and the 1%, 2%, 5%, 10% and 20% review budgets.

A public archive URL has not been assigned. This local archive omits registration-level predictions, which the first command regenerates.
