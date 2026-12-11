# DynaTrust reproducibility package

This repository contains experiment code, tests, configuration and aggregate tables.
Use the Open University Learning Analytics Dataset from https://doi.org/10.24432/C5KK69.
Download the seven official CSVs and point the pipeline at their directory.
The upstream dataset is CC BY 4.0. Check input hashes in results/audit/dataset_audit.csv.
Raw data and per-registration prediction or feature files are regenerated locally.

The verified run used Python 3.12.16, NumPy 2.5.5, pandas 3.0.1, scikit-learn 1.9.1,
SciPy 1.18.1, XGBoost 3.4.1, LightGBM 4.7.0 and the PyTorch 2.9.1 CPU build.

    python -m pip install numpy==2.5.5 pandas==3.0.1 scikit-learn==1.9.1 scipy==1.18.1 xgboost==3.4.1 lightgbm==4.7.0
    python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
    python -m unittest discover -s tests -v
    python src/reproduce.py run path/to/oulad runs/reproduction --dry-run
    python src/reproduce.py run path/to/oulad runs/reproduction

The run writes predictions and features into the run directory. Supplementary reviewer
analyses are saved under results/reviewer_addendum. This repository contains code and aggregate evidence. Registration-level predictions are generated locally with the commands above.

## Extended analyses

See [instructions and aggregate results](extensions/README.md) for four-model comparisons, simultaneous budget bands, recalibration, robustness, feature stability, intervention scenarios and the separate platform inactivity analysis. The original baseline remains available at commit fc308b2.
