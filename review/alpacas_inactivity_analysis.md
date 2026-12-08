# KU Leuven ALPACAS companion analysis

Source: https://zenodo.org/records/17087849 (dataset.zip). Train on 2018–2019 and 2019–2020 (20,709 learner-course-week observations). Test on 2020–2021 (10,379 observations, including 1,890 inactivity events). Academic years form the split. Student identity overlap across years was not verified.

Use weeks 4–9 relative to each offering's first recorded activity, including only students with activity at or before the cutoff and offering-wide log coverage for the next seven days. The endpoint is zero recorded course interactions in those seven days. Students may contribute multiple weeks. Log coverage is inferred from the last activity in each offering. Administrative enrollment and withdrawal are unobserved in this analysis.

Score-free logistic regression uses week, days since last activity, active days and hits over seven days, and active days over 28 days. Feature scaling is fitted on the training years. The baseline ranks students by days since last activity.

| Held-out result | Logistic | Recency baseline |
| --- | ---: | ---: |
| AUROC | 0.909 | 0.847 |
| Average precision | 0.718 | 0.650 |

Logistic Brier score was 0.087. Held-out course AUROCs ranged from 0.843 to 0.948. These point estimates quantify an independent inactivity prediction task with a model trained on KU Leuven data. External validation of the OULAD-trained administrative withdrawal model remains open.

To reproduce, run src/alpacas_aggregate.ps1 with -Archive pointing to the downloaded zip, then run Node with src/alpacas_model.cjs and the generated dynatrust-alpacas-cluster.csv in the temporary directory. The accompanying JSON provides pooled and course-specific metrics.

## Paired uncertainty on the held-out year

A paired percentile bootstrap (2,000 replicates, seed 6216) resampled the 942 distinct published USER_ID values in the held-out activity-derived sample. All rows with the same value were carried together, including across offerings. The distinct ID count is not treated as a verified count of people across offerings. The fitted model and held-out offerings were fixed.

| Metric | Logistic 95% CI | Recency 95% CI | Logistic minus recency, 95% CI |
| --- | --- | --- | --- |
| AUROC | 0.900–0.917 | 0.834–0.860 | +0.061 (0.054–0.070) |
| Average precision | 0.686–0.747 | 0.615–0.683 | +0.068 (0.058–0.079) |

The intervals quantify test-sample uncertainty under published-ID clustering. They do not represent between-institution variability or validate administrative withdrawal.
