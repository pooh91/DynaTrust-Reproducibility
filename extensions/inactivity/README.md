# Cross-institution transfer for seven-day platform inactivity

This test uses public Open University activity records (OULAD, 2013–2014) for training and KU Leuven ALPACAS Blackboard records from 2020–2021 for testing. Both datasets use Weeks 4–9 relative to the first recorded offering activity. Include learners with prior recorded activity and offering-wide log coverage through the end of the seven-day forecast window. A positive observation has zero recorded interactions during that window. Absence of activity is a platform-log outcome.

Both fitted models use the same five activity and timing features, including log-transformed recency and weekly interactions, with preprocessing estimated on their respective training data. The OULAD model uses no KU Leuven data for fitting or calibration. The within-KU-Leuven comparator trains on 2018–2020 offerings. Recency is a ranking baseline. Brier skill in the output uses OULAD training prevalence for both probability models.

Paired AUROC intervals use 1,000 exponential student-weight draws on published ALPACAS learner IDs. They condition on fixed fitted models and held-out offerings. Cross-offering identity linkage is unverified. Activity counts can differ semantically across platforms, and complete windows are inferred from offering-wide observed log dates. The test provides evidence for cross-institution inactivity transfer and does not evaluate administrative withdrawal.

Reproduce from the project root after running alpacas_aggregate.ps1 on the public ALPACAS archive:

    python src/run_inactivity_transfer.py path/to/studentVle.csv path/to/dynatrust-alpacas-cluster.csv path/to/output

Datasets: https://doi.org/10.24432/C5KK69 and https://zenodo.org/records/17087849
