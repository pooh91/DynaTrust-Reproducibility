# External validation and related OULAD studies

The benchmark evaluates recorded withdrawal within seven days among course registrations eligible at the end of each landmark. A like-for-like external test needs an independent institution or platform, dated course starts and enrollments, dated administrative withdrawals with adequate follow-up, and event-level activity that can be cut off before prediction. Stable student keys allow repeated enrollments to be grouped. Report-entry dates, when available, support validation of the reporting-delay assumption.

## Screening results

| Candidate | Available evidence | Eligibility for the seven-day endpoint |
| --- | --- | --- |
| Universitat Politècnica de València student dropout dataset | Newer institutional cohorts with linked administrative and digital data. The public data descriptor reports monthly LMS and Wi-Fi summaries and defines dropout by two consecutive academic years without enrollment for students with pending credits. [Data descriptor](https://www.mdpi.com/2306-5729/10/10/162) and [public deposit](https://zenodo.org/records/17239943) | The documented outcome and feature timing do not reproduce a weekly course-withdrawal task. |
| XuetangX KDD Cup 2015 | Timestamped course activity, enrollment records and course windows. The competition objective labels dropout from absence of logged activity in the subsequent ten days. [Competition definition](https://www.biendata.net/competition/kddcup2015/) | The activity-based label differs from administrative withdrawal. It can support a separate disengagement study. |
| UCI Predict Students Dropout and Academic Success | Enrollment covariates, semester summaries and an end-of-program dropout, enrolled or graduate outcome. [UCI data dictionary](https://www.archive.ics.uci.edu/dataset/697/predict%20students%20dropout%20and%20academic%20success) | The published outcome is not dated at the course-registration level needed for weekly risk sets. |
| LMS analytics and explainable dropout prediction deposit | The archived data description lists course, semester, aggregate engagement, final grades and dropout status. [Data deposit](https://zenodo.org/records/20383569) | The documented fields lack the event dates and prediction-time histories required for this endpoint. |

The screen did not identify an eligible public external dataset among the candidates reviewed. The paper should limit its empirical claims to the Open University 2013–2014 benchmark. In-source chronological transfer and student exclusion test generalization across these historical presentations. They do not establish modern or cross-institution performance.

## Distinction from recent studies

Wu et al. evaluate calibrated histogram boosting, fairness, selective prediction and alert budgets on OULAD. These are directly related contributions. The quantitative comparison adapts their boosting and sigmoid calibration stages to the seven-day task. [Wu et al.](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0352867)

A recent assessment-trajectory study uses enrollment eligibility at Days 28, 56 and 84, temporal testing, a stricter student-disjoint test subset, score-free sensitivity, calibration and workload analyses. Its endpoint runs from each cutoff to the end of the presentation. DynaTrust fixes the horizon at seven days and compares target, split, grouping and score choices in a matched factorial. [Assessment trajectory study](https://www.mdpi.com/2306-5729/11/11/281)

Zhang and Duan compare multiple cumulative observation windows on OULAD and include grouped and chronological checks for a final withdrawal endpoint. Their study supports treating temporal and grouping checks as prior practice. DynaTrust's contribution claim should focus on controlled empirical contrasts for the fixed-horizon endpoint and the consequences for rare-event calibration and review workload. [Zhang and Duan](https://www.nature.com/articles/s41598-026-68508-4)

## Proposed manuscript wording

**Abstract.** We evaluate seven-day withdrawal forecasting at six landmarks using 2013–2014 registrations from a single distance-learning institution. The study measures performance across historical course presentations and does not establish transfer to current systems.

**Limitations.** No public candidate screened supplied the combination of dated administrative course withdrawals, enrollment timing and daily learning histories needed to recreate this endpoint. Differences in activity logging, withdrawal rules, assessment schedules and prevalence could change performance or review workload in contemporary cohorts.

**Response to the reviewer.** We retained OULAD as a historical benchmark because its linked registration, withdrawal, assessment and activity records support the specified seven-day endpoint. We screened independent public datasets and found differences in outcome definitions or time resolution that precluded a matched external test. The revised text explicitly limits the conclusions to the observed institution and period.

## KU Leuven ALPACAS

The dataset was deposited in 2025 and described in Scientific Data in 2026. It provides de-identified, timestamped Blackboard activity for two KU Leuven courses from 2018–2019 through 2020–2021. The documented outcomes are exam grades and course performance. The public data model does not document dated administrative withdrawal. It can support an independent clickstream or academic-risk study with a different outcome. [Data deposit](https://zenodo.org/records/17087849) · [Data descriptor](https://doi.org/10.1038/s41597-026-06821-3)

## UC Berkeley course transaction study

The study describes timestamped enrollments and drops between Fall 2016 and Spring 2022. The public Zenodo record contains the article PDF and links to analysis code. It does not provide the underlying enrollment transactions joined to daily learning activity. The study is a useful lead for institutional data access. [Study and deposit](https://zenodo.org/records/14907388)

## Minimum institutional extract for a matched test

Request three de-identified tables for completed recent course presentations. A shared study identifier should link each student across enrollments without names, email addresses, or student numbers.

- Presentations with a course key, presentation key, start date, end date and follow-up cutoff.
- Registrations with student and presentation keys, enrollment date, recorded administrative withdrawal date or confirmed non-withdrawal through follow-up, and the report-entry date if recorded.
- Learning events with the same linkage keys and dated daily VLE activity. A full feature replication also needs dated assessment submissions and archived deadlines.

Validate enrollment eligibility and at least seven days of outcome follow-up at every included landmark before scoring. Use the existing seven-day recorded withdrawal endpoint. A clickstream-only public analysis can evaluate a separately defined outcome, such as subsequent inactivity, but cannot establish external validity for administrative withdrawal.

## Independent test protocol

1. Use the institutional extract described in institutional_data_request.md. Confirm the effective withdrawal date, report-entry date if available, completeness of activity history, and the follow-up cutoff for each presentation.
2. Use Days 7, 14, 21, 28, 35 and 42. Include registrations with known enrollment by the cutoff and no effective withdrawal by it. Require complete outcome ascertainment over the next seven days for each evaluated presentation and cutoff.
3. Before inspecting target outcomes, lock the OULAD-trained model, feature mapping, source-fitted preprocessing and calibration. Treat incompatible predictors as a separate reduced-feature analysis trained on OULAD. Record which model was frozen and which external presentations were eligible.
4. Report cohort counts, event prevalence, within-presentation AUROC and average precision, calibration and 10% review-budget precision and recall. Use paired student-clustered intervals for comparisons to a recency baseline. Report any subsequent target calibration separately from the fixed-model test.

Status: the external cohort and dated administrative outcomes are still required. The KU Leuven companion predicts Blackboard inactivity.

## Updated public-data screen

The KU Leuven descriptor documents Blackboard interactions and course participation or exam performance. It does not document a public administrative withdrawal date for each course registration. The 2026 Zenodo dropout and LMS release documents aggregate engagement variables and a dropout status, without daily inputs or administrative event dates in its data dictionary. UC Berkeley researchers describe timestamped enrollment and drop transactions supplied through institutional channels. This is a potential institutional data request, rather than an available public joined extract for the DynaTrust endpoint.

[KU Leuven data descriptor](https://doi.org/10.1038/s41597-026-06821-3) · [2026 LMS dropout deposit](https://zenodo.org/records/20383767) · [UC Berkeley transaction study](https://educationaldatamining.org/EDM2023/proceedings/2023.EDM-short-papers.39/index.html)

The extract intake checker is in src/check_external_extract.py. A two-registration boundary test verified inclusion of a withdrawal exactly seven days after the landmark and exclusion of that registration from the next risk set. This was a software check of the intake rules.
