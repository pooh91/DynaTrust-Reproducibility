# Institutional data request for external validation

Subject: De-identified course data for seven-day withdrawal forecast validation

Dear Institutional Research and Learning Analytics team,

We are seeking approval to evaluate a seven-day course-withdrawal forecast on recent, completed course presentations. The model was developed using historical Open University data. An independent institutional cohort would let us assess whether its predictions transfer to a different setting.

Could you confirm whether the following records are available for an approved research extract?

| Table | Minimum fields |
| --- | --- |
| Course presentations | Pseudonymous course and presentation keys, official start date, end date, and date through which withdrawal records are complete. |
| Course registrations | Stable pseudonymous student key, presentation key, enrollment date, effective date of any administrative withdrawal, and final registration status. If available, include the date the withdrawal was entered in the system. |
| Learning activity | Student and presentation keys and dated daily LMS activity counts. Please indicate whether a missing daily record represents no activity, unavailable logs, or both. |
| Assessments | Assessment and presentation keys, due dates, and dated submission records linked by pseudonymous student key. Grades are unnecessary for the primary analysis. |

The same pseudonymous key must link a student's records across courses within the extract. Please exclude names, contact information, student numbers, and free-text fields. A column dictionary describing date definitions, the date resolution, and any periods with incomplete activity logs would help us verify the six prediction windows. We would follow institutional approval, secure-transfer, access, and retention requirements.

We intend to evaluate withdrawals recorded in the seven days following each observation day, among registrations active at that point. Initial evaluation will hold the model fixed, where the available predictors support the existing specification. We plan to report aggregate discrimination, calibration, and alert workload. Individual records would stay in the approved research environment.

Thank you for considering the request.

## Incoming extract format and eligibility check

Use three UTF-8 CSV files with ISO dates (YYYY-MM-DD). Presentation and student keys must be de-identified and consistent across files.

| File | Required columns |
| --- | --- |
| presentations.csv | presentation_id, start_date, end_date, outcomes_through |
| registrations.csv | student_id, presentation_id, enrollment_date, withdrawn, withdrawal_date |
| activity.csv | student_id, presentation_id, date, interactions |

Use withdrawn=1 for a recorded administrative withdrawal and withdrawn=0 for other registrations. Leave withdrawal_date blank for the latter. An incomplete outcome window is flagged even when the registration is otherwise eligible.

    python src/check_external_extract.py path/to/extract external_intake_counts.csv

The script checks file structure, dates, registration linkage, withdrawal status, and seven-day follow-up. Its output contains aggregate counts only. Separately confirm missing-log semantics, assessment availability, and the feature mapping before running the frozen model.
