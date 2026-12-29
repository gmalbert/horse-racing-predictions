# US Ingestion Validation Report

- Date: 2026-12-05
- Status: **PASS**
- Generated At (UTC): 2026-12-05T15:37:49.791540+00:00

## Metrics

- Total races: 121
- Total runners: 1073
- Unique tracks: 12
- ML odds coverage: 97.8%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-05.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-05.json
- [PASS] min_total_races: 121 >= 8
- [PASS] min_total_runners: 1073 >= 50
- [PASS] min_ml_odds_coverage: 97.8% >= 50.0%
- [PASS] coverage_drift_guard: today=121 vs median=81.5, min_allowed=40.8
- [PASS] harness_source_coverage: 29 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=121, racecards_total=121
