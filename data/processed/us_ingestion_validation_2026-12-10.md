# US Ingestion Validation Report

- Date: 2026-12-10
- Status: **PASS**
- Generated At (UTC): 2026-12-10T22:39:09.757086+00:00

## Metrics

- Total races: 88
- Total runners: 747
- Unique tracks: 10
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-10.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-10.json
- [PASS] min_total_races: 88 >= 8
- [PASS] min_total_runners: 747 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=88 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 33 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=88, racecards_total=88
