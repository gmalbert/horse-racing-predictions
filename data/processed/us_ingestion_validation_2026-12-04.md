# US Ingestion Validation Report

- Date: 2026-12-04
- Status: **PASS**
- Generated At (UTC): 2026-12-03T07:11:46.155332+00:00

## Metrics

- Total races: 100
- Total runners: 877
- Unique tracks: 11
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-04.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-04.json
- [PASS] min_total_races: 100 >= 8
- [PASS] min_total_runners: 877 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=100 vs median=81.5, min_allowed=40.8
- [PASS] harness_source_coverage: 24 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=100, racecards_total=100
