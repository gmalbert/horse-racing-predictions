# US Ingestion Validation Report

- Date: 2026-12-06
- Status: **PASS**
- Generated At (UTC): 2026-12-06T15:40:35.386626+00:00

## Metrics

- Total races: 68
- Total runners: 553
- Unique tracks: 7
- ML odds coverage: 98.6%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-06.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-06.json
- [PASS] min_total_races: 68 >= 8
- [PASS] min_total_runners: 553 >= 50
- [PASS] min_ml_odds_coverage: 98.6% >= 50.0%
- [PASS] coverage_drift_guard: today=68 vs median=81.5, min_allowed=40.8
- [PASS] harness_source_coverage: 15 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=68, racecards_total=68
