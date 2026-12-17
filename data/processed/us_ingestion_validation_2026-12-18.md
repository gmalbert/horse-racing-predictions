# US Ingestion Validation Report

- Date: 2026-12-18
- Status: **PASS**
- Generated At (UTC): 2026-12-17T13:04:11.814289+00:00

## Metrics

- Total races: 35
- Total runners: 334
- Unique tracks: 3
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-18.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-18.json
- [PASS] min_total_races: 35 >= 8
- [PASS] min_total_runners: 334 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=35 vs median=69.5, min_allowed=34.8
- [PASS] harness_source_coverage: 25 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=35, racecards_total=35
