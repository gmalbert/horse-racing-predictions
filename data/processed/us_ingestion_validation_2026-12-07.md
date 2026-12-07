# US Ingestion Validation Report

- Date: 2026-12-07
- Status: **PASS**
- Generated At (UTC): 2026-12-07T19:14:12.157907+00:00

## Metrics

- Total races: 51
- Total runners: 391
- Unique tracks: 5
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-07.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-07.json
- [PASS] min_total_races: 51 >= 8
- [PASS] min_total_runners: 391 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=51 vs median=78.5, min_allowed=39.2
- [PASS] harness_source_coverage: 23 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=51, racecards_total=51
