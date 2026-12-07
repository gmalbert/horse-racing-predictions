# US Ingestion Validation Report

- Date: 2026-12-08
- Status: **PASS**
- Generated At (UTC): 2026-12-07T19:14:12.217015+00:00

## Metrics

- Total races: 54
- Total runners: 462
- Unique tracks: 5
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-08.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-08.json
- [PASS] min_total_races: 54 >= 8
- [PASS] min_total_runners: 462 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=54 vs median=78.5, min_allowed=39.2
- [PASS] harness_source_coverage: 26 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=54, racecards_total=54
