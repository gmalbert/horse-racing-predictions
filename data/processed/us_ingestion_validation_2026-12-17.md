# US Ingestion Validation Report

- Date: 2026-12-17
- Status: **PASS**
- Generated At (UTC): 2026-12-16T17:11:43.831619+00:00

## Metrics

- Total races: 40
- Total runners: 405
- Unique tracks: 4
- ML odds coverage: 94.1%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-17.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-17.json
- [PASS] min_total_races: 40 >= 8
- [PASS] min_total_runners: 405 >= 50
- [PASS] min_ml_odds_coverage: 94.1% >= 50.0%
- [PASS] coverage_drift_guard: today=40 vs median=73.0, min_allowed=36.5
- [PASS] harness_source_coverage: 32 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=40, racecards_total=40
