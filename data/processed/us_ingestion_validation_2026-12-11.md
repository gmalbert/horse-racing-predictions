# US Ingestion Validation Report

- Date: 2026-12-11
- Status: **PASS**
- Generated At (UTC): 2026-12-10T22:39:09.839671+00:00

## Metrics

- Total races: 110
- Total runners: 1010
- Unique tracks: 12
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-11.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-11.json
- [PASS] min_total_races: 110 >= 8
- [PASS] min_total_runners: 1010 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=110 vs median=80.5, min_allowed=40.2
- [PASS] harness_source_coverage: 24 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=110, racecards_total=110
