# US Ingestion Validation Report

- Date: 2026-12-19
- Status: **PASS**
- Generated At (UTC): 2026-12-19T12:01:56.318830+00:00

## Metrics

- Total races: 49
- Total runners: 490
- Unique tracks: 4
- ML odds coverage: 94.1%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-19.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-19.json
- [PASS] min_total_races: 49 >= 8
- [PASS] min_total_runners: 490 >= 50
- [PASS] min_ml_odds_coverage: 94.1% >= 50.0%
- [PASS] coverage_drift_guard: today=49 vs median=61.0, min_allowed=30.5
- [PASS] harness_source_coverage: 39 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=49, racecards_total=49
