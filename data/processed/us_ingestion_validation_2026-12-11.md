# US Ingestion Validation Report

- Date: 2026-12-11
- Status: **PASS**
- Generated At (UTC): 2026-12-11T23:25:24.197046+00:00

## Metrics

- Total races: 110
- Total runners: 919
- Unique tracks: 12
- ML odds coverage: 98.8%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-11.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-11.json
- [PASS] min_total_races: 110 >= 8
- [PASS] min_total_runners: 919 >= 50
- [PASS] min_ml_odds_coverage: 98.8% >= 50.0%
- [PASS] coverage_drift_guard: today=110 vs median=80.5, min_allowed=40.2
- [PASS] harness_source_coverage: 24 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=110, racecards_total=110
