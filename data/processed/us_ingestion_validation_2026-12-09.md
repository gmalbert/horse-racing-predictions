# US Ingestion Validation Report

- Date: 2026-12-09
- Status: **PASS**
- Generated At (UTC): 2026-12-08T18:15:55.681892+00:00

## Metrics

- Total races: 75
- Total runners: 642
- Unique tracks: 8
- ML odds coverage: 96.6%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-09.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-09.json
- [PASS] min_total_races: 75 >= 8
- [PASS] min_total_runners: 642 >= 50
- [PASS] min_ml_odds_coverage: 96.6% >= 50.0%
- [PASS] coverage_drift_guard: today=75 vs median=75.0, min_allowed=37.5
- [PASS] harness_source_coverage: 25 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=75, racecards_total=75
