# US Ingestion Validation Report

- Date: 2026-12-20
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-19T12:01:56.372730+00:00

## Metrics

- Total races: 25
- Total runners: 240
- Unique tracks: 2
- ML odds coverage: 99.2%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-20.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-20.json
- [PASS] min_total_races: 25 >= 8
- [PASS] min_total_runners: 240 >= 50
- [PASS] min_ml_odds_coverage: 99.2% >= 50.0%
- [FAIL] coverage_drift_guard: today=25 vs median=52.5, min_allowed=26.2
- [PASS] harness_source_coverage: 15 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=25, racecards_total=25

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
