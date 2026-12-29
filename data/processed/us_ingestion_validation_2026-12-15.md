# US Ingestion Validation Report

- Date: 2026-12-15
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-16T02:21:14.818877+00:00

## Metrics

- Total races: 8
- Total runners: 71
- Unique tracks: 2
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-15.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-15.json
- [PASS] min_total_races: 8 >= 8
- [PASS] min_total_runners: 71 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [FAIL] coverage_drift_guard: today=8 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 8 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=8, racecards_total=8

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
