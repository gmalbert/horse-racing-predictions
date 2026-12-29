# US Ingestion Validation Report

- Date: 2026-12-23
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-22T13:58:31.711290+00:00

## Metrics

- Total races: 16
- Total runners: 135
- Unique tracks: 1
- ML odds coverage: 94.8%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-23.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-23.json
- [PASS] min_total_races: 16 >= 8
- [PASS] min_total_runners: 135 >= 50
- [PASS] min_ml_odds_coverage: 94.8% >= 50.0%
- [FAIL] coverage_drift_guard: today=16 vs median=40.0, min_allowed=20.0
- [PASS] harness_source_coverage: 16 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=16, racecards_total=16

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
