# US Ingestion Validation Report

- Date: 2026-12-16
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-16T02:21:14.874419+00:00

## Metrics

- Total races: 25
- Total runners: 213
- Unique tracks: 2
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-16.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-16.json
- [PASS] min_total_races: 25 >= 8
- [PASS] min_total_runners: 213 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [FAIL] coverage_drift_guard: today=25 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 25 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=25, racecards_total=25

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
