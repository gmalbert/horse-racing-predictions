# US Ingestion Validation Report

- Date: 2026-12-01
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-02T02:16:26.537562+00:00

## Metrics

- Total races: 40
- Total runners: 300
- Unique tracks: 5
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-01.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-01.json
- [PASS] min_total_races: 40 >= 8
- [PASS] min_total_runners: 300 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [FAIL] coverage_drift_guard: today=40 vs median=83.5, min_allowed=41.8
- [PASS] harness_source_coverage: 13 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=40, racecards_total=40

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
