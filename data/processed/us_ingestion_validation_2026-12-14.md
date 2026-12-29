# US Ingestion Validation Report

- Date: 2026-12-14
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-15T01:30:45.508541+00:00

## Metrics

- Total races: 37
- Total runners: 330
- Unique tracks: 4
- ML odds coverage: 95.5%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-14.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-14.json
- [PASS] min_total_races: 37 >= 8
- [PASS] min_total_runners: 330 >= 50
- [PASS] min_ml_odds_coverage: 95.5% >= 50.0%
- [FAIL] coverage_drift_guard: today=37 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 17 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=37, racecards_total=37

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
