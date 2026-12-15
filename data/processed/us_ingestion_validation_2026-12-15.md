# US Ingestion Validation Report

- Date: 2026-12-15
- Status: **PASS**
- Generated At (UTC): 2026-12-15T01:30:45.568328+00:00

## Metrics

- Total races: 45
- Total runners: 397
- Unique tracks: 4
- ML odds coverage: 95.5%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-15.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-15.json
- [PASS] min_total_races: 45 >= 8
- [PASS] min_total_runners: 397 >= 50
- [PASS] min_ml_odds_coverage: 95.5% >= 50.0%
- [PASS] coverage_drift_guard: today=45 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 25 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=45, racecards_total=45
