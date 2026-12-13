# US Ingestion Validation Report

- Date: 2026-12-14
- Status: **PASS**
- Generated At (UTC): 2026-12-13T21:28:52.069161+00:00

## Metrics

- Total races: 43
- Total runners: 393
- Unique tracks: 4
- ML odds coverage: 95.4%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-14.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-14.json
- [PASS] min_total_races: 43 >= 8
- [PASS] min_total_runners: 393 >= 50
- [PASS] min_ml_odds_coverage: 95.4% >= 50.0%
- [PASS] coverage_drift_guard: today=43 vs median=75.5, min_allowed=37.8
- [PASS] harness_source_coverage: 23 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=43, racecards_total=43
