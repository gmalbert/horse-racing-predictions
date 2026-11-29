# US Ingestion Validation Report

- Date: 2026-11-30
- Status: **PASS**
- Generated At (UTC): 2026-11-29T15:34:22.841493+00:00

## Metrics

- Total races: 51
- Total runners: 431
- Unique tracks: 5
- ML odds coverage: 96.8%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-11-30.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-11-30.json
- [PASS] min_total_races: 51 >= 8
- [PASS] min_total_runners: 431 >= 50
- [PASS] min_ml_odds_coverage: 96.8% >= 50.0%
- [PASS] coverage_drift_guard: today=51 vs median=83.5, min_allowed=41.8
- [PASS] harness_source_coverage: 24 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=51, racecards_total=51
