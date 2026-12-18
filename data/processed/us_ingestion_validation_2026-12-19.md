# US Ingestion Validation Report

- Date: 2026-12-19
- Status: **PASS**
- Generated At (UTC): 2026-12-18T12:41:06.977798+00:00

## Metrics

- Total races: 48
- Total runners: 474
- Unique tracks: 4
- ML odds coverage: 93.9%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-19.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-19.json
- [PASS] min_total_races: 48 >= 8
- [PASS] min_total_runners: 474 >= 50
- [PASS] min_ml_odds_coverage: 93.9% >= 50.0%
- [PASS] coverage_drift_guard: today=48 vs median=61.0, min_allowed=30.5
- [PASS] harness_source_coverage: 39 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=48, racecards_total=48
