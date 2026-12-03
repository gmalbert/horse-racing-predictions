# US Ingestion Validation Report

- Date: 2026-12-03
- Status: **PASS**
- Generated At (UTC): 2026-12-03T07:11:46.096212+00:00

## Metrics

- Total races: 90
- Total runners: 793
- Unique tracks: 10
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-03.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-03.json
- [PASS] min_total_races: 90 >= 8
- [PASS] min_total_runners: 793 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=90 vs median=81.5, min_allowed=40.8
- [PASS] harness_source_coverage: 34 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=90, racecards_total=90
