# US Ingestion Validation Report

- Date: 2026-12-12
- Status: **PASS**
- Generated At (UTC): 2026-12-12T22:05:54.752428+00:00

## Metrics

- Total races: 129
- Total runners: 1120
- Unique tracks: 13
- ML odds coverage: 97.5%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-12.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-12.json
- [PASS] min_total_races: 129 >= 8
- [PASS] min_total_runners: 1120 >= 50
- [PASS] min_ml_odds_coverage: 97.5% >= 50.0%
- [PASS] coverage_drift_guard: today=129 vs median=80.5, min_allowed=40.2
- [PASS] harness_source_coverage: 36 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=129, racecards_total=129
