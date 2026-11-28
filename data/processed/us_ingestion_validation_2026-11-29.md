# US Ingestion Validation Report

- Date: 2026-11-29
- Status: **PASS**
- Generated At (UTC): 2026-11-28T15:33:29.615347+00:00

## Metrics

- Total races: 85
- Total runners: 789
- Unique tracks: 8
- ML odds coverage: 98.7%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-11-29.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-11-29.json
- [PASS] min_total_races: 85 >= 8
- [PASS] min_total_runners: 789 >= 50
- [PASS] min_ml_odds_coverage: 98.7% >= 50.0%
- [PASS] coverage_drift_guard: today=85 vs median=81.5, min_allowed=40.8
- [PASS] harness_source_coverage: 16 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=85, racecards_total=85
