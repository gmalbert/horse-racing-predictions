# US Ingestion Validation Report

- Date: 2026-12-13
- Status: **PASS**
- Generated At (UTC): 2026-12-12T22:05:54.807437+00:00

## Metrics

- Total races: 71
- Total runners: 620
- Unique tracks: 7
- ML odds coverage: 98.2%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-13.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-13.json
- [PASS] min_total_races: 71 >= 8
- [PASS] min_total_runners: 620 >= 50
- [PASS] min_ml_odds_coverage: 98.2% >= 50.0%
- [PASS] coverage_drift_guard: today=71 vs median=80.5, min_allowed=40.2
- [PASS] harness_source_coverage: 16 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=71, racecards_total=71
