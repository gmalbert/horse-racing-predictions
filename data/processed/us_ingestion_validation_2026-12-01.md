# US Ingestion Validation Report

- Date: 2026-12-01
- Status: **PASS**
- Generated At (UTC): 2026-11-30T19:05:55.744988+00:00

## Metrics

- Total races: 54
- Total runners: 443
- Unique tracks: 5
- ML odds coverage: 95.9%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-01.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-01.json
- [PASS] min_total_races: 54 >= 8
- [PASS] min_total_runners: 443 >= 50
- [PASS] min_ml_odds_coverage: 95.9% >= 50.0%
- [PASS] coverage_drift_guard: today=54 vs median=83.5, min_allowed=41.8
- [PASS] harness_source_coverage: 27 harness races; collection failures: none
- [PASS] source_report_total_matches_racecards: report_total=54, racecards_total=54
