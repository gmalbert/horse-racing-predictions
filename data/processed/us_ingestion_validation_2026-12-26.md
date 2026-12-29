# US Ingestion Validation Report

- Date: 2026-12-26
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-26T12:59:05.628934+00:00

## Metrics

- Total races: 41
- Total runners: 417
- Unique tracks: 3
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-26.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-26.json
- [PASS] min_total_races: 41 >= 8
- [PASS] min_total_runners: 417 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=41 vs median=35.0, min_allowed=17.5
- [PASS] harness_source_coverage: 30 harness races; collection failures: none
- [FAIL] thoroughbred_source_coverage: 0 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=41, racecards_total=41
