# US Ingestion Validation Report

- Date: 2026-12-27
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-26T13:03:35.178885+00:00

## Metrics

- Total races: 25
- Total runners: 254
- Unique tracks: 2
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-27.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-27.json
- [PASS] min_total_races: 25 >= 8
- [PASS] min_total_runners: 254 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [PASS] coverage_drift_guard: today=25 vs median=35.0, min_allowed=17.5
- [PASS] harness_source_coverage: 15 harness races; collection failures: none
- [FAIL] thoroughbred_source_coverage: 0 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=25, racecards_total=25
