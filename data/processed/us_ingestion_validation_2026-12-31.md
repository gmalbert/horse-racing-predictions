# US Ingestion Validation Report

- Date: 2026-12-31
- Status: **PARTIAL**
- Generated At (UTC): 2026-12-31T14:29:37.268017+00:00

## Metrics

- Total races: 10
- Total runners: 119
- Unique tracks: 1
- ML odds coverage: 100.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2026-12-31.json
- [PASS] source_report_exists: data/raw/us_source_report_2026-12-31.json
- [PASS] min_total_races: 10 >= 8
- [PASS] min_total_runners: 119 >= 50
- [PASS] min_ml_odds_coverage: 100.0% >= 50.0%
- [FAIL] coverage_drift_guard: today=10 vs median=25.0, min_allowed=12.5
- [PASS] harness_source_coverage: 0 harness races; collection failures: none
- [FAIL] thoroughbred_source_coverage: 0 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=10, racecards_total=10

## Alerts

- Coverage drift detected: race volume significantly below recent baseline.
