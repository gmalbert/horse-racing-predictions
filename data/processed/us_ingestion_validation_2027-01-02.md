# US Ingestion Validation Report

- Date: 2027-01-02
- Status: **PARTIAL**
- Generated At (UTC): 2027-01-01T14:59:06.207666+00:00

## Metrics

- Total races: 40
- Total runners: 397
- Unique tracks: 3
- ML odds coverage: 95.0%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2027-01-02.json
- [PASS] source_report_exists: data/raw/us_source_report_2027-01-02.json
- [PASS] min_total_races: 40 >= 8
- [PASS] min_total_runners: 397 >= 50
- [PASS] min_ml_odds_coverage: 95.0% >= 50.0%
- [PASS] coverage_drift_guard: today=40 vs median=20.5, min_allowed=10.2
- [PASS] harness_source_coverage: 30 harness races; collection failures: none
- [FAIL] thoroughbred_source_coverage: 0 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=40, racecards_total=40
