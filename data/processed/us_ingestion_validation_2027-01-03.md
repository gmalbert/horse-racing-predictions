# US Ingestion Validation Report

- Date: 2027-01-03
- Status: **PASS**
- Generated At (UTC): 2027-01-02T13:40:22.182954+00:00

## Metrics

- Total races: 79
- Total runners: 685
- Unique tracks: 8
- ML odds coverage: 99.6%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2027-01-03.json
- [PASS] source_report_exists: data/raw/us_source_report_2027-01-03.json
- [PASS] min_total_races: 79 >= 8
- [PASS] min_total_runners: 685 >= 50
- [PASS] min_ml_odds_coverage: 99.6% >= 50.0%
- [PASS] coverage_drift_guard: today=79 vs median=20.5, min_allowed=10.2
- [PASS] harness_source_coverage: 15 harness races; collection failures: none
- [PASS] thoroughbred_source_coverage: 64 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=79, racecards_total=79
