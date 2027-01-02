# US Ingestion Validation Report

- Date: 2027-01-02
- Status: **PASS**
- Generated At (UTC): 2027-01-02T13:37:01.891301+00:00

## Metrics

- Total races: 113
- Total runners: 1108
- Unique tracks: 11
- ML odds coverage: 98.2%

## Checks

- [PASS] racecards_file_exists: data/raw/us_racecards_2027-01-02.json
- [PASS] source_report_exists: data/raw/us_source_report_2027-01-02.json
- [PASS] min_total_races: 113 >= 8
- [PASS] min_total_runners: 1108 >= 50
- [PASS] min_ml_odds_coverage: 98.2% >= 50.0%
- [PASS] coverage_drift_guard: today=113 vs median=20.5, min_allowed=10.2
- [PASS] harness_source_coverage: 30 harness races; collection failures: none
- [PASS] thoroughbred_source_coverage: 83 Thoroughbred races; collection failures: CBY, CD, CT, DMR, ELP, FG, GP, HOU, KEE, LS, MNR, MTH, OP, PEN, PID, PRX, SA, TAM
- [PASS] source_report_total_matches_racecards: report_total=113, racecards_total=113
