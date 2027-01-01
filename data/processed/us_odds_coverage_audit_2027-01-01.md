# US Odds Coverage Audit

- Date: 2027-01-01
- Generated At (UTC): 2027-01-01T14:56:03.274470+00:00

## Source Coverage

- us_racecards: available=True, races=25, coverage=96.5%
- nyra_entries: available=True, races=10, coverage=100.0%
- oddsportal: available=False, races=0, coverage=0.0%

## Fallback Hierarchy

- 1) us_racecards_<date>.json (TVG/graphql ml_odds)
- 2) nyra_entries_<date>.json (NYRA ml_odds where available)
- 3) oddsportal_us_<date>.json (major stakes only)
- 4) last-known odds snapshot from previous day (stale flag required)
