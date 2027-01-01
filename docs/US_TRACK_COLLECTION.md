# US track entry collection

`scripts/us_track_sources.py` holds the track landing pages and the independent
Equibase/USTA identifiers. The three `pull_t1_*_tracks.py` commands and the
additional-source groups use `us_track_collector.py`.

## Source selection

Thoroughbred and quarter-horse collectors request the dated Equibase full card
on `tvg.equibase.com`, with `www.equibase.com` and the official track page as
fallbacks. Equibase requests only happen when `US_EQUIBASE_ALLOWED=true`; see
"Equibase access control" below. When the Equibase/USTA path yields nothing,
the all-sources merge can fill whole missing track cards from Turf Archive or
TVG's GraphQL entries API; see the December 2026 and January 2027 sections.
Harness collectors use USTA's mobile track
listing, select the link whose text matches the requested full date, and load
that card. They do not invent an API endpoint or assume that a track's homepage
contains runners.

Verified source examples:

- [Los Alamitos entries](https://www.losalamitos.com/ECE.aspx?ver=1)
- [Zia Park racing](https://www.ziaparkcasino.com/racing)
- [Sunland Park racing](https://sunland-park.com/racing/)
- [Delta Downs racing information](https://deltadowns.boydgaming.com/racing/racing-information)
- [Plainridge racing and its USTA entries link](https://www.plainridgeparkcasino.com/racing)
- [Running Aces racing](https://runaces.com/racing/live-racing/)
- [Scioto's official racing URL, listed by the Ohio commission](https://racing.ohio.gov/ohio-racetracks/scioto-downs)
- [Ellis Park's current racing page](https://www.ellisparkowensborogaming.com/racing/)

## Recovery and validation

Requests use HTTP/1.1 first. Transport failures can retry in a fresh browser
page; every page closes even if navigation fails. Chromium's HTTP/2 fallback
is disabled for the affected servers. TLS verification remains enabled.
Access-denied responses switch to independent public sources. They are not
retried indefinitely.

Each track has a 70-second budget — 100 seconds on Equibase tracks, where the
challenge handshake can spend up to a minute across fresh sessions — and at
most seven candidate URLs. Each breed
collects at most three tracks concurrently, and the master pipeline runs the
three breeds concurrently. Discovered links rank dated entries ahead of general
entry pages; results, news, purchases and unrelated domains are excluded or
deprioritized.

The provider's card heading must confirm the track and full requested date.
A date in a URL or calendar selector alone is insufficient. Runner tables use
named columns and retain program numbers, post positions, jockeys/drivers,
trainers, weights and morning-line odds. Scratched runners and USTA result cards
are excluded. Generic landing-page summaries cannot become new canonical
entry records. Historical summary parsing remains available for old snapshots.

## Diagnostics

Per-track JSON and uploaded group reports retain every attempted URL, final
redirect URL, HTTP status, transport, full exception and error category. A track
is `ok`, `not_listed`, or `collection_error`. `not_listed` means the provider has
no published card in the inspected date window; it does not assert that racing
was cancelled or that entries will never be published.

The all-sources report includes `collection_errors`. When no usable races are
collected, source failures exit with code 1. An empty run without collection
errors exits with code 2. Only the latter can defer tomorrow's optional workflow
publication. Any published cards still require the normal volume, odds and
drift checks.

Empty canonical outputs retain CSV headers. Blank legacy history CSVs can be
read and repaired by a subsequent append, and runner identity is included in
deduplication so runners in the same race do not overwrite one another.

## Equibase access control

Equibase collection is opt-in. Requests to `*.equibase.com` are made only when
`US_EQUIBASE_ALLOWED=true` (or the repository Actions variable of the same
name); otherwise no network request is made and the attempt is recorded as
`permission_not_configured`. The gate sits in `us_track_collector.fetch_page`,
so discovered links cannot bypass it.

A confirmed block from any host (HTTP 401/403 or an anti-bot page) opens a
circuit for that host for the remainder of the collection run: later requests
to the same host are skipped and recorded as `blocked` instead of requesting
it again. Equibase interstitials are classified before the circuit opens: a
pending challenge is polled within the same session, and a pinned rejection
retries in fresh browser contexts; only exhausted sessions record `blocked`.
DNS failures stay diagnostic (`dns`) and do not open the circuit.
The circuit resets at the start of each `pull_tracks` run.

The TVG historical-results workflow (`fetch_tvg_results.py`) calls
`api.tvg.com`, not an Equibase host, so the flag does not apply there. The
legacy `equibase_scraper.py` and `fetch_equibase_*` scripts are not scheduled
by any workflow; the Equibase parser remains available for offline
regression tests and any future expressly authorized feed.

## Verification on October 25, 2026

Live collection for October 26 recovered 50 races and 438 runners from
Mountaineer, Parx, Rosecroft, Plainridge and Yonkers. Replaying those captured
responses through the merger and ingestion validator passed the volume and
odds checks (420/438 runners had morning-line odds). The isolated replay had
no historical drift baseline. Prediction generation produced 438 rows using
the local model and default history features in the isolated directory.

Additional live checks recovered October 24 cards for Charles Town, Delta Downs
and Evangeline Downs, and October 25 cards for Los Alamitos and Northfield.
These local checks do not establish network access from a GitHub-hosted runner;
the workflow must be run after publication to verify that environment.

Run offline regressions with:

```powershell
python -m pytest tests/test_t1_parser_hardening.py tests/test_freshness_repairs.py tests/test_predict_us_races.py -q
```


## GitHub harness recovery on October 26, 2026

GitHub-hosted runners timed out connecting to `m.ustrotting.com`, losing
Rosecroft, Plainridge, and Yonkers despite collecting 17 thoroughbred races.
The collector now falls back to USTA's independent desktop host at
`https://racing.ustrotting.com/default.aspx`. Each track uses a separate HTTP
session, posts the server-issued ASP.NET form state, selects the requested
non-qualifying card date, and follows the site's full-card control.

Desktop parsing verifies the track and full date in each race heading,
uses named columns including their colspans, reads both alternating row
classes, and excludes scratches and result tables. The primary driver is
kept separately from alternates. Cards missing races advertised as entries
in the desktop summary are rejected. Diagnostics retain each desktop step.

The local desktop check recovered 13 Rosecroft races (113 runners),
11 Plainridge races (84 runners), and 9 Yonkers races (70 runners) for
October 26. GitHub-runner verification is recorded in the follow-up PR.
The ingestion validator rejects complete harness-source loss even if
thoroughbred volume meets its thresholds; confirmed unlisted dates remain
valid empty coverage for that source group.


A later GitHub runner could reach neither USTA host. Therefore USTA desktop
is a tertiary recovery path, and the public JSON used by DRF Harness entry
pages is now the independent provider fallback after a mobile failure.
Its track is selected from the provider's dated track list. Each race must
match the requested track, selected full date, and actual post timestamp
converted to America/New_York. Completed/cancelled races and scratches are
excluded; morning-line odds, full driver/trainer names, and runner positions
are retained. This avoids depending on Equibase's harness mirror, which does
not carry morning-line odds.

The pull-request verification directly calls this independent provider for
every collected harness track and compares race numbers. Zero tracks is a
failure, so a skipped comparison cannot be reported as successful recovery.

## December 23, 2026: Thoroughbred fallback

The December 23 hosted run's T1-through-T3 diagnostics show DNS errors on the
Equibase mirror and blocks on the primary site: 16 Northfield harness races
(135 runners) survived, but no Thoroughbred races did. The following day's
collection had 24 recorded provider errors and no usable races.

The existing Turf Archive fallback was exercised against its publicly viewable
dated entries pages. The initial implementation recovered 42 / 30 races for
December 23 / 24, dropping the entire Turfway card and two standalone-yard
races of uncertain breed at Turf Paradise. The repaired parser recovered 51
Thoroughbred races / 453 runners across six tracks on December 23, and 30 /
260 across three tracks on December 24. All accepted runners had a reported
morning line and weight. The two unclassified short-distance cards remain
excluded, not mislabeled. Replays use aggregate diagnostic counts only; no
third-party card content is checked in as test data.

**Do not enable production collection until reuse has been authorized.**
Turf Archive's [source statement](https://turfarchive.com/about/) identifies
DRF as its entries and morning-line supplier. Public visibility and an allowed
robots path are not evidence of permission to republish that information.
Set repository Actions variable `US_TURF_ARCHIVE_ALLOWED=true` only after
confirming the applicable data rights include the intended collection and
public display. The fallback defaults off; it emits
`permission_not_configured` without contacting the site otherwise.
For authorized local runs, use the equivalent environment variable.
If enabled, it adds dated cards only for tracks missing from the primary
collection, never replaces an available primary track or publishes
placeholder runners. A missing Thoroughbred feed is independently flagged
as partial even if harness volume is large.

Other options:
- [MoviOdds racing API](https://moviodds.com/bet365-horse-racing-odds-api/) is
  available with the existing free account and [terms](https://moviodds.com/terms/)
  allow own-site use, subject to its restrictions. Its racecard data is worth
  evaluating; it returns sportsbook fixed prices, not track morning lines.
  Do not insert those into `ml_odds` or bypass the morning-line guard.
  Actual US track coverage and the detailed-card field availability remain
  to be verified with the account's key.
- The existing Racing API account is free; its North American coverage is a
  separate add-on, currently unavailable to new add-on subscribers. It is
  not a drop-in US provider on the current plan.
- [HorseRaceDatabase's US/Canada API](https://horseracedatabase.com/product/usa-canada-dataset-api-subscription/)
  publishes about 90 tracks' racecards; its public-site
  [publisher licence](https://horseracedatabase.com/licensing/) is separate
  (US/Canada bundle advertised at EUR 79/month). It provides fixed market
  prices rather than assured track morning lines. Verify the exact fields
  and redistribution scope before buying or integrating.

## January 1, 2027: TVG entries and Equibase challenge hardening

The Equibase recovery investigation confirmed two facts. The
`tvg.equibase.com` mirror no longer resolves (NXDOMAIN), and
`www.equibase.com` sits behind an Imperva/Incapsula WAF that issues a verdict
per browser session: roughly one session in three reaches the real card, the
rest receive a "Pardon Our Interruption" interstitial, and a pinned rejection
answers "Request unsuccessful. Incapsula incident ID". Retries from the same
session do not help; fresh sessions and changing egress IPs do.

`us_track_collector.py` now classifies those interstitials instead of treating
them as blocks. A pending challenge is polled for up to `EQUIBASE_CHALLENGE_WAIT`
(15 s) inside the same session; a pinned rejection retries in up to
`EQUIBASE_CHALLENGE_RETRIES` (2) additional fresh browser contexts, each closed
after use. Only exhausted sessions record `blocked` and open the host circuit,
so a transient WAF verdict no longer forfeits a whole collection run. Equibase
tracks get a 100-second budget for the handshake. All browser launches
(`us_track_collector.pull_tracks`, `fetch_racecards_browser._launch_context`,
`scrape_rp_odds._launch_browser`) route through `vpn_egress.browser_proxy_options()`
when `RACING_POST_PROXY_URL` is set — the Gluetun WireGuard loopback proxies
(127.0.0.1:18881–18883), periodically rotated the same way as the other repos'
VPN setups. Equibase's per-session verdicts make the rotating egress the
practical local route; GitHub-hosted runners remain unverified against the WAF.

The independent feed is TVG's public GraphQL entries API
(`scripts/us_track_tvg.py`, `https://api.tvg.com/cosmo/v1/graphql`, profile
`PORT-Generic`, unauthenticated, `Origin`/`Referer` `https://www.tvg.com`).
TVG — FanDuel Racing — renders the same dated racecards its site shows, for
Thoroughbred and Harness cards alike, and `fetch_tvg_results.py` already
depends on the endpoint. The adapter maps each race to the canonical contract
and absorbs TVG's shapes: `number` arrives as a String, `purse` as a float,
integer odds as `{numerator, denominator: null}` (rendered `20/1` for the
strict fractional parser), Northfield appears as track code `NFL` (aliased to
the registry's `NTH`), and GT3/SX5 pick-N specials are excluded as unknown
tracks. Status, breed and Eastern-day filters drop off-the-board, finished,
cancelled and other-day cards; harness runners carry the driver in `driver`
and leave `draw`/`weight` empty when TVG omits them.

The merge fills whole missing track cards only — a track already served by
NYRA, T1–T3 keeps its preferred source — with the same semantics as Turf
Archive, gated by `US_TVG_ENTRIES_ALLOWED` at both the adapter and the call
site. `fetch_nyra_entries.py` now stamps `"type": "Thoroughbred"` on its
races (and `_ingest_nyra` backfills it), so the validator's Thoroughbred
source checks see NYRA cards instead of skipping them.

Verified live on January 1, 2027: 71 races / 618 runners across Belmont,
Fair Grounds, Gulfstream, Oaklawn, Tampa Bay and Turf Paradise (Thoroughbred)
plus Northfield Park (Harness); morning-line coverage 618/618; GT3/SX5
excluded. Offline regressions: `tests/test_tvg_entries.py` (mapping, gates,
merge integration) and `tests/test_equibase_challenge.py` (classification,
fresh-context retries, proxy-aware launch). The workflow env wires
`US_TVG_ENTRIES_ALLOWED` from the same-named repository variable; the gate
defaults off like the others. SportStatsAPI was set aside for now.
