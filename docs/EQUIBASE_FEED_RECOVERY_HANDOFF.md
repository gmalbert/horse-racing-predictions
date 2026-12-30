# Equibase feed recovery and US racecard ingestion plan

**Repository:** [gmalbert/horse-racing-predictions](https://github.com/gmalbert/horse-racing-predictions)  
**Prepared:** December 26, 2026  
**Scope:** Keep the existing daily scraper and prediction/export pipeline operational; restore broader US Thoroughbred coverage through a permitted, reliable data source. This is an implementation handoff, not an assertion that new providers have been integrated or licensed.

**Status review:** December 29, 2026 — see section 9 below for what has been implemented since this handoff and what remains.

## 1. Recommendation

Do not replace the whole scraper or redesign the model. Replace the **unreliable Equibase collection path** with a provider adapter that returns the same normalized racecard records. Retain the NYRA and harness collectors, date-isolation fixes and existing validation. Keep the legacy Equibase parser available for offline regression tests and for a future expressly authorized feed.

In order:

1. Stop treating a block page or DNS failure as a legitimate empty card. Stop repeatedly requesting a blocked source; preserve the diagnostic. Do not bypass the access control with proxies, IP rotation, stealth browsers, CAPTCHA services or undocumented mirror discovery.
2. Evaluate SportStatsAPI with its free key in a private, read-only shadow run. It has a documented US racecard API and a distinct morning-line field. Verify the actual North American coverage, race-number field, breed and licensing before enabling production.
3. If its data meets our needs but its publishing rights or coverage do not, evaluate HorseRaceDatabase's North America plan and/or seek an official licensed Equibase feed. 
4. Keep the already-built Turf Archive adapter available, **disabled** until appropriate rights to automated collection, retention, model use and publication are established.
5. If no new source qualifies, publish correctly labeled partial coverage from existing authorized sources, not invented or stale Thoroughbred cards.

The goal is not to keep the old hostname on life support. It is to keep the same daily collection job working with trustworthy dated runner data.

## 2. What actually failed

Evidence from GitHub Actions and the uploaded validation artifacts:

| Date | Result | Observations |
|---|---|---|
| Dec. 23 | Partial | 16 harness races, 135 runners; broad Thoroughbred collection failed. |
| Dec. 24 | Provider unavailable | No fresh cards; 24 collection errors and 9 tracks not listed. |
| Dec. 26 | Partial recovery | 41 races, 417 runners, three tracks and 100% morning-line coverage; 30 harness races and 11 NYRA records. |
| Dec. 27 preview (collected Dec. 26) | Partial | 25 races, 254 runners, two tracks and 100% morning-line coverage. |

The Dec. 26 source report recorded 24 errors despite the successful workflow. The broad Thoroughbred track-source check failed for 18 named tracks. The NYRA rows are separately collected; the validator's zero-Thoroughbred-source check does **not** mean there were literally no Thoroughbred races in the combined data.

- `tvg.equibase.com`: DNS resolution failures in Python and Chromium. We do not yet know whether the old hostname is permanently retired or whether resolution is impaired in the runner environment.
- `www.equibase.com`: HTTP 200 served an anti-bot/interruption page instead of an entry card. A 200 alone does not establish collection success.
- Several independent track landing pages were accessible but did not contain supported, dated, runner-bearing cards. Others returned access errors. Do not treat a landing page as a racecard.
- The ingestion and React export both succeeded on Dec. 26, so the underlying issue is **source availability and coverage**, not the prediction model or React deployment. The resulting JSON is present on main; public-site delivery was not independently verified in that check.

Evidence:
- [Dec. 24 failed run](https://github.com/gmalbert/horse-racing-predictions/actions/runs/51597253889)
- [Dec. 26 successful ingestion run](https://github.com/gmalbert/horse-racing-predictions/actions/runs/51950488860), artifact ID 17913401525 (both dated source and validation reports inspected)
- [Dec. 26 source report](https://github.com/gmalbert/horse-racing-predictions/blob/30f6d30f31e89a0019197bea3c0ed6be07282251/data/raw/us_source_report_2026-12-26.json)
- [Dec. 26 validation report](https://github.com/gmalbert/horse-racing-predictions/blob/30f6d30f31e89a0019197bea3c0ed6be07282251/data/processed/us_ingestion_validation_2026-12-26.md)
- [React export run](https://github.com/gmalbert/horse-racing-predictions/actions/runs/51968228698)

## 3. Where to modify the repository

Existing source flow, verified against main and the merged PRs #85 and #86:

```text
.github/workflows/us_ingestion_guardrails.yml
  scripts/fetch_us_all_sources.py --date DATE --force
    scripts/run_t1_all_daily_pipeline.py
      pull_t1_*_tracks.py -> scripts/us_track_collector.py
      scripts/us_track_sources.py (track identity / source mapping)
    scripts/fetch_nyra_entries.py
    additional T2/T3 track groups
    scripts/us_track_turf_archive.py (permission-gated fallback)
    -> data/raw/us_racecards_DATE.json
    -> data/raw/us_source_report_DATE.json
  scripts/validate_us_ingestion.py
  scripts/audit_us_odds_coverage.py
  scripts/predict_us_races.py
  same sequence for tomorrow, isolated from today's publication
  validation artifacts and committed outputs
  scripts/export_web_data.py -> web/frontend/public/data/
```

The [existing collection documentation](https://github.com/gmalbert/horse-racing-predictions/blob/main/docs/US_TRACK_COLLECTION.md) documents all of these sources, prior regressions and error handling. Extend it in the same PR.

Recommended files:

| File | Proposed change |
|---|---|
| `scripts/us_track_collector.py` | Add source-specific permission/circuit-breaker checks before Equibase requests. Preserve error classification and offline parser tests. |
| `scripts/us_track_sources.py` | Maintain verified track IDs, aliases, region, breed and IANA timezone mapping. Separate source availability from track identity. |
| `scripts/us_track_sportstats.py` (new) | Documented API client, mapping, freshness and coverage diagnostics; private probe first. |
| `scripts/fetch_us_all_sources.py` | Invoke the permitted replacement after current source collection; merge missing whole track/date cards, report source counts and coverage. |
| `scripts/validate_us_ingestion.py` | Recognize replacement-source Thoroughbred rows without relaxing independent coverage guards. |
| `scripts/audit_us_odds_coverage.py` | Audit actual track morning lines separately from bookmaker, starting and model-derived prices. |
| `scripts/export_web_data.py` | Enforce source permissions at export; maintain partial/stale labels. |
| `.github/workflows/us_ingestion_guardrails.yml` | Wire secrets, opt-in source flags, diagnostics and job isolation; no publication of shadow fixtures. |
| `tests/test_sportstats_provider.py` (new) | Synthetic fixture tests covering pagination, mapping, odds provenance and failure modes. |

Existing PRs: [#85](https://github.com/gmalbert/horse-racing-predictions/pull/85) and [#86](https://github.com/gmalbert/horse-racing-predictions/pull/86). Do not undo them.

## 4. Replacement data sources: priority and tradeoffs

Prices and features checked December 26; actual credentials, samples and rights still need verification.

### A. SportStatsAPI — first evaluation

[Horse racing API](https://sportstatsapi.com/horse-racing-api/) | [Quickstart](https://sportstatsapi.com/docs/quickstart/) | [Race list](https://sportstatsapi.com/docs/api/horse-racing-races/) | [Runner list](https://sportstatsapi.com/docs/api/horse-racing-runners/) | [FAQ and data use](https://sportstatsapi.com/faq/)

- Free account, no payment card. Current limit 100 requests/day through Dec. 31, then 30/day from Jan. 1, 2027; five requests/minute. Free data is restricted to noncommercial use with attribution and a short date horizon.
- Vendor documents US racecards, runners, race/course details, track morning lines, post times, jockeys/trainers and next-day US results. It reports 2,594 US races from Nov. 22 to Dec. 21. This is vendor-reported, not a completed coverage audit.
- Important distinction: it documents morning-line fields on base racecards; separately packaged bookmaker odds are not required merely to obtain a published morning line. Confirm morning-line population with the actual free key. No need to purchase the bookmaker-odds add-on to validate this candidate.
- Use the bulk race list and, if needed, bulk runners with date and region filters, not per-runner requests. API dates are UTC, so fetch adjacent UTC dates when necessary and map to the track-local racing date.
- Race list example lacks an explicit race-number field and explicit breed. **These are integration blockers until verified**. Do not infer a program race number from list position or assume every USA card is Thoroughbred. Obtain a reliable documented field or independent authoritative matching reference.
- Paid horse-racing plan advertised at $79/month; rights for distributing an underlying data feed or public downloadable files are not automatically included. FAQ specifically prohibits handing on raw API datasets/feeds. Use a private trial, not the public repository, to benchmark.
- Vendor docs give a 1000-runner list maximum; actual responses may clamp it. Plan to conserve at least a third of quota for diagnostics and retry capacity.

### B. Existing Turf Archive adapter — useful but gated

[Source statement](https://turfarchive.com/about/) | [DRF subscriber agreement](https://www1.drf.com/admin/drfwebSubscriberAgreement.jsp)

- The existing adapter recovered 51 Thoroughbred races and 453 runners on Dec. 23 in testing and 30 races and 260 runners for Dec. 24. It understands track codes and dates; rejects uncertain short-distance breed, completed races and scratched entries.
- The upstream source credits Daily Racing Form for entry cards and morning lines. Public visibility does not establish permission to collect and redistribute that data.
- Keep `US_TURF_ARCHIVE_ALLOWED=false` (or unset). The existing gate is valid; do not circumvent it. Confirm the scope includes data rights from the original supplier, not merely permission from the downstream site.
- Test with synthetic data while waiting; use approved live source only after rights are confirmed.

### C. HorseRaceDatabase — strongest paid comparison

[North America API](https://horseracedatabase.com/product/usa-canada-dataset-api-subscription/) | [Licensing](https://horseracedatabase.com/licensing/) | [Terms](https://horseracedatabase.com/terms-and-conditions/)

- Essential €34.90/month: seven-day trial, 100 trial calls, card required; 12,000 calls/month after trial. Plus €39.90/month and Premium €49.90/month extend historical access.
- Nearly 90 US/Canadian tracks advertised; today and tomorrow's entries refreshed twice daily; date and post time local to track plus UTC. Existing repo documentation correctly warns that HRDB market-derived prices must not be mistaken for track morning lines.
- Internal-only use and independently derived outputs have different licensing from public racecard display. North American Essential + Starter publishing bundle is €79/month. It does not automatically authorize a public data download, feed or resale.
- Trial only with approval of auto-renewal and after confirming intended private data use. Check actual morning-line fields, track coverage, scratches, race numbers and storage rights before spending.

### D. Direct official Equibase access

[The Jockey Club Thoroughbred Data Hub announcement](https://jockeyclub.com/default.asp?area=10&section=Resources&story=1629) | [Equibase historical research dataset announcement](https://cms.equibase.com/node/262815)

- Prefer a licensed CSV/JSON/XML delivery or API with documented credentials, rate limits, allowed scope and stable identifiers. If approved automated website access is provided, use the exact authorized endpoint and conditions.
- The newly launched Thoroughbred Data Hub and incubator offer licensed industry data. The incubator's advertised starting point of $2,000 is for historical research/development data, **not a verified daily racecard feed quote**. The historical research dataset is not a current-card substitute.
- Equibase's automated-access and publication restrictions are documented in captured site notices (see [USPTO proceeding exhibit, Equibase Race Lens capture](https://ttabvue.uspto.gov/ttabvue/ttabvue-91242413-OPP-120.pdf#page=37)); check current terms and the applicable written license. Do not assume a normal subscription authorizes automated bulk collection.
- If a license is available, implement a dedicated reader and retain Equibase track/horse identifiers for historical continuity. Do not hardcode an alternate website URL or guess API routes.
- For a small hobby site, I would not make a major commitment before the free candidate is evaluated. No vendor has been contacted or account created for this handoff.

### E. Existing supplementary sources (not replacements for verified morning lines)

- [MoviOdds racing](https://moviodds.com/bet365-horse-racing-odds-api/) and [terms](https://moviodds.com/terms/): existing account; 5,000 calls/month free advertised. Offers racing cards, fixed prices, harness and results. Evaluate actual US track coverage and fields, without treating fixed win prices as prepublished morning lines.
- [The Racing API](https://www.theracingapi.com/): already used for GB; its base plan does not cover all US meetings. North America add-on availability and current coverage are unverified; vendor says add-ons unavailable to new subscribers.
- Official racetrack entries: retain individually authorized, documented, dated cards. Test actual runner tables, source licensing and track coverage. Never count generic race-day pages as successful cards.
- Avoid buying an Equibase scraping service merely because it works around the current anti-bot wall. It does not solve downstream rights or fragility.

## 5. Implementation plan

### Phase 1: fail closed at Equibase and preserve working sources

Introduce a proposed `US_EQUIBASE_ALLOWED` production control, default false absent expressly authorized automated access. A DNS failure should be diagnostic; do not guess a replacement origin. A confirmed block should stop further requests to that host for that run, not trigger attempts via another route. This control must also cover the TVG historical-results ingestion workflow, if it contacts the same source. Review the collector call sites and the historical workflow separately rather than assuming a single flag covers both.

Distinguish:
- `permission_not_configured`: no network request made;
- `provider_unavailable`: authorized fetch unavailable;
- `blocked`: provider access denied; stop further requests;
- `not_listed`: legitimate no listing, not proof of no race;
- `schema_invalid`: missing or changed expected fields;
- `partial`: some independently valid cards, missing other expected tracks;
- `fresh`: valid fresh records; may still have partial coverage;
- `stale`: last available dated snapshot, never new recommendations.

Existing today/tomorrow semantics: exit 0 fresh records (may be partial); 1 unexpected failure; 2 no fresh cards without documented failures; 4 documented provider unavailable with no fresh cards. Preserve these contracts and test both preview isolation and today failure.

### Phase 2: safe private trial

Create a **separate shadow CLI**, not a scheduled public workflow. It should read a key from the local environment, fetch dated JSON from the documented provider API, and emit aggregate diagnostic counts. Store any permitted raw trial responses only in a private non-versioned scratch dataset. Do not commit, upload to public artifacts or pass through the React exporter.

Proposed env variable names:
```dotenv
# Defaults; do not turn on production without confirmed rights
US_EQUIBASE_ALLOWED=false
US_TURF_ARCHIVE_ALLOWED=false
US_SPORTSTATS_SHADOW=false
US_SPORTSTATS_ALLOWED=false
US_SPORTSTATS_PUBLICATION_ALLOWED=false
SPORTSTATS_KEY=
```

The following **illustrative probe** uses a documented endpoint. Run only if the user has obtained the free key and accepted applicable private-use terms. It prints counts, not raw rows. It is not a production adapter or an assertion that every required field exists.

```python
import os
from collections import Counter
from datetime import date

import requests

BASE = "https://api.sportstatsapi.com/api/v1/horse-racing"

def probe_races(utc_day: str) -> dict:
    day = date.fromisoformat(utc_day).isoformat()
    if os.getenv("US_SPORTSTATS_SHADOW", "").lower() != "true":
        return {"status": "permission_not_configured"}
    key = os.getenv("SPORTSTATS_KEY")
    if not key:
        return {"status": "key_not_configured"}

    try:
        response = requests.get(
            f"{BASE}/races",
            params={"date": day, "region": "usa", "limit": 100},
            headers={"Authorization": f"Bearer {key}"},
            timeout=(5, 20),
        )
        if response.status_code in {401, 403, 429}:
            return {"status": "unavailable", "http": response.status_code,
                    "retry_after": response.headers.get("Retry-After")}
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return {"status": "request_or_json_error"}

    if not payload.get("success") or not isinstance(payload.get("data"), list):
        return {"status": "schema_invalid"}
    cards = payload["data"]
    fields = Counter(field for card in cards if isinstance(card, dict)
                     for field in card)
    return {
        "status": "probe_only",
        "utc_date": day,
        "race_rows_this_page": len(cards),
        "total_reported": payload.get("meta", {}).get("total"),
        "fields": dict(fields),
        "note": "First page only; not a complete coverage claim.",
    }
```

Next inspect the [race-list parameters](https://sportstatsapi.com/docs/api/horse-racing-races/) and [runner-list parameters](https://sportstatsapi.com/docs/api/horse-racing-runners/). Implement paginated requests using documented limit/offset or cursor behavior; verify completion, cap total calls, stop on 429 honoring Retry-After, and never log authorization headers or tokens. Monitor quota across sports since all keys share the free limit. Pace requests to provider limits.

### Phase 3: normalize with stable schema and provenance

Extend the source adapter to return the same `(report, races)` pair as `fetch_turf_archive(date_str)`. The existing merge currently expects a race date, track code, course, race number, race name, race time, distance/surface/class, type, source URL and a list of runners. Example **synthetic** fixture:

```json
{
  "date": "2026-12-26",
  "track": "SA",
  "course": "Santa Anita",
  "race_number": 3,
  "race": "Race 3",
  "race_name": "Race 3",
  "race_time": "4:30 PM ET",
  "distance": "6f",
  "surface": "Dirt",
  "race_class": "",
  "type": "Thoroughbred",
  "source": "ExampleLicensedProvider",
  "source_url": "https://example.invalid/races/123",
  "source_race_id": "example-123",
  "source_fetched_at_utc": "2026-12-26T14:00:00Z",
  "runners": [
    {"horse": "Synthetic Runner", "number": "1", "jockey": "Example Jockey",
     "trainer": "Example Trainer", "ml_odds": "5/2", "weight": "122"}
  ]
}
```

Mapping rules:
- Normalize track codes in the existing mapping, not free-text fuzzy matching. Retain original names and IDs (provider horse IDs namespaced by provider), especially across dual-use racecourses.
- Confirm **track-local race date, explicit race number and breed**; convert any UTC post to track IANA timezone before determining date, then render the existing ET display time if needed. Handle midnight UTC and DST.
- Check active declarations and source timestamps; reject completed/cancelled races for future cards and remove non-runners. Retain a separate scratch status if supported.
- Use only an explicit, verified track morning-line value for `ml_odds`. Store fixed bookmaker prices, HRDB calculated prices and final starting prices under distinct fields and their source timestamps. Missing is missing; never impute a line.
- Validate program numbers (including suffixes), weights, unique runners, expected totals, class/surface/distance units; reject mismatches instead of fabricating values. Do not count partially paged results as a full track card.
- Keep source-code and track-date/race/runner identity for reconciliation. Avoid leaking post-race results into pre-race features.

### Phase 4: integrate into existing merge, not a separate scraper

Proposed minimal call site in `fetch_us_all_sources.py` after existing NYRA/T1/T2/T3 merge and before constructing source counts. This snippet illustrates a deliberately conservative whole-track merge; it presupposes the implemented adapter passes date, completeness and breed validation and separate rights checks.

```python
# fetch_sportstats_cards() and licensed_for_publication() are proposed functions.
# The adapter itself must refuse access unless authorized.
sportstats_report = {"status": "permission_not_configured"}
sportstats_races = []
if (os.getenv("US_SPORTSTATS_ALLOWED", "").lower() == "true"
        and licensed_for_publication("sportstats")):
    sportstats_report, candidates = fetch_sportstats_cards(date_str)
    primary_tracks = {r["track"] for r in merged_races if r.get("runners")}
    sportstats_races = [
        r for r in candidates
        if r.get("track") and r["track"] not in primary_tracks
        and r.get("date") == date_str and r.get("runners")
        and r.get("type") == "Thoroughbred"
    ]
    merged_races.extend(sportstats_races)

# Add sportstats_races and sportstats_report to the source_counts and
# source report. Recompute primary tracks before trying the next
# authorized fallback. Deduplicate canonical race/runner identities.
```

The new provider should not overwrite NYRA or harness snapshots. Initially, fill only **whole missing track/date cards**. A later missing-race or partial-track repair should require verified complete official race lists and deterministic identity matching. Treat permission checks as source-specific approved configuration, not a claim that an environment flag creates a license.

Update validation to count new verified Thoroughbred races by normalized breed and provider provenance, not hardcoded legacy source names. Keep the existing minimum race/runner/odds/drift requirements, but add expected-track coverage and race completeness: 41 races on three tracks is not equivalent to broad national coverage. An independently confirmed non-racing day can be empty; an empty response from a blocked provider cannot.

### Phase 5: production workflow and publishing

- Secret: `SPORTSTATS_KEY` in GitHub Actions Secrets (never a repository variable, inline URL, committed .env or frontend setting); permission flags in Actions Variables with explicit defaults. Store the authorization record separately and document expiry/attribution.
- **No public raw data by default.** This repository currently commits raw racecards/source reports, predictions, CSVs and frontend JSON. Public CI artifacts and downloadable JSON can also redistribute records. For restricted plans, separate private collection/validation from public publishing; redact raw runner and vendor content and publish only expressly permitted derived outputs. If the existing schema exposes source rows, leave it unchanged for existing approved sources but block new-source rows from export until licensed.
- For a properly licensed feed, apply approved retention, provenance and attribution both to job artifacts and site; restrict access when needed. Confirm whether public Git history persists data beyond the permitted retention period.
- Suggested budget after Jan. 1: reserve no more than 20 of the 30 free daily requests for trial (all keys/sports share quota); query today/tomorrow and adjacent UTC dates only as necessary; use bulk calls and cache within permitted rights. Move to paid only if the trial proves insufficient and the provider is a good match.
- Schedule racecard refreshes once in the morning and one optional pre-race refresh, within applicable rate limits and site needs. Keep historical results as a distinct job, not mixed with upcoming predictions. Use bounded retries for transient authorized API 5xx, never for 401/403/confirmed block.
- Preserve workflows' today's publication and tomorrow preview separation. A preview outage must not erase today's already validated cards.

## 6. Coverage trial and acceptance gates

Evaluate at least seven normal racing days, ideally include weekend and multiple major venues. If free date/usage limits prevent historical retrieval, begin prospective monitoring. Compare against permitted official meeting schedules or already licensed references and independently known prior counts. Report aggregate counts; do not create a public data copy.

| Gate | Proposed target / action |
|---|---|
| Current track coverage | At least 90% of independently confirmed active target Thoroughbred tracks on normal racing days; report per-track failures and distinguish off days. |
| Card completeness | All races on accepted track/date cards; every race has a stable ID, date, confirmed number, breed and active runners. Reject ambiguity. |
| Runner matching | No duplicate program numbers within a race; compare names and field sizes with reference; flag coupled entries appropriately. |
| Morning line | Aim for >=95% when actually published; never lower the existing hard guard simply to green a run. |
| Date/time | No wrong-date cards, stale snapshots, cancelled or completed races admitted as upcoming; DST and UTC boundary tests pass. |
| Existing sources | NYRA and harness totals preserved when replacing missing TB tracks. |
| Trial cost | Under documented quota; no unapproved automatic charges. |
| Rights | Automated retrieval, storage, derived modeling, attribution and publication approved for the intended deployment. |

Record each provider status/date, request and failure counts, active track list, source counts, freshness, missing-field rates, duplicates, and coverage deltas. Compare validation report against the merged payload before prediction/export. The goal is better coverage, not merely a passing workflow.

## 7. Test and rollout checklist

Add offline synthetic fixtures, not copied third-party cards:

- HTTP 200 block page, DNS failure and authorization gate make no unauthorized network retries.
- Missing API key, 401, 403, 429, timeout, 500, invalid JSON, schema drift and incomplete pagination.
- Valid API response with morning line and fixed odds; missing ML remains empty; final prices and results never become pre-race features.
- Stable track identity, explicit race number, breed, scratch, cancellation, completion, time zone crossing midnight, neighboring UTC dates, and mixed track breeds.
- Existing NYRA/harness rows untouched; fallback overlap deduplication, source total reconciliation and complete-track semantics.
- Default-disabled source produces no network calls; shadow fixtures never persist to public tracked files or exports; publication gate rejects raw restricted fields.
- Today's collection succeeds even if tomorrow returns provider unavailable; empty and stale current-day cases do not publish fresh data.
- Run regression tests plus new provider tests:

```bash
python -m pytest tests/test_t1_parser_hardening.py \
  tests/test_freshness_repairs.py tests/test_predict_us_races.py \
  tests/test_turf_archive_fallback.py tests/test_us_ingestion_preview.py \
  tests/test_sportstats_provider.py -q
```

(The final file is proposed; add it before running.)

Use a new branch, e.g. `fix/us-equibase-provider-recovery`. First PR should be safely deployable with all new network integrations off; demonstrate offline tests and current fixture replays. After authorized shadow trial and explicit rights verification, enable one provider in a separate reviewed change. Validate hosted ingestion job, artifact reports, frontend data export and actual deployed data freshness. Rollback by disabling the new provider, returning to partial approved sources, without reverting #85/#86.

## 8. Immediate next steps

1. Implement the permission/circuit-breaker and provider contract without live scraping. Confirm no hidden legacy Equibase call sites in historical-results jobs.
2. Greg obtains a free SportStatsAPI key if he wants to evaluate it; set `SPORTSTATS_KEY` in local private environment. No card is required.
3. Run seven-day private trial, verify exact fields, track mapping, real morning-line coverage and rights. Benchmark HorseRaceDatabase if gaps remain.
4. If appropriate written permission is obtained for Turf Archive or official Equibase data, test through the same adapter contract instead of special-casing the model. If free providers fail, choose the cheapest licensed feed that meets the coverage and publication requirements.
5. Do not make production publishing changes or sign up for a paid plan without the corresponding approval.

**Bottom line:** We already have a robust daily ingestion and export pipeline. Today’s 41 races prove it still works when providers return cards. The missing piece is a stable, authorized national Thoroughbred data source. SportStatsAPI is the first low-cost experiment; preserve the existing Turf Archive implementation and Equibase data-model compatibility, without depending on evading blocked website access.

## 9. Status update — December 29, 2026

A review of this handoff against the repository (main at `38c8be1`, plus the
`fix/export-missing-race-names` branch) found the following.

### Implemented

- **Phase 1 — Equibase fail-closed control** on `fix/export-missing-race-names` (working tree,
  pending commit at this review). `scripts/us_track_collector.py` adds `equibase_allowed()`
  (reads `US_EQUIBASE_ALLOWED`, default false) and gates every fetch to `*.equibase.com`
  inside `fetch_page`, so queued card URLs and discovered links cannot bypass it. Without
  permission no network request is made and the attempt records
  `error_kind: permission_not_configured`. A confirmed block (HTTP 401/403 or an anti-bot
  marker) opens a per-host circuit for the rest of the `pull_tracks` run: later requests to
  that host are skipped as `blocked` (transport `circuit-breaker`). DNS failures remain
  diagnostic (`dns`) and do not open the circuit. The workflow job env wires
  `US_EQUIBASE_ALLOWED: ${{ vars.US_EQUIBASE_ALLOWED }}`; regression tests were added to
  `tests/test_t1_parser_hardening.py` and `docs/US_TRACK_COLLECTION.md` documents the control.
- **Turf Archive fallback already on main.** `scripts/us_track_turf_archive.py` is wired after
  NYRA/T1/T2/T3 in `scripts/fetch_us_all_sources.py`, gated by `US_TURF_ARCHIVE_ALLOWED`
  (Actions variable, default unset), and covered by `tests/test_turf_archive_fallback.py` and
  `tests/test_us_ingestion_preview.py`. The Dec 26 report confirms `turf_archive` emitted
  `permission_not_configured` with 0 races.
- **Call-site review.** No scheduled workflow invokes `equibase_scraper.py`,
  `fetch_equibase_entries.py`, `fetch_equibase_results.py`, `fetch_equibase_historical.py` or
  `parse_equibase_charts.py`. The TVG historical-results workflow (`scripts/fetch_tvg_results.py`)
  calls `api.tvg.com` GraphQL, not an Equibase host, so the flag does not apply there. Only
  `us_track_collector.py` is on a scheduled Equibase path. The legacy Equibase scripts remain
  un-gated and un-scheduled; gate them only if they are ever wired into a workflow.
- **Branch sync.** `fix/export-missing-race-names` was merged with `origin/main` (`38c8be1`)
  in merge commit `150602e`; the merge base is `3d8333e`, the missing-race-names fix already
  on main via PR #77. Main's PRs #80/#82/#85/#86 supersede the branch's later hardening and
  rebrand commits. The one genuinely unmerged branch change is the DRF harness parser
  robustness fix in `us_track_collector.py` (a missing/mismatched `weather` block is
  tolerated; `selectedDate` formats and Unix seconds/milliseconds post times are accepted)
  plus its regression test. That is the only diff between the branch and main.

### Dec 26 evidence (re-checked)

- 24 `collection_error` rows: 23 with `dns`/`blocked` attempts, one also `not_found`; all 18
  TB/QH tracks failed.
- Combined payload: 41 races = 11 NYRA + 30 harness; `turf_archive` status
  `permission_not_configured`.

### Gaps found

- `validate_us_ingestion.py`'s `thoroughbred_source_coverage` counts only races whose
  `type == "Thoroughbred"`. `scripts/fetch_nyra_entries.py` never sets `type`, so Dec 26
  reported "0 Thoroughbred races" (FAIL) despite the 11 NYRA races being Thoroughbred.
  Normalize NYRA rows or count by provenance before relying on that check.
- Phases 2–3 are not started: no `scripts/us_track_sportstats.py`, shadow CLI or
  `tests/test_sportstats_provider.py`. Only `US_EQUIBASE_ALLOWED` and
  `US_TURF_ARCHIVE_ALLOWED` are implemented environment controls; `US_SPORTSTATS_*`
  variables are not read anywhere.
- No bypass of Equibase access controls was implemented, and none should be. The DNS/block
  responses are enforced access controls; the collector now fails closed. Continue through
  an authorized Equibase feed (option D), track-official entry pages, or a licensed provider
  (options A/C).

### Open items

- Commit the Phase 1 changes on `fix/export-missing-race-names`.
- Decide whether a collection that produced nothing because Equibase is gated should report
  `collection_status: permission_not_configured` instead of `provider_unavailable` (exit
  code 4 is preserved either way).
- Obtain a SportStatsAPI free key and run the Phase 2 shadow probe; verify race number,
  breed, morning-line coverage and rights before enabling a production adapter.
- Fix the NYRA `type` gap so the Thoroughbred coverage check reflects NYRA rows.
