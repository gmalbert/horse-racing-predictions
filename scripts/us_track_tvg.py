"""Collect dated US entry cards from TVG's public GraphQL entries API.

TVG (FanDuel Racing) renders the same dated racecards its site shows: race
metadata, runners with jockeys/trainers/weights, program numbers and track
morning-line odds, for Thoroughbred and Harness tracks alike. The endpoint is
public and unauthenticated, and the historical-results workflows already
depend on it. Returns the same (report, races) pair as fetch_turf_archive so
the all-sources merge can fill whole missing track cards.

Gate: US_TVG_ENTRIES_ALLOWED=true (the merge also checks it at the call site).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from us_track_collector import clean, error_kind
from us_track_sources import ALL_TRACKS

GQL_URL = "https://api.tvg.com/cosmo/v1/graphql"
GQL_HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Origin": "https://www.tvg.com",
    "Referer": "https://www.tvg.com/",
    "Accept": "application/json",
}
WAGER_PROFILE = "PORT-Generic"

# NYRA and small winter tracks are absent from the Equibase/USTA collection
# registry but do appear on TVG's US cards; their course names fall back to
# the provider's own trackName.
EXTRA_US_CODES = {"AQU", "BEL", "MVR", "SAR", "TUP", "TP"}

# TVG codes that differ from the collection registry. Northfield races under
# "NFL" on TVG but "NTH" everywhere else; keeping one code per track stops the
# merge from treating the same card as two tracks.
TRACK_ALIASES = {"NFL": "NTH"}

# Entries semantics: anything already off the board, finished or cancelled is
# not an entries card. Unknown statuses are kept rather than guessed at.
SKIP_STATUSES = {"race off", "off", "finished", "final", "results", "resulted",
                 "canceled", "cancelled", "abandoned", "closed"}

QUERY_RACE_DAY = """
query getRaceDayEntries($profile: String!) {
  races(profile: $profile, filter: { includeCountries: ["USA"] }) {
    tvgRaceId
    number
    raceDate
    trackCode
    trackName
    postTime
    distance
    purse
    numRunners
    status { name }
    type { name }
    surface { name }
    raceClass { name }
    bettingInterests {
      biNumber
      morningLineOdds { numerator denominator }
      runners { horseName jockey trainer weight scratched }
    }
  }
}
"""


def tvg_entries_allowed():
    """TVG entries are opt-in until the published-data rights are confirmed."""
    return os.getenv("US_TVG_ENTRIES_ALLOWED", "").strip().lower() == "true"


def _gql(query, variables, retries=3):
    """Post one GraphQL request; return (data, errors) after bounded retries."""
    errors = []
    for attempt in range(retries):
        try:
            response = requests.post(GQL_URL, headers=GQL_HEADERS,
                                     json={"query": query, "variables": variables},
                                     timeout=(10, 30))
            response.raise_for_status()
            payload = response.json()
            errors = payload.get("errors") or []
            if errors:
                print(f"[WARN] TVG GraphQL errors: {errors}", file=sys.stderr)
            return payload.get("data") or {}, errors
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return {}, errors


def _post_time_et(post_time):
    """Convert TVG's UTC post timestamp to the canonical '12:20 PM ET' form."""
    try:
        moment = datetime.fromisoformat(str(post_time).replace("Z", "+00:00"))
    except ValueError:
        return ""
    local = moment.astimezone(ZoneInfo("America/New_York"))
    hour = local.hour % 12 or 12
    return f"{hour}:{local.minute:02d} {'AM' if local.hour < 12 else 'PM'} ET"


def _morning_line(odds):
    """Render TVG's {numerator, denominator} as a strict 'num/den' fraction.

    A null denominator means integer odds (TVG sends 20/1 as {20, null}), and
    downstream fractional parsing requires an explicit denominator.
    """
    if not odds:
        return ""
    numerator, denominator = odds.get("numerator"), odds.get("denominator")
    if not numerator:
        return ""
    return f"{numerator}/{denominator or 1}"


def _et_day(post_time, date_str):
    """The Eastern post day a timestamp lands on, or '' when unparseable."""
    try:
        moment = datetime.fromisoformat(str(post_time).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return moment.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def _map_race(race, date_str, diagnostics):
    code = (race.get("trackCode") or "").strip().upper()
    code = TRACK_ALIASES.get(code, code)
    if code not in ALL_TRACKS and code not in EXTRA_US_CODES:
        diagnostics["skipped_unknown_tracks"].append(code or "?")
        return None
    if (race.get("raceDate") or "").strip() != date_str:
        diagnostics["skipped_dates"].append(f"{code}:{race.get('raceDate')}")
        return None
    status = ((race.get("status") or {}).get("name") or "").strip().lower()
    if status in SKIP_STATUSES:
        diagnostics["skipped_statuses"].append(f"{code}:{race.get('number')}:{status}")
        return None
    breed = ((race.get("type") or {}).get("name") or "").strip()
    if breed not in ("Thoroughbred", "Harness", "Quarter Horse"):
        # Without an explicit breed the row cannot be labelled honestly.
        diagnostics["skipped_types"].append(f"{code}:{race.get('number')}")
        return None
    try:
        race_number = int(race.get("number"))
    except (TypeError, ValueError):
        race_number = 0
    if race_number < 1:
        diagnostics["skipped_incomplete_races"].append(f"{code}:?")
        return None
    runners = []
    seen_numbers = set()
    for interest in race.get("bettingInterests") or []:
        number = str(interest.get("biNumber") or "").strip()
        morning_line = _morning_line(interest.get("morningLineOdds"))
        for runner in interest.get("runners") or []:
            if runner.get("scratched"):
                continue
            horse = clean(runner.get("horseName") or "")
            if not horse or not re.fullmatch(r"\d+[A-Z]?", number):
                continue
            if number in seen_numbers:
                continue
            seen_numbers.add(number)
            jockey = clean(runner.get("jockey") or "")
            runners.append({"horse": horse, "number": number, "draw": "",
                            "jockey": jockey, "driver": jockey if breed == "Harness" else "",
                            "trainer": clean(runner.get("trainer") or ""),
                            "ml_odds": morning_line,
                            "weight": str(runner["weight"]) if runner.get("weight") else ""})
    if not runners or len(seen_numbers) != len(runners):
        diagnostics["skipped_incomplete_races"].append(f"{code}:{race_number}")
        return None
    published = race.get("numRunners")
    try:
        if published and len(runners) < int(published):
            diagnostics["incomplete_races"].append(f"{code}:{race_number}")
    except (TypeError, ValueError):
        pass
    post_time = race.get("postTime") or ""
    if _et_day(post_time, date_str) not in ("", date_str):
        # A post timestamp on another Eastern day belongs to another card.
        diagnostics["skipped_incomplete_races"].append(f"{code}:{race_number}")
        return None
    purse = race.get("purse")
    try:
        purse_text = str(int(purse)) if purse else ""
    except (TypeError, ValueError):
        purse_text = str(purse)
    return {
        "date": date_str, "track": code,
        "course": ALL_TRACKS.get(code, {}).get("name") or (race.get("trackName") or code),
        "race_number": race_number, "race": f"Race {race_number}",
        "race_name": f"Race {race_number}",
        "race_time": _post_time_et(post_time),
        "distance": race.get("distance") or "", "surface": ((race.get("surface") or {}).get("name") or ""),
        "race_class": ((race.get("raceClass") or {}).get("name") or ""),
        "type": breed, "purse": purse_text,
        "source": "TVG-entries", "source_url": GQL_URL,
        "source_race_id": str(race.get("tvgRaceId") or ""),
        "runners": runners,
    }


def fetch_tvg_entries(date_str):
    """Return (report, races) for one date; races follow the merge contract."""
    date_str = datetime.strptime(date_str, "%Y-%m-%d").date().isoformat()
    report = {"source": "TVG-entries", "url": GQL_URL, "status": "collection_error"}
    if not tvg_entries_allowed():
        return {"source": "TVG-entries", "url": GQL_URL, "status": "permission_not_configured"}, []

    diagnostics = {"skipped_unknown_tracks": [], "skipped_dates": [], "skipped_statuses": [],
                   "skipped_types": [], "skipped_incomplete_races": [], "incomplete_races": []}
    try:
        data, errors = _gql(QUERY_RACE_DAY, {"profile": WAGER_PROFILE})
    except requests.RequestException as exc:
        report["error"] = str(exc)
        report["error_kind"] = error_kind(str(exc))
        return report, []
    if errors:
        report["graphql_errors"] = errors
        if not (data.get("races") or []):
            return report, []

    mapped, seen = [], set()
    for race in data.get("races") or []:
        entry = _map_race(race, date_str, diagnostics)
        if entry is None:
            continue
        key = (entry["track"], entry["race_number"])
        if key in seen:
            continue
        seen.add(key)
        mapped.append(entry)
    mapped.sort(key=lambda entry: (entry["track"], entry["race_number"]))

    report.update({
        "race_count": len(mapped),
        "tracks": {code: sum(1 for r in mapped if r["track"] == code)
                   for code in sorted({r["track"] for r in mapped})},
        "skipped_unknown_tracks": sorted(set(diagnostics["skipped_unknown_tracks"])),
        "skipped_statuses": diagnostics["skipped_statuses"],
        "skipped_types": diagnostics["skipped_types"],
        "skipped_dates": diagnostics["skipped_dates"],
        "incomplete_races": diagnostics["incomplete_races"],
        "skipped_incomplete_races": diagnostics["skipped_incomplete_races"],
    })
    if mapped:
        report["status"] = "ok"
    elif diagnostics["skipped_dates"] and not any(
            k in ("skipped_statuses", "skipped_types", "skipped_incomplete_races")
            for k in diagnostics if diagnostics[k]):
        # Entries exist but belong to another race day: TVG publishes today only.
        report["status"] = "not_listed"
        report["error"] = "TVG returned entries for another race day (current day only)"
    else:
        report["error"] = "No verified US runner-bearing cards in the TVG response"
    return report, mapped


def main():
    parser = argparse.ArgumentParser(description="Fetch dated US entries from TVG's GraphQL API")
    parser.add_argument("--date", help="Date YYYY-MM-DD (defaults to today, Eastern)")
    args = parser.parse_args()
    date_str = args.date or datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    report, races = fetch_tvg_entries(date_str)
    print(json.dumps(report, indent=2))
    if races:
        sample = races[0]
        print(f"\nSample: {sample['track']} {sample['race']} {sample['race_time']} "
              f"{sample['distance']} {sample['surface']} [{sample['type']}]")
        for runner in sample["runners"][:5]:
            print(f"  #{runner['number']} {runner['horse']} - {runner['jockey']} "
                  f"({runner['ml_odds'] or 'no ML'})")
    return 0 if report["status"] in ("ok", "not_listed") else 1


if __name__ == "__main__":
    sys.exit(main())
