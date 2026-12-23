"""Collect dated Thoroughbred entries when the primary US sources are unavailable."""
from datetime import datetime
import re

from bs4 import BeautifulSoup
from bs4.element import Comment
import requests

from us_track_collector import contains_date, error_kind
from us_track_sources import ALL_TRACKS


US_CODES = {
    cfg["equibase"]: code for code, cfg in ALL_TRACKS.items() if cfg.get("equibase")
}
# Dated card codes verified on the provider's US entries pages. Unknown
# tracks are never inferred from similar names (Canada shares the feed).
US_CODES.update({code: code for code in ("AQU", "BEL", "MVR", "SAR", "TUP", "TP")})


def _text(node, selector):
    match = node.select_one(selector)
    if not match:
        return ""
    # Runner rows are stored inside HTML templates. Their text node type
    # varies across Beautiful Soup versions.
    return " ".join(
        part.strip() for part in match.find_all(string=True)
        if part.strip() and not isinstance(part, Comment)
    )


def _parse_card(html, date_str, url, diagnostics=None):
    diagnostics = {} if diagnostics is None else diagnostics
    diagnostics.update({"skipped_unknown_tracks": [], "skipped_unclassified_distance": [],
                        "skipped_incomplete_races": [], "skipped_status": []})
    soup = BeautifulSoup(html, "html.parser")
    if not contains_date(_text(soup, "main .page-head .res-date"), date_str):
        return []

    races = {}
    for card in soup.select("main section.trk-card"):
        provider_code = _text(card, ".trk-code").strip("()")
        track = US_CODES.get(provider_code)
        title = card.select_one(".trk-title")
        if not track or not title:
            diagnostics["skipped_unknown_tracks"].append(provider_code)
            continue
        course = ALL_TRACKS.get(track, {}).get("name") or title.get_text(" ", strip=True).removesuffix(
            f" ({provider_code})"
        )

        for block in card.select("details.rc-acc"):
            number = re.fullmatch(r"R([1-9]\d*)", _text(block, ".rc-num"))
            post = re.fullmatch(r"(\d{1,2}:\d{2})([ap])", _text(block, ".rc-time"))
            if not number or not post:
                diagnostics["skipped_incomplete_races"].append(f"{track}:{_text(block, '.rc-num')}")
                continue
            race_id = f"{track}:{number[1]}"
            status = _text(block, ".rc-pill").lower()
            if status in {"canceled", "cancelled", "off", "final", "result", "resulted", "abandoned"}:
                diagnostics["skipped_status"].append(race_id)
                continue
            description = block.select_one(".rc-desc")
            surface = description.select_one("abbr.sf") if description else None
            # The distance precedes the surface abbreviation in the race header.
            distance = next(description.stripped_strings, "") if surface else ""
            mile_yards = re.fullmatch(r"(\d+)m (\d+)\s*y", distance)
            if mile_yards:
                distance = f"{8 * int(mile_yards[1])}f {mile_yards[2]}y"
            elif not re.fullmatch(r"\d+(?: \d+/\d+)?[mf]", distance):
                # Standalone yard distances can be Quarter Horse or mixed-breed.
                # This source has no explicit breed field, so do not mislabel them.
                diagnostics["skipped_unclassified_distance"].append(race_id)
                continue
            if re.fullmatch(r"\d+ \d+/\d+f", distance):
                whole, fraction = distance[:-1].split()
                numerator, denominator = map(int, fraction.split("/"))
                if denominator == 0:
                    continue
                distance = f"{int(whole) + numerator / denominator:g}f"

            # The public page embeds race tables in inert HTML templates.
            # Expose them to CSS selectors, including versions that skip templates.
            for template in block.find_all("template"):
                template.unwrap()
            runners = []
            for row in block.select("table.entries tbody tr:not(.scr)"):
                horse = _text(row, ".h-name")
                program = _text(row, ".col-pgm .sc")
                if not horse or not re.fullmatch(r"\d+[A-Z]?", program):
                    continue
                odds = _text(row, ".col-ml")
                weight = re.search(r"(?<!\d)(\d{2,3})\s*lb\b", _text(row, ".h-kit"), re.I)
                runners.append({
                    "horse": horse,
                    "number": program,
                    "jockey": _text(row, ".jt-j .p-full"),
                    "trainer": _text(row, ".jt-t .p-full"),
                    "ml_odds": odds if re.fullmatch(r"[1-9]\d*/[1-9]\d*", odds) else "",
                    "weight": weight[1] if weight else "",
                })
            if not runners or len({r["number"] for r in runners}) != len(runners):
                diagnostics["skipped_incomplete_races"].append(race_id)
                continue
            race_number = int(number[1])
            race_name = f"Race {race_number}"
            races[track, race_number] = {
                "date": date_str, "track": track, "course": course,
                "race_number": race_number, "race": race_name, "race_name": race_name,
                "race_time": f"{post[1]} {post[2].upper()}M ET",
                "distance": distance, "surface": surface.get("title", ""),
                "race_class": _text(block, ".rc-meta-bar").split(" · ", 1)[0],
                "type": "Thoroughbred", "source": "TurfArchive-entries",
                "source_url": url, "runners": runners,
            }
    return list(races.values())


def fetch_turf_archive(date_str):
    date_str = datetime.strptime(date_str, "%Y-%m-%d").date().isoformat()
    url = f"https://turfarchive.com/entries/{date_str}/"
    report = {"source": "TurfArchive-entries", "url": url, "status": "collection_error"}
    try:
        response = requests.get(url, timeout=(8, 15))
        report["status_code"] = response.status_code
        response.raise_for_status()
    except requests.RequestException as exc:
        report["error"] = str(exc)
        report["error_kind"] = error_kind(str(exc), report.get("status_code"))
        return report, []

    races = _parse_card(response.content, date_str, url, report)
    report["race_count"] = len(races)
    if races:
        report["status"] = "ok"
    else:
        report["error"] = "No verified US runner-bearing cards on the dated entries page"
    return report, races
