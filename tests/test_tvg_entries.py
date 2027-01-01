"""Offline tests for the TVG entries adapter and its merge integration.

No real provider data is checked into this repository.
"""
import asyncio
import json
from pathlib import Path
import sys

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import fetch_us_all_sources as collector
import validate_us_ingestion as validator
from us_track_tvg import _map_race, _morning_line, _post_time_et, fetch_tvg_entries

DAY = '2026-12-23'


def race(**overrides):
    base = {
        "tvgRaceId": 1, "number": "3", "raceDate": DAY, "trackCode": "GP",
        "trackName": "Gulfstream Park", "postTime": "2026-12-23T17:20:00Z",
        "distance": "8.5f", "purse": 27000.0, "numRunners": "2",
        "status": {"name": "Open"}, "type": {"name": "Thoroughbred"},
        "surface": {"name": "Dirt"}, "raceClass": {"name": "Maiden Special Weight"},
        "bettingInterests": [
            {"biNumber": 1, "morningLineOdds": {"numerator": 20, "denominator": None},
             "runners": [{"horseName": "Runner One", "jockey": "Rider A", "trainer": "Trainer A",
                          "weight": 122, "scratched": False}]},
            {"biNumber": 2, "morningLineOdds": {"numerator": 9, "denominator": 2},
             "runners": [{"horseName": "Scratched Two", "jockey": "Rider B", "trainer": "Trainer B",
                          "weight": 120, "scratched": True}]},
        ],
    }
    base.update(overrides)
    return base


def diagnostics():
    return {"skipped_unknown_tracks": [], "skipped_dates": [], "skipped_statuses": [],
            "skipped_types": [], "skipped_incomplete_races": [], "incomplete_races": []}


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_race_mapping_renders_fractions_and_filters_scratches():
    diag = diagnostics()
    entry = _map_race(race(), DAY, diag)
    assert entry["track"] == "GP" and entry["course"] == "Gulfstream Park"
    assert entry["race_number"] == 3
    assert entry["race_time"] == "12:20 PM ET"
    assert entry["type"] == "Thoroughbred" and entry["purse"] == "27000"
    assert entry["race_class"] == "Maiden Special Weight"
    assert [(r["number"], r["horse"], r["ml_odds"]) for r in entry["runners"]] == [
        ("1", "Runner One", "20/1")]
    # The published field size exceeds the surviving runners: kept, but flagged.
    assert diag["incomplete_races"] == ["GP:3"]


def test_morning_line_renders_integer_odds_with_explicit_denominator():
    assert _morning_line({"numerator": 20, "denominator": None}) == "20/1"
    assert _morning_line({"numerator": 9, "denominator": 2}) == "9/2"
    assert _morning_line({"numerator": None, "denominator": None}) == ""
    assert _morning_line(None) == ""


def test_post_time_converts_utc_to_eastern_clock():
    assert _post_time_et("2026-12-23T17:20:00Z") == "12:20 PM ET"   # EST
    assert _post_time_et("2026-07-01T22:05:00Z") == "6:05 PM ET"    # EDT
    assert _post_time_et("2026-01-01T04:59:00Z") == "11:59 PM ET"
    assert _post_time_et("") == ""


def test_special_cards_statuses_breeds_and_dates_are_filtered():
    diag = diagnostics()
    assert _map_race(race(trackCode="GT3", trackName="Tropical Turf Pick 3"), DAY, diag) is None
    assert diag["skipped_unknown_tracks"] == ["GT3"]
    assert _map_race(race(status={"name": "Race Off"}), DAY, diag) is None
    assert diag["skipped_statuses"] == ["GP:3:race off"]
    assert _map_race(race(type={"name": None}), DAY, diag) is None
    assert diag["skipped_types"] == ["GP:3"]
    assert _map_race(race(raceDate="2026-12-24"), DAY, diag) is None
    assert diag["skipped_dates"] == ["GP:2026-12-24"]


def test_northfield_aliases_to_registry_code_and_harness_driver_is_set():
    diag = diagnostics()
    harness = _map_race(race(trackCode="NFL", trackName="Northfield Park",
                             type={"name": "Harness"}, distance="1m"), DAY, diag)
    assert harness["track"] == "NTH" and harness["course"] == "Northfield Park"
    assert harness["runners"][0]["driver"] == "Rider A"
    assert harness["runners"][0]["jockey"] == "Rider A"


def test_unregistered_nyra_track_keeps_provider_course_name():
    entry = _map_race(race(trackCode="BEL", trackName="Belmont"), DAY, diagnostics())
    assert entry["track"] == "BEL" and entry["course"] == "Belmont"


def test_fetch_gates_on_permission_and_maps_response(monkeypatch):
    monkeypatch.delenv("US_TVG_ENTRIES_ALLOWED", raising=False)
    report, races = fetch_tvg_entries(DAY)
    assert report["status"] == "permission_not_configured" and races == []

    monkeypatch.setenv("US_TVG_ENTRIES_ALLOWED", "true")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["query"])
        return FakeResponse({"data": {"races": [
            race(), race(trackCode="GT3"), race(status={"name": "Race Off"})]}})

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("us_track_tvg.time.sleep", lambda seconds: None)
    report, races = fetch_tvg_entries(DAY)
    assert len(calls) == 1 and "races(profile" in calls[0]
    assert report["status"] == "ok" and report["race_count"] == 1
    assert report["tracks"] == {"GP": 1}
    assert report["skipped_unknown_tracks"] == ["GT3"]
    assert report["skipped_statuses"] == ["GP:3:race off"]
    assert races[0]["track"] == "GP" and races[0]["source"] == "TVG-entries"


def test_other_day_response_is_not_listed(monkeypatch):
    monkeypatch.setenv("US_TVG_ENTRIES_ALLOWED", "true")

    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse({"data": {"races": [
            race(raceDate="2026-12-24"), race(trackCode="GT3", raceDate="2026-12-24")]}})

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("us_track_tvg.time.sleep", lambda seconds: None)
    report, races = fetch_tvg_entries(DAY)
    assert report["status"] == "not_listed" and races == []


def test_transport_failure_reports_error_kind(monkeypatch):
    monkeypatch.setenv("US_TVG_ENTRIES_ALLOWED", "true")

    def boom(*args, **kwargs):
        raise requests.ConnectionError("name_not_resolved for api.tvg.com")

    monkeypatch.setattr("requests.post", boom)
    monkeypatch.setattr("us_track_tvg.time.sleep", lambda seconds: None)
    report, races = fetch_tvg_entries(DAY)
    assert report["status"] == "collection_error"
    assert report["error_kind"] == "dns" and races == []


@pytest.mark.parametrize('permission', [None, 'false', 'true'])
def test_tvg_fills_whole_missing_tracks_only(tmp_path, monkeypatch, permission):
    if permission is None:
        monkeypatch.delenv('US_TVG_ENTRIES_ALLOWED', raising=False)
    else:
        monkeypatch.setenv('US_TVG_ENTRIES_ALLOWED', permission)
    monkeypatch.setenv('US_TURF_ARCHIVE_ALLOWED', 'false')
    monkeypatch.setattr(collector, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['collector', '--date', DAY, '--force', '--no-playwright'])
    monkeypatch.setattr(collector, '_run_t1_pipeline', lambda *a: {'returncode': 0})
    monkeypatch.setattr(collector, '_run_nyra', lambda *a: {'returncode': 0})
    primary = {'track': 'GP', 'type': 'Thoroughbred', 'date': DAY, 'runners': [{'horse': 'primary'}]}
    monkeypatch.setattr(collector, '_collect_existing_t1', lambda day: ([], [primary]))
    monkeypatch.setattr(collector, '_collect_t1_canonical_runner_races', lambda day: [])
    monkeypatch.setattr(collector, '_ingest_nyra', lambda day: [])
    monkeypatch.setattr(collector, 'fetch_turf_archive', lambda day: ({'status': 'ok'}, []))
    calls = []

    def fetch(day):
        calls.append(day)
        return {'status': 'ok'}, [
            {'track': 'GP', 'type': 'Thoroughbred', 'date': DAY, 'runners': [{'horse': 'duplicate'}]},
            {'track': 'HOU', 'type': 'Thoroughbred', 'date': DAY, 'runners': [{'horse': 'new'}]},
            {'track': 'TAM', 'type': 'Thoroughbred', 'date': '2026-12-22', 'runners': [{'horse': 'stale'}]},
        ]

    monkeypatch.setattr(collector, 'fetch_tvg_entries', fetch)
    collector.main()
    result = json.loads((tmp_path / f'us_racecards_{DAY}.json').read_text())
    report = json.loads((tmp_path / f'us_source_report_{DAY}.json').read_text())
    assert calls == ([DAY] if permission == 'true' else [])
    assert [r['track'] for r in result['racecards']] == (['GP', 'HOU'] if calls else ['GP'])
    assert report['source_counts']['tvg_races'] == (1 if calls else 0)
    assert report['source_counts']['total_races'] == len(result['racecards'])
    assert report['tvg']['status'] == ('ok' if calls else 'permission_not_configured')
    if calls:
        assert report['tvg']['primary_tracks_retained'] == ['GP']


def test_ingest_nyra_backfills_breed_type(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, 'RAW_DIR', tmp_path)
    (tmp_path / f'nyra_entries_{DAY}.json').write_text(json.dumps(
        {'tracks': {'BEL': [{'race': 'Race 1', 'runners': [{'horse': 'A'}]}]}}))
    races = collector._ingest_nyra(DAY)
    assert races[0]['track'] == 'BEL' and races[0]['type'] == 'Thoroughbred'


def test_nyra_producer_labels_every_card_thoroughbred(monkeypatch):
    import fetch_nyra_entries as nyra

    async def fake_structured(url):
        return [{'race': 'Race 1', 'race_name': 'Race 1', 'runners': [{'horse': 'A'}]}]

    monkeypatch.setattr(nyra, '_fetch_entries_structured', fake_structured)
    races = nyra.get_nyra_entries('BEL', DAY)
    assert races[0]['track'] == 'BEL' and races[0]['type'] == 'Thoroughbred'


def test_typed_nyra_row_satisfies_thoroughbred_coverage():
    report = {'groups': {'T1': [{'group': 'T1-TB', 'track_code': 'TP', 'status': 'collection_error'}]}}
    payload = {'racecards': [{'type': 'Thoroughbred', 'runners': [{'horse': 'A'}]}]}
    check, = validator._thoroughbred_source_checks(report, payload)
    assert check['ok']
