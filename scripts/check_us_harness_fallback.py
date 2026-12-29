"""Verify an independent harness provider even when USTA works in CI."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

from us_track_collector import _drf_harness
from us_track_sources import ALL_TRACKS


def check_track(item, date_str):
    code, expected = item
    cfg = ALL_TRACKS[code]
    response = _drf_harness(cfg, code, date_str)
    races = response['races']
    actual = {r['race_number'] for r in races}
    required = expected
    return {'track': code, 'status': 'PASS' if response['status'] == 'ok' and required <= actual else 'FAIL',
            'expected_races': sorted(required), 'collected_races': sorted(actual),
            'runners': sum(len(r['runners']) for r in races), 'attempts': response['attempts']}


def expected_harness_races(raw, date):
    datetime.strptime(date, '%Y-%m-%d')
    cards = json.loads((raw / f'us_racecards_{date}.json').read_text(encoding='utf-8'))
    if cards.get('date') != date or cards.get('fallback_used'):
        raise SystemExit('Fallback verification requires fresh cards for the requested date')
    expected = {}
    for race in cards.get('racecards', []):
        if race.get('type') == 'Harness' and race.get('runners'):
            expected.setdefault(race['track'], set()).add(race['race_number'])
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', required=True)
    parser.add_argument('--alternate-date', help='Fresh card to check if the first date has no harness races')
    args = parser.parse_args()
    raw = Path('data/raw')
    date = args.date
    expected = expected_harness_races(raw, date)
    if not expected and args.alternate_date:
        date = args.alternate_date
        expected = expected_harness_races(raw, date)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tracks = list(pool.map(lambda item: check_track(item, date), expected.items()))
    report = {'date': date, 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'PASS' if tracks and all(t['status'] == 'PASS' for t in tracks) else 'FAIL', 'tracks': tracks}
    path = raw / f'us_harness_fallback_check_{date}.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for track in tracks:
        print(f"{track['track']}: independent provider {track['status']}, {len(track['collected_races'])} races, {track['runners']} runners")
    print(f"Independent fallback verification: {report['status']} ({len(tracks)} tracks); {path}")
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
