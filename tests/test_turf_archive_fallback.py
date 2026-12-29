"""Offline fallback tests. No real provider data is checked into this repository."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import fetch_us_all_sources as collector
import validate_us_ingestion as validator
from us_track_turf_archive import _parse_card

DAY = '2026-12-23'


def block(number, distance='6 1/2f', status='', runners=None):
    if runners is None:
        runners = '''<tr><td class="col-pgm"><span class="sc">1A</span></td>
        <th><div class="h-name">Synthetic Horse</div><div class="h-kit">122 lb</div></th>
        <td><div class="jt-j"><span class="p-full">Test Rider</span></div></td>
        <td class="col-ml">5/2</td></tr>'''
    return f'''<details class="rc-acc"><summary>
    <span class="rc-num">R{number}</span><span class="rc-time">5:55p</span>
    <span class="rc-pill">{status}</span><span class="rc-desc">{distance}
    <abbr class="sf" title="Synthetic">S</abbr></span></summary>
    <template><div class="rc-meta-bar">Allowance · 3yo+</div>
    <table class="entries"><tbody>{runners}</tbody></table></template></details>'''


def card(code, *races):
    return f'<section class="trk-card"><span class="trk-title">Test track ({code}) <span class="trk-code">({code})</span></span>{"".join(races)}</section>'


def page(*cards):
    return '<main><header class="page-head"><div class="res-date">Wednesday, December 23, 2026</div></header>' + ''.join(cards) + '</main>'


def test_turfway_is_recognized_and_yard_only_breed_is_not_invented():
    diag = {}
    html = page(card('TP', block(1), block(2, status='Off')),
                card('TUP', block(1, '350y'), block(3, '5f')),
                card('WO', block(1)))
    output = _parse_card(html, DAY, 'https://example.invalid', diag)
    assert [(r['track'], r['race_number'], r['type']) for r in output] == [
        ('TP', 1, 'Thoroughbred'), ('TUP', 3, 'Thoroughbred')]
    assert output[0]['distance'] == '6.5f'
    assert output[0]['runners'][0]['weight'] == '122'
    assert output[0]['runners'][0]['ml_odds'] == '5/2'
    assert diag['skipped_unclassified_distance'] == ['TUP:1']
    assert diag['skipped_status'] == ['TP:2']
    assert diag['skipped_unknown_tracks'] == ['WO']
    assert not _parse_card(html, '2026-12-24', 'https://example.invalid')


@pytest.mark.parametrize('permission', [None, 'false', 'true'])
def test_fallback_only_with_permission_and_no_duplicate_track(tmp_path, monkeypatch, permission):
    if permission is None:
        monkeypatch.delenv('US_TURF_ARCHIVE_ALLOWED', raising=False)
    else:
        monkeypatch.setenv('US_TURF_ARCHIVE_ALLOWED', permission)
    monkeypatch.setattr(collector, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['collector', '--date', DAY, '--force'])
    monkeypatch.setattr(collector, '_run_t1_pipeline', lambda *a: {'returncode': 0})
    monkeypatch.setattr(collector, '_run_nyra', lambda *a: {'returncode': 0})
    primary = {'track': 'GP', 'type': 'Thoroughbred', 'date': DAY, 'runners': [{'horse': 'primary'}]}
    errors = [{'track_code': 'TP', 'group': 'T1-TB', 'status': 'collection_error', 'pages_tried': [{'error_kind': 'dns'}]}]
    monkeypatch.setattr(collector, '_collect_existing_t1', lambda day: (errors, [primary]))
    monkeypatch.setattr(collector, '_collect_t1_canonical_runner_races', lambda day: [])
    monkeypatch.setattr(collector, '_ingest_nyra', lambda day: [])
    async def group(*a): return [], []
    monkeypatch.setattr(collector, '_pull_track_group_parallel', group)
    calls = []
    def fetch(day):
        calls.append(day)
        return {'status': 'ok'}, [
            {**primary, 'runners': [{'horse': 'duplicate'}]},
            {**primary, 'track': 'TP', 'runners': [{'horse': 'new'}]},
            {**primary, 'track': 'PRX', 'date': '2026-12-22'},
        ]
    monkeypatch.setattr(collector, 'fetch_turf_archive', fetch)
    collector.main()
    result = json.loads((tmp_path / f'us_racecards_{DAY}.json').read_text())
    report = json.loads((tmp_path / f'us_source_report_{DAY}.json').read_text())
    assert calls == ([DAY] if permission == 'true' else [])
    assert result['racecards'][0] == primary
    assert [r['track'] for r in result['racecards']] == (['GP', 'TP'] if calls else ['GP'])
    assert report['source_counts']['total_races'] == len(result['racecards'])
    assert report['turf_archive']['status'] == ('ok' if calls else 'permission_not_configured')


def test_large_harness_card_cannot_mask_total_thoroughbred_outage():
    report = {'groups': {'T1': [{'group': 'T1-TB', 'track_code': 'TP', 'status': 'collection_error'}]}}
    card_data = {'racecards': [{'type': 'Harness', 'runners': [{'horse': 'Pacer'}]} for _ in range(50)]}
    check, = validator._thoroughbred_source_checks(report, card_data)
    assert not check['ok']
    assert check['name'] in validator.INCOMPLETE_CARD_CHECKS
    card_data['racecards'].append({'type': 'Thoroughbred', 'runners': [{'horse': 'Runner'}]})
    assert validator._thoroughbred_source_checks(report, card_data)[0]['ok']
