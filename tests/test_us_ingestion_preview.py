"""Regression tests for the optional next-day US racecard fetch."""
import json
import sys
from pathlib import Path
import subprocess
import textwrap
import os
import shutil

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import fetch_us_all_sources as sources

DAY = '2026-12-24'
WORKFLOW = Path(__file__).resolve().parents[1] / '.github/workflows/us_ingestion_guardrails.yml'


def _working_bash():
    """Find a bash that preserves '$name' expansions.

    The WindowsApps WSL stub silently empties '$name' references in its -c
    argument, so probe each candidate before trusting it.
    """
    candidates = [shutil.which('bash')]
    for program_files in (os.environ.get('PROGRAMFILES'), os.environ.get('PROGRAMFILES(X86)')):
        if program_files:
            candidates.append(str(Path(program_files) / 'Git' / 'bin' / 'bash.exe'))
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        probe = subprocess.run([candidate, '-c', 'v=5; [ "$v" = 5 ] && echo ok'],
                               text=True, capture_output=True)
        if probe.returncode == 0 and probe.stdout.strip() == 'ok':
            return candidate
    return None


@pytest.mark.parametrize('pipeline_code,stderr,errors,fallback,expected,status', [
    (0, '', [], False, 2, 'no_fresh_cards'),
    (1, '', [], False, 1, 'collection_failed'),
    (1, '', [{'status': 'collection_error', 'track_code': 'GP',
          'pages_tried': [{'error_kind': 'blocked'}]}], False, 4, 'provider_unavailable'),
    (0, '', [{'status': 'collection_error', 'track_code': 'GP',
          'pages_tried': [{'error_kind': 'dns'}]}], True, 4, 'provider_unavailable'),
    (124, '', [{'status': 'collection_error', 'track_code': 'GP',
            'pages_tried': [{'error_kind': 'dns'}]}], False, 1, 'collection_failed'),
    (0, '', [{'status': 'collection_error', 'error': 'unexpected exception'}], False, 1, 'collection_failed'),
    (1, 'Traceback: child failed', [{'status': 'collection_error', 'track_code': 'GP',
                                    'pages_tried': [{'error_kind': 'dns'}]}], False, 1, 'collection_failed'),
])
def test_completed_collection_distinguishes_unavailable_from_crash(
    tmp_path, monkeypatch, pipeline_code, stderr, errors, fallback, expected, status,
):
    monkeypatch.delenv('US_TURF_ARCHIVE_ALLOWED', raising=False)
    monkeypatch.setattr(sources, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['collector', '--date', DAY, '--force'])
    monkeypatch.setattr(sources, '_run_t1_pipeline', lambda *args: {'returncode': pipeline_code, 'stderr_tail': stderr})
    monkeypatch.setattr(sources, '_run_nyra', lambda *args: {'returncode': 0})
    async def probe(*args):
        return [], []
    monkeypatch.setattr(sources, '_pull_track_group_parallel', probe)
    monkeypatch.setattr(sources, '_collect_existing_t1', lambda day: (errors, []))
    monkeypatch.setattr(sources, '_collect_t1_canonical_runner_races', lambda day: [])
    monkeypatch.setattr(sources, '_ingest_nyra', lambda day: [])
    cards = tmp_path / f'us_racecards_{DAY}.json'
    if fallback:
        cards.write_text(json.dumps({'date': DAY, 'racecards': [{'runners': [{'horse': 'old'}]}]}))
    with pytest.raises(SystemExit) as exc:
        sources.main()
    assert exc.value.code == expected
    report = json.loads((tmp_path / f'us_source_report_{DAY}.json').read_text())
    assert report['collection_status'] == status
    assert report['attempted_source_counts']['total_races'] == 0
    assert report['collection_errors'] == errors
    assert report['fallback_used'] is fallback
    card = json.loads(cards.read_text())
    assert bool(card['racecards']) is fallback
    assert bool(card.get('fallback_used')) is fallback


def test_today_predictions_precede_preview_and_publication_is_gated():
    workflow = WORKFLOW.read_text(encoding='utf-8')
    names = ['Build US all-sources racecards — today', 'Validate US ingestion guardrails',
             'Audit US odds coverage', 'Generate US predictions — today',
             'Build US all-sources racecards — tomorrow', "Validate tomorrow's US ingestion",
             'Generate US predictions — tomorrow', 'Commit US ingestion reports + predictions']
    positions = [workflow.index('      - name: ' + name + '\n') for name in names]
    assert positions == sorted(positions)
    publication = workflow[positions[-1]:]
    condition = next(line for line in publication.splitlines() if line.strip().startswith('if:'))
    assert '!cancelled()' in condition
    assert "github.event_name != 'pull_request'" in condition
    for step in ('today', 'today_validation', 'today_audit', 'today_predictions'):
        assert f"steps.{step}.outcome == 'success'" in condition
    assert 'steps.tomorrow_predictions.outcome' in publication
    assert 'steps.tomorrow.' not in condition


@pytest.mark.parametrize('status', [0, 1, 2, 4, 124])
def test_actual_tomorrow_shell_step(tmp_path, status):
    bash = _working_bash()
    if not bash:
        pytest.skip('Actions shell test requires a Bash that preserves $name expansions')
    workflow = WORKFLOW.read_text(encoding='utf-8')
    step = workflow.split('      - name: Build US all-sources racecards — tomorrow\n', 1)[1].split('      - name:', 1)[0]
    script = textwrap.dedent(step.split('        run: |\n', 1)[1])
    script = script.replace('${{ steps.dates.outputs.tomorrow }}', DAY)
    result = subprocess.run([bash, '-e', '-c', f'python() {{ return {status}; }}\n' + script],
                            cwd=tmp_path, env=dict(os.environ, GITHUB_OUTPUT='outputs.txt'),
                            text=True, capture_output=True)
    assert result.returncode == (0 if status in (0, 2, 4) else status)
    output = tmp_path / 'outputs.txt'
    if status in (0, 2, 4):
        assert output.read_text().strip() == f'available={"true" if status == 0 else "false"}'
        assert ('coverage is unknown' in result.stdout) == (status == 4)
    else:
        assert not output.exists()
