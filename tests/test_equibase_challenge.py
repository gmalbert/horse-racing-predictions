"""Offline tests for the Equibase challenge handshake and proxy-aware launch.

The Imperva interstitial resolves per browser session; these fixtures replay the
three observed states (pending interstitial, pinned rejection, real card) without
a network or a browser.
"""
import asyncio
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import us_track_collector as collector
from us_track_collector import _equibase_challenge, fetch_page

DAY = '2026-12-23'
EQUIBASE_URL = 'https://www.equibase.com/static/entry/GP122326USA-EQB.html'

PARDON_HTML = ('<html><head><title>Pardon Our Interruption</title></head><body>'
               '<h1>Pardon Our Interruption</h1><div>Please stand by</div>'
               '<p>reese84 challenge</p></body></html>')
STANDBY_HTML = ('<html><body><div style="display:none">Please stand by</div>'
                '<div>Verifying you are human</div><p>Incapsula resource</p></body></html>')
REJECTED_HTML = ('<html><body><h1>Request unsuccessful</h1>'
                 '<p>Incapsula incident ID: 1234-5678</p></body></html>')
CARD_HTML = ('<html><body><h1>Gulfstream Park</h1><h2>Wednesday, December 23, 2026</h2>'
             '<div class="entryRace"><h4>Race 1</h4><table><thead><tr>'
             '<th>P#</th><th>Horse</th><th>Jockey</th></tr></thead><tbody>'
             '<tr><td>1</td><td>Runner One</td><td>Rider A</td></tr>'
             '</tbody></table></div></body></html>')


class FakeResponse:
    def __init__(self, status=200):
        self.status = status


class FakePage:
    """Replays a fixed sequence of page contents; the last content persists."""

    def __init__(self, contents):
        self.contents = list(contents)
        self.url = ''
        self.closed = False
        self.waits = []

    async def goto(self, url, **kwargs):
        self.url = url
        return FakeResponse()

    async def content(self):
        return self.contents.pop(0) if len(self.contents) > 1 else self.contents[0]

    async def wait_for_timeout(self, ms):
        self.waits.append(ms)

    async def close(self):
        self.closed = True


class FakeContext:
    def __init__(self, pages=()):
        self.pages = list(pages)
        self.closed = False

    async def new_page(self):
        return self.pages.pop(0) if self.pages else FakePage([CARD_HTML])

    async def close(self):
        self.closed = True


def run(monkeypatch, url, http, page=None, new_context=None, contexts=None):
    monkeypatch.setenv('US_EQUIBASE_ALLOWED', 'true')
    collector.reset_blocked_hosts()
    monkeypatch.setattr(collector, '_http_get', lambda target: (200, target, http))
    context = FakeContext([page] if page is not None else [])
    return asyncio.run(fetch_page(context, url, new_context=new_context)), context


def test_challenge_classification():
    assert _equibase_challenge(PARDON_HTML) == "pending"
    assert _equibase_challenge(STANDBY_HTML) == "pending"
    assert _equibase_challenge(REJECTED_HTML) == "rejected"
    assert _equibase_challenge(CARD_HTML) is None


def test_equibase_gate_still_short_circuits(monkeypatch):
    monkeypatch.delenv('US_EQUIBASE_ALLOWED', raising=False)
    collector.reset_blocked_hosts()
    result = asyncio.run(fetch_page(FakeContext(), EQUIBASE_URL))
    assert result['error_kind'] == 'permission_not_configured'
    monkeypatch.setenv('US_EQUIBASE_ALLOWED', 'true')
    collector._BLOCKED_HOSTS.add('www.equibase.com')
    result = asyncio.run(fetch_page(FakeContext(), EQUIBASE_URL))
    assert result['error_kind'] == 'blocked'
    assert [a['transport'] for a in result['attempts']] == ['circuit-breaker']


def test_http_interstitial_defers_to_browser_session(monkeypatch):
    (result, _), = [run(monkeypatch, EQUIBASE_URL, PARDON_HTML, page=FakePage([CARD_HTML]))]
    assert result['error_kind'] is None
    assert 'Gulfstream Park' in result['text']
    assert [a['transport'] for a in result['attempts']] == ['http', 'browser']
    assert result['attempts'][0]['challenge_state'] == 'pending'
    assert collector._BLOCKED_HOSTS == set()


def test_pending_session_resolves_without_a_new_context(monkeypatch):
    page = FakePage([STANDBY_HTML, STANDBY_HTML, CARD_HTML])
    (result, _), = [run(monkeypatch, EQUIBASE_URL, STANDBY_HTML, page=page)]
    assert result['error_kind'] is None
    assert 'Gulfstream Park' in result['text']
    # The first 800 ms settle is fetch_page's; the rest are challenge polls.
    assert page.waits == [800, 2500, 2500]
    challenges = [a for a in result['attempts'] if a['transport'] == 'equibase-challenge']
    assert challenges[0]['resolved'] is True


def test_pinned_session_retries_with_fresh_context(monkeypatch):
    extra = FakePage([CARD_HTML])
    extras = []

    async def new_context():
        context = FakeContext([extra])
        extras.append(context)
        return context

    page = FakePage([STANDBY_HTML, REJECTED_HTML])
    (result, _), = [run(monkeypatch, EQUIBASE_URL, PARDON_HTML, page=page, new_context=new_context)]
    assert result['error_kind'] is None
    assert 'Gulfstream Park' in result['text']
    assert len(extras) == 1 and extras[0].closed
    challenges = [a for a in result['attempts'] if a['transport'] == 'equibase-challenge']
    assert [a['state'] for a in challenges] == ['rejected', None]
    assert [a['resolved'] for a in challenges] == [False, True]


def test_exhausted_sessions_confirm_block_and_open_circuit(monkeypatch):
    extras = []

    async def new_context():
        context = FakeContext([FakePage([REJECTED_HTML])])
        extras.append(context)
        return context

    (result, _), = [run(monkeypatch, EQUIBASE_URL, REJECTED_HTML,
                        page=FakePage([REJECTED_HTML]), new_context=new_context)]
    assert result['error_kind'] == 'blocked'
    assert 'www.equibase.com' in collector._BLOCKED_HOSTS
    challenges = [a for a in result['attempts'] if a['transport'] == 'equibase-challenge']
    assert [a['session'] for a in challenges] == [1, 2, 3]
    assert all(a['error_kind'] == 'challenge' for a in challenges)
    assert len(extras) == collector.EQUIBASE_CHALLENGE_RETRIES
    assert all(context.closed for context in extras)


def test_non_equibase_block_still_opens_circuit(monkeypatch):
    url = 'https://m.ustrotting.com/entriesandresults/tracklist.cfm?track_code=Nfld'
    (result, _), = [run(monkeypatch, url, '<html><body>Access Denied</body></html>')]
    assert result['error_kind'] == 'blocked'
    assert 'm.ustrotting.com' in collector._BLOCKED_HOSTS


def _capture_launch(monkeypatch, proxy_env):
    captured = {}

    class FakeBrowser:
        async def new_context(self, user_agent=None):
            return FakeContext()

        async def close(self):
            pass

    class FakePlaywright:
        chromium = type('Chromium', (), {
            'launch': staticmethod(lambda **kwargs: _coro(captured, kwargs))})()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    async def _coro(store, kwargs):
        store.update(kwargs)
        return FakeBrowser()

    if proxy_env is None:
        monkeypatch.delenv('RACING_POST_PROXY_URL', raising=False)
    else:
        monkeypatch.setenv('RACING_POST_PROXY_URL', proxy_env)
    monkeypatch.setattr('playwright.async_api.async_playwright', lambda: FakePlaywright())
    monkeypatch.setattr(collector, '_http_get', lambda url: (404, url, ''))
    tracks = {'GP': {'name': 'Gulfstream Park', 'url': 'https://www.gulfstreampark.com/', 'equibase': 'GP'}}
    asyncio.run(collector.pull_tracks(tracks, DAY))
    return captured


def test_browser_launches_through_configured_proxy(monkeypatch):
    captured = _capture_launch(monkeypatch, 'http://127.0.0.1:18881')
    assert captured['proxy'] == {'server': 'http://127.0.0.1:18881', 'bypass': '<-loopback>'}
    assert '--disable-http2' in captured['args']
    assert '--disable-quic' in captured['args']


def test_browser_launches_directly_when_no_proxy_configured(monkeypatch):
    captured = _capture_launch(monkeypatch, None)
    assert 'proxy' not in captured
    assert captured['args'] == ['--disable-http2']
