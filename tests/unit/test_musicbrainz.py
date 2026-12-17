"""Fake-session tests for the MusicBrainz enrichment adapter.

No live network is used.  A fake ``requests``-style session serves queued
responses/exceptions, a fake clock records request start times and sleep
durations, and a small logger stub captures warning logs.

Two layers are tested:

* adapter logic with the domain boundary stubbed (``choose_match`` /
  ``enrichment_from_match`` replaced via monkeypatch) -- query construction,
  which fields reach ``MatchQuery``, release-group fallback conditions, best
  effort RG failures, error handling and the shared rate limiter;
* end-to-end enrichment through the real pure domain policy (candidate
  scoring, deterministic release selection, alignment gating and RG genre
  fallback) driven only by fake HTTP responses.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from ytm_sync import __version__
from ytm_sync.adapters import musicbrainz as mb_mod
from ytm_sync.adapters.musicbrainz import (
    MUSICBRAINZ_BASE_URL,
    RELEASE_GROUP_TAG_LIMIT,
    MusicBrainzClient,
    MusicBrainzError,
    build_recording_query,
)
from ytm_sync.config import MusicBrainzSettings
from ytm_sync.domain.release_policy import MatchQuery
from ytm_sync.models import (
    UNKNOWN_ARTIST,
    UNKNOWN_TITLE,
    MusicBrainzEnrichment,
    SourceMetadata,
)

SEARCH_URL = f"{MUSICBRAINZ_BASE_URL}/recording"
RG_BASE = f"{MUSICBRAINZ_BASE_URL}/release-group"
CONTACT = "ops@example.test"
UA = f"ytm-sync/{__version__} ( {CONTACT} )"


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class FakeClock:
    """Advancing fake clock: ``sleep`` records the wait and moves time forward."""

    def __init__(self, start: float = 100.0):
        self.now = float(start)
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FixedClock:
    """Fake clock that never advances (checks defensive limiter behaviour)."""

    def __init__(self, start: float = 50.0):
        self.now = float(start)
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


class FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, *, json_error: BaseException | None = None):
        self.status_code = status_code
        self._json_data = json_data
        self._json_error = json_error

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


class FakeSession:
    """requests.Session stand-in: records GET calls and serves queued items."""

    def __init__(self, responses=(), *, clock: FakeClock | FixedClock | None = None, exc: BaseException | None = None):
        self.responses = list(responses)
        self.clock = clock
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any):
        params = kwargs.get("params")
        headers = kwargs.get("headers")
        self.calls.append(
            {
                "url": url,
                "params": dict(params) if params is not None else {},
                "headers": dict(headers) if headers is not None else {},
                "timeout": kwargs.get("timeout"),
                "start": None if self.clock is None else float(self.clock.now),
            }
        )
        if self.exc is not None:
            raise self.exc
        if not self.responses:
            raise AssertionError(f"unexpected MusicBrainz GET {url!r}")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class ListLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.debugs: list[str] = []

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(message % args if args else str(message))

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.debugs.append(message % args if args else str(message))


def settings(**overrides: Any) -> MusicBrainzSettings:
    values: dict[str, Any] = dict(
        enabled=True,
        contact=CONTACT,
        timeout=3.5,
        rate_limit_seconds=1.0,
        match_threshold=82.0,
        preferred_countries=("XW", "US"),
    )
    values.update(overrides)
    return MusicBrainzSettings(**values)


def make_client(
    *,
    responses=(),
    exc: BaseException | None = None,
    clock: FakeClock | FixedClock | None = None,
    logger: Any | None = None,
    **setting_overrides: Any,
):
    clock = clock if clock is not None else FakeClock()
    session = FakeSession(responses, clock=clock, exc=exc)
    client = MusicBrainzClient(
        settings(**setting_overrides),
        session=session,
        sleep=clock.sleep,
        clock=clock.clock,
        logger=logger,
    )
    return client, session, clock


def source(**overrides: Any) -> SourceMetadata:
    values: dict[str, Any] = dict(title="Midnight City", artists=("M83",))
    values.update(overrides)
    return SourceMetadata(**values)


def search_ok(*recordings: Any) -> FakeResponse:
    return FakeResponse(200, {"recordings": list(recordings)})


def rg_ok(*tags: dict[str, Any]) -> FakeResponse:
    return FakeResponse(200, {"release-group": {"id": "rg-selected", "tag-list": list(tags)}})


def make_match(
    *,
    recording_genres: tuple[str, ...] = (),
    release_group_id: str | None = "rg-selected",
    recording_id: str = "rec-1",
    release_id: str = "rel-xw",
) -> SimpleNamespace:
    """Domain-boundary test double with just the MatchResult attributes used."""

    return SimpleNamespace(
        recording={"id": recording_id},
        release={"id": release_id},
        release_aligned=True,
        confidence=97.5,
        title_similarity=100.0,
        artist_similarity=100.0,
        album_similarity=None,
        recording_genres=tuple(recording_genres),
        release_group_id=release_group_id,
    )


def stub_domain(
    monkeypatch,
    *,
    match: Any = None,
    enrichment: MusicBrainzEnrichment | None = None,
    choose_exc: BaseException | None = None,
    enrich_exc: BaseException | None = None,
) -> dict[str, Any]:
    """Replace choose_match / enrichment_from_match in the adapter namespace."""

    captured: dict[str, Any] = {}

    def fake_choose(recordings, query, *, threshold=82.0, preferred_countries=("XW", "US")):
        captured["recordings"] = recordings
        captured["query"] = query
        captured["threshold"] = threshold
        captured["preferred_countries"] = tuple(preferred_countries)
        if choose_exc is not None:
            raise choose_exc
        return match

    def fake_enrich(match_arg, *, release_group_tags=()):
        captured["match"] = match_arg
        captured["release_group_tags"] = tuple(release_group_tags)
        if enrich_exc is not None:
            raise enrich_exc
        if enrichment is not None:
            return enrichment
        tags = tuple(release_group_tags)
        genres = tags if tags else tuple(getattr(match_arg, "recording_genres", ()) or ())
        return MusicBrainzEnrichment(
            recording_id="rec-1",
            release_id="rel-xw",
            artist_ids=("artist-m83",),
            isrc="USABC1234567",
            label="XW Label",
            catalog_number="XW-CAT",
            album="Hurry Up, We're Dreaming",
            date="2011-10-17",
            genres=genres,
            confidence=97.5,
            release_aligned=True,
        )

    monkeypatch.setattr(mb_mod, "choose_match", fake_choose)
    monkeypatch.setattr(mb_mod, "enrichment_from_match", fake_enrich)
    return captured


# --- Real-domain candidate builders (raw MusicBrainz search JSON shapes) ----


def make_release(
    rel_id: str,
    *,
    title: str = "Hurry Up, We're Dreaming",
    status: str = "Official",
    country: str | None = "XW",
    date: str | None = "2011-10-17",
    rg_id: str | None = None,
    label: str | None = None,
    catalog: str | None = None,
) -> dict[str, Any]:
    release: dict[str, Any] = {
        "id": rel_id,
        "title": title,
        "status": status,
        "release-group": {"id": rg_id or f"rg-{rel_id}", "title": title},
    }
    if country is not None:
        release["country"] = country
    if date is not None:
        release["date"] = date
    if label is not None or catalog is not None:
        release["label-info-list"] = [
            {"label": {"name": label} if label is not None else None, "catalog-number": catalog}
        ]
    return release


def make_recording(
    rec_id: str = "rec-selected",
    *,
    title: str = "Midnight City",
    artist: str = "M83",
    artist_id: str = "artist-m83",
    score: int | None = 100,
    isrc: str = "USABC1234567",
    tags: list[tuple[str, int]] | None = None,
    releases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    recording: dict[str, Any] = {
        "id": rec_id,
        "title": title,
        "artist-credit": [{"artist": {"id": artist_id, "name": artist}, "name": artist}],
    }
    if score is not None:
        recording["score"] = score
    if isrc:
        recording["isrc-list"] = [isrc]
    if tags is not None:
        recording["tag-list"] = [{"name": name, "count": count} for name, count in tags]
    if releases is not None:
        recording["releases"] = releases
    return recording


def default_releases() -> list[dict[str, Any]]:
    # Deliberately not in preference order: bootleg first, US before XW.  The
    # release policy (not API order) must pick the official XW release.
    return [
        make_release("rel-boot", status="Bootleg", country="US", date="2011-01-01", rg_id="rg-boot", label="Boot Label", catalog="BOOT-1"),
        make_release("rel-us", country="US", date="2011-10-18", rg_id="rg-us", label="US Label", catalog="US-CAT"),
        make_release("rel-xw", country="XW", date="2011-10-17", rg_id="rg-xw", label="XW Label", catalog="XW-CAT"),
    ]


def full_candidate(*, rec_id: str = "rec-selected", tags: list[tuple[str, int]] | None = None) -> dict[str, Any]:
    return make_recording(rec_id, tags=tags, releases=default_releases())


# ===========================================================================
# 1. Query construction and MatchQuery hand-off
# ===========================================================================


@pytest.mark.parametrize(
    "overrides, expected_query, expected_match_query",
    [
        pytest.param(
            {"title": "Midnight City", "artists": ("M83",), "album": "Hurry Up, We're Dreaming"},
            'recording:"Midnight City" AND artist:"M83" AND release:"Hurry Up, We\'re Dreaming"',
            MatchQuery(title="Midnight City", artists=("M83",), album="Hurry Up, We're Dreaming"),
            id="title-artist-album",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": ("M83",), "album": ""},
            'recording:"Midnight City" AND artist:"M83"',
            MatchQuery(title="Midnight City", artists=("M83",), album=""),
            id="no-album-omits-release-clause",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": ("M83",), "album": "   "},
            'recording:"Midnight City" AND artist:"M83"',
            MatchQuery(title="Midnight City", artists=("M83",), album=""),
            id="whitespace-album-omitted",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": ("M83",), "album": "Unknown"},
            'recording:"Midnight City" AND artist:"M83"',
            MatchQuery(title="Midnight City", artists=("M83",), album=""),
            id="placeholder-album-omitted",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": ("M83", "Guest Artist")},
            'recording:"Midnight City" AND artist:"M83"',
            MatchQuery(title="Midnight City", artists=("M83", "Guest Artist"), album=""),
            id="only-primary-artist-in-query",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": ()},
            'recording:"Midnight City"',
            MatchQuery(title="Midnight City", artists=(), album=""),
            id="no-artists-title-only",
        ),
        pytest.param(
            {"title": "Midnight City", "artists": (UNKNOWN_ARTIST,)},
            'recording:"Midnight City"',
            MatchQuery(title="Midnight City", artists=(UNKNOWN_ARTIST,), album=""),
            id="fallback-artist-omitted-from-query",
        ),
        pytest.param(
            {"title": "  Midnight   City  ", "artists": ("  M83  ",), "album": "  Hurry   Up  "},
            'recording:"Midnight City" AND artist:"M83" AND release:"Hurry Up"',
            MatchQuery(title="Midnight City", artists=("M83",), album="Hurry Up"),
            id="whitespace-normalised",
        ),
    ],
)
def test_enrich_builds_query_and_passes_match_query_to_policy(
    monkeypatch, overrides, expected_query, expected_match_query
):
    captured = stub_domain(monkeypatch, match=None)
    client, session, clock = make_client(
        responses=[search_ok({"id": "candidate-1"})],
        match_threshold=77.5,
        preferred_countries=("US", "GB"),
    )

    result = client.enrich(source(**overrides))

    assert result is None  # no match from the policy stub
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == SEARCH_URL
    assert call["params"] == {"query": expected_query, "fmt": "json", "limit": 10}
    assert call["timeout"] == 3.5
    assert call["headers"]["User-Agent"] == UA
    assert call["headers"]["Accept"] == "application/json"
    # The raw recording list is handed to the policy untouched.
    assert captured["recordings"] == [{"id": "candidate-1"}]
    assert captured["query"] == expected_match_query
    assert captured["threshold"] == 77.5
    assert captured["preferred_countries"] == ("US", "GB")
    # No match -> enrichment mapping is never invoked; first request never waits.
    assert "match" not in captured
    assert clock.sleeps == []
    assert session.calls[0]["start"] == 100.0


def test_query_escapes_quotes_and_backslashes_inside_lucene_phrases(monkeypatch):
    captured = stub_domain(monkeypatch, match=None)
    client, session, _ = make_client(responses=[search_ok()])
    title = 'Say "Hello" \\ World'
    artist = 'The "Quoted" Band'
    album = "Back\\slash Album"

    assert client.enrich(source(title=title, artists=(artist,), album=album)) is None

    expected = (
        'recording:"Say \\"Hello\\" \\\\ World" '
        'AND artist:"The \\"Quoted\\" Band" '
        'AND release:"Back\\\\slash Album"'
    )
    assert session.calls[0]["params"]["query"] == expected
    assert build_recording_query(source(title=title, artists=(artist,), album=album)) == expected
    # The unescaped text (not the Lucene-escaped text) is what the policy matches.
    assert captured["query"] == MatchQuery(title=title, artists=(artist,), album=album)


@pytest.mark.parametrize(
    "overrides",
    [
        {"title": UNKNOWN_TITLE, "artists": ("M83",), "album": "Hurry Up, We're Dreaming"},
        {"title": UNKNOWN_TITLE, "artists": (), "album": ""},
        {"title": "", "artists": ("M83",), "album": ""},
        {"title": "   ", "artists": (), "album": ""},
    ],
)
def test_nothing_meaningful_to_search_makes_no_request(monkeypatch, overrides):
    captured = stub_domain(monkeypatch, match=make_match())
    client, session, clock = make_client(responses=[])

    assert client.enrich(source(**overrides)) is None

    assert session.calls == []
    assert clock.sleeps == []
    assert captured == {}
    assert build_recording_query(source(**overrides)) == ""


# ===========================================================================
# 2. Successful enrichment (domain boundary stubbed)
# ===========================================================================


def test_successful_enrichment_returns_mapped_enrichment_and_skips_rg_when_recording_has_genres(monkeypatch):
    match = make_match(recording_genres=("synthpop", "pop"), release_group_id="rg-selected")
    captured = stub_domain(monkeypatch, match=match)
    recordings = [{"id": "rec-1", "title": "Midnight City"}, {"id": "rec-2"}]
    client, session, clock = make_client(responses=[search_ok(*recordings)])

    result = client.enrich(source())

    assert isinstance(result, MusicBrainzEnrichment)
    assert result.recording_id == "rec-1"
    assert result.release_id == "rel-xw"
    assert result.artist_ids == ("artist-m83",)
    assert result.isrc == "USABC1234567"
    assert result.label == "XW Label"
    assert result.catalog_number == "XW-CAT"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.date == "2011-10-17"
    assert result.genres == ("synthpop", "pop")
    assert result.confidence == 97.5
    assert result.release_aligned is True
    # Policy got the raw candidates, MatchQuery, and the configured knobs.
    assert captured["recordings"] == recordings
    assert captured["query"] == MatchQuery(title="Midnight City", artists=("M83",), album="")
    assert captured["threshold"] == 82.0
    assert captured["preferred_countries"] == ("XW", "US")
    assert captured["match"] is match
    assert captured["release_group_tags"] == ()
    # Recording genres present -> only the search request, no RG lookup.
    assert [call["url"] for call in session.calls] == [SEARCH_URL]
    assert clock.sleeps == []


def test_threshold_and_preferred_countries_are_forwarded_to_policy(monkeypatch):
    match = make_match(recording_genres=("synthpop",))
    captured = stub_domain(monkeypatch, match=match)
    client, session, _ = make_client(
        responses=[search_ok({"id": "rec-1"})],
        match_threshold=64.25,
        preferred_countries=("US", "XW", "GB"),
    )

    result = client.enrich(source(album="Hurry Up, We're Dreaming"))

    assert result is not None
    assert captured["threshold"] == 64.25
    assert captured["preferred_countries"] == ("US", "XW", "GB")
    assert captured["query"] == MatchQuery(
        title="Midnight City", artists=("M83",), album="Hurry Up, We're Dreaming"
    )
    assert len(session.calls) == 1


def test_policy_returning_no_match_returns_none_without_mapping(monkeypatch):
    captured = stub_domain(monkeypatch, match=None)
    client, session, clock = make_client(responses=[search_ok({"id": "rec-1"})])

    assert client.enrich(source()) is None

    assert len(session.calls) == 1
    assert "match" not in captured
    assert clock.sleeps == []


# ===========================================================================
# 3. Release-group fallback conditions (domain boundary stubbed)
# ===========================================================================


RG_TAGS_UNSORTED = [
    {"name": "rock", "count": 5},
    {"name": "pop", "count": 9},
    {"name": "electronic", "count": 5},
    {"name": "indie", "count": 2},
    {"name": "ambient", "count": 5},
    {"name": "synthpop", "count": 9},
    {"name": "dream pop", "count": 5},
    {"name": "jazz", "count": 1},
]
# count desc, then name case-insensitively; capped at five.
RG_TAGS_EXPECTED = ("pop", "synthpop", "ambient", "dream pop", "electronic")


@pytest.mark.parametrize(
    "source_genres, recording_genres, rg_id, expect_rg, expected_tags, expected_result_genres",
    [
        pytest.param((), (), "rg-selected", True, RG_TAGS_EXPECTED, RG_TAGS_EXPECTED, id="fallback-rg-tags"),
        pytest.param((), ("synthpop",), "rg-selected", False, (), ("synthpop",), id="recording-genres-win"),
        pytest.param(("Rock",), (), "rg-selected", False, (), (), id="source-genres-win"),
        pytest.param(("Rock",), ("synthpop",), "rg-selected", False, (), ("synthpop",), id="both-have-genres"),
        pytest.param((), (), None, False, (), (), id="no-release-group-id"),
        pytest.param((), (), "", False, (), (), id="empty-release-group-id"),
        pytest.param(("   ",), (), "rg-selected", True, RG_TAGS_EXPECTED, RG_TAGS_EXPECTED, id="blank-source-genres-ignored"),
        pytest.param((), ("   ",), "rg-selected", True, RG_TAGS_EXPECTED, RG_TAGS_EXPECTED, id="blank-recording-genres-ignored"),
    ],
)
def test_release_group_lookup_conditions(
    monkeypatch, source_genres, recording_genres, rg_id, expect_rg, expected_tags, expected_result_genres
):
    match = make_match(recording_genres=recording_genres, release_group_id=rg_id)
    captured = stub_domain(monkeypatch, match=match)
    responses = [search_ok({"id": "rec-1"})]
    if expect_rg:
        responses.append(rg_ok(*RG_TAGS_UNSORTED))
    client, session, clock = make_client(responses=responses)

    result = client.enrich(source(genres=source_genres))

    assert result is not None
    assert result.genres == expected_result_genres
    assert captured["release_group_tags"] == expected_tags
    assert captured["match"] is match

    if expect_rg:
        assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-selected"]
        rg_call = session.calls[1]
        assert rg_call["params"] == {"inc": "tags", "fmt": "json"}
        assert rg_call["timeout"] == 3.5
        assert rg_call["headers"]["User-Agent"] == UA
        assert len(expected_tags) == RELEASE_GROUP_TAG_LIMIT
        # The RG lookup shares the limiter: search at t=100, RG lookup at t=101.
        assert rg_call["start"] == 101.0
        assert clock.sleeps == [1.0]
    else:
        assert [call["url"] for call in session.calls] == [SEARCH_URL]
        assert clock.sleeps == []


# ===========================================================================
# 4. Release-group lookup failures are best effort (lead-approved behaviour)
# ===========================================================================


RG_FAILURES = [
    pytest.param(FakeResponse(404, {"error": "Not Found"}), id="http-404"),
    pytest.param(FakeResponse(500, {}), id="http-500"),
    pytest.param(FakeResponse(503, {"error": "service unavailable"}), id="http-503"),
    pytest.param(FakeResponse(429, {}), id="http-429"),
    pytest.param(FakeResponse(200, json_error=ValueError("Expecting value: line 1 column 1")), id="invalid-json"),
    pytest.param(FakeResponse(200, json_error=json.JSONDecodeError("bad json", "", 0)), id="json-decode-error"),
    pytest.param(FakeResponse(200, {"unexpected": "payload"}), id="missing-release-group"),
    pytest.param(FakeResponse(200, {"release-group": ["not", "a", "mapping"]}), id="bad-release-group-type"),
    pytest.param(FakeResponse(200, {"release-group": {"id": "rg-selected", "tag-list": "oops"}}), id="bad-tag-list"),
    pytest.param(requests.Timeout("rg lookup timed out"), id="timeout"),
    pytest.param(requests.ConnectionError("rg connection reset"), id="connection-error"),
    pytest.param(OSError("rg network down"), id="os-error"),
]


@pytest.mark.parametrize("failure", RG_FAILURES)
def test_release_group_lookup_failure_keeps_match_without_genres(monkeypatch, failure):
    match = make_match(recording_genres=(), release_group_id="rg-selected")
    captured = stub_domain(monkeypatch, match=match)
    logger = ListLogger()
    client, session, clock = make_client(
        responses=[search_ok({"id": "rec-1"}), failure],
        logger=logger,
    )

    result = client.enrich(source())

    # The match is NOT dropped: recording/release fields survive without genres.
    assert result is not None
    assert result.recording_id == "rec-1"
    assert result.release_id == "rel-xw"
    assert result.artist_ids == ("artist-m83",)
    assert result.isrc == "USABC1234567"
    assert result.label == "XW Label"
    assert result.catalog_number == "XW-CAT"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.date == "2011-10-17"
    assert result.genres == ()
    assert result.release_aligned is True
    assert captured["match"] is match
    assert captured["release_group_tags"] == ()
    # Both requests happened; the failure was logged and never raised.
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-selected"]
    assert clock.sleeps == [1.0]
    assert any("release-group" in warning for warning in logger.warnings)
    assert "rg-selected" in logger.warnings[0]


def test_unexpected_rg_lookup_exception_is_best_effort(monkeypatch):
    class ExplodingTags(MusicBrainzClient):
        def get_release_group_tags(self, release_group_id):  # type: ignore[override]
            raise RuntimeError("totally unexpected RG failure")

    match = make_match(recording_genres=(), release_group_id="rg-selected")
    captured = stub_domain(monkeypatch, match=match)
    logger = ListLogger()
    clock = FakeClock()
    session = FakeSession([search_ok({"id": "rec-1"})], clock=clock)
    client = ExplodingTags(settings(), session=session, sleep=clock.sleep, clock=clock.clock, logger=logger)

    result = client.enrich(source())

    assert result is not None
    assert result.recording_id == "rec-1"
    assert result.release_id == "rel-xw"
    assert result.genres == ()
    assert captured["release_group_tags"] == ()
    assert [call["url"] for call in session.calls] == [SEARCH_URL]
    assert any("release-group" in warning for warning in logger.warnings)


# ===========================================================================
# 5. Search failures -> log + None (never raise, no RG lookup)
# ===========================================================================


SEARCH_FAILURES = [
    pytest.param(FakeResponse(400, {}), id="http-400"),
    pytest.param(FakeResponse(403, {}), id="http-403"),
    pytest.param(FakeResponse(404, {}), id="http-404"),
    pytest.param(FakeResponse(429, {}), id="http-429"),
    pytest.param(FakeResponse(500, {}), id="http-500"),
    pytest.param(FakeResponse(503, {}), id="http-503"),
    pytest.param(FakeResponse(204, {}), id="http-204"),
    pytest.param(FakeResponse(200, json_error=ValueError("Expecting value")), id="invalid-json"),
    pytest.param(FakeResponse(200, json_error=json.JSONDecodeError("bad", "", 0)), id="json-decode-error"),
    pytest.param(FakeResponse(200, None), id="json-null"),
    pytest.param(FakeResponse(200, ["not", "an", "object"]), id="json-list"),
    pytest.param(FakeResponse(200, "a string"), id="json-string"),
    pytest.param(FakeResponse(200, {}), id="missing-recordings"),
    pytest.param(FakeResponse(200, {"recordings": None}), id="recordings-null"),
    pytest.param(FakeResponse(200, {"recordings": "none"}), id="recordings-string"),
    pytest.param(FakeResponse(200, {"recordings": {"id": "x"}}), id="recordings-object"),
    pytest.param(FakeResponse(200, {"recordings": ["not-a-dict", 42]}), id="recordings-no-objects"),
    pytest.param(FakeResponse(200, {"error": "something went wrong"}), id="error-envelope"),
    pytest.param(requests.Timeout("search timed out"), id="timeout"),
    pytest.param(requests.ConnectionError("connection refused"), id="connection-error"),
    pytest.param(requests.RequestException("transport boom"), id="request-exception"),
    pytest.param(OSError("network down"), id="os-error"),
    pytest.param(RuntimeError("unexpected session bug"), id="runtime-error"),
]


@pytest.mark.parametrize("failure", SEARCH_FAILURES)
def test_search_failure_logs_and_returns_none_without_rg_lookup(monkeypatch, failure):
    captured = stub_domain(monkeypatch, match=make_match(recording_genres=()))
    logger = ListLogger()
    client, session, clock = make_client(responses=[failure], logger=logger)

    result = client.enrich(source())

    assert result is None
    assert len(session.calls) == 1
    assert session.calls[0]["url"] == SEARCH_URL
    assert captured == {}  # neither choose_match nor enrichment_from_match ran
    assert logger.warnings  # failure was logged
    assert clock.sleeps == []


def test_choose_match_exception_is_logged_and_returns_none(monkeypatch):
    captured = stub_domain(monkeypatch, match=None, choose_exc=RuntimeError("policy exploded"))
    logger = ListLogger()
    client, session, _ = make_client(responses=[search_ok({"id": "rec-1"})], logger=logger)

    assert client.enrich(source()) is None

    assert len(session.calls) == 1
    assert captured["threshold"] == 82.0
    assert "match" not in captured  # mapping never reached
    assert any("policy exploded" in warning for warning in logger.warnings)


def test_enrichment_mapping_exception_is_logged_and_returns_none(monkeypatch):
    captured = stub_domain(
        monkeypatch,
        match=make_match(recording_genres=("synthpop",)),
        enrich_exc=ValueError("bad mapping"),
    )
    logger = ListLogger()
    client, session, _ = make_client(responses=[search_ok({"id": "rec-1"})], logger=logger)

    assert client.enrich(source()) is None

    assert len(session.calls) == 1
    assert "match" in captured  # mapping was attempted, then failed safely
    assert any("bad mapping" in warning for warning in logger.warnings)


# ===========================================================================
# 6. Disabled / zero requests
# ===========================================================================


def test_disabled_client_makes_zero_requests():
    client, session, clock = make_client(enabled=False, responses=[])

    assert client.enrich(source()) is None

    assert session.calls == []
    assert clock.sleeps == []


def test_disabled_client_with_real_default_session_makes_no_request():
    # No fake session: if the disabled guard failed this would attempt a real
    # network call.  It must short-circuit before touching the session.
    client = MusicBrainzClient(settings(enabled=False))
    assert client.enrich(source()) is None


# ===========================================================================
# 7. Rate limiting (shared across searches and release-group lookups)
# ===========================================================================


def test_first_request_goes_immediately_without_waiting():
    clock = FakeClock(100.0)
    client, session, _ = make_client(responses=[search_ok()], clock=clock)

    assert client.search_recordings('recording:"x"') == []

    assert [call["start"] for call in session.calls] == [100.0]
    assert clock.sleeps == []


def test_shared_rate_limiter_spaces_searches_and_release_group_lookups():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[
            search_ok({"id": "a"}),
            rg_ok({"name": "synthpop", "count": 9}, {"name": "rock", "count": 1}),
            search_ok({"id": "b"}),
        ],
        clock=clock,
        rate_limit_seconds=1.0,
    )

    assert client.search_recordings("q1") == [{"id": "a"}]
    assert client.get_release_group_tags("rg-1") == ("synthpop", "rock")
    assert client.search_recordings("q2") == [{"id": "b"}]

    starts = [call["start"] for call in session.calls]
    assert starts == [100.0, 101.0, 102.0]
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-1", SEARCH_URL]
    assert clock.sleeps == [1.0, 1.0]
    assert all(later - earlier >= 1.0 for earlier, later in zip(starts, starts[1:]))


def test_rate_limit_uses_configured_interval_not_a_hardcoded_second():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[search_ok({"id": "a"}), rg_ok({"name": "pop", "count": 2}), search_ok({"id": "b"})],
        clock=clock,
        rate_limit_seconds=2.5,
    )

    client.search_recordings("q1")
    client.get_release_group_tags("rg-1")
    client.search_recordings("q2")

    starts = [call["start"] for call in session.calls]
    assert starts == [100.0, 102.5, 105.0]
    assert clock.sleeps == [2.5, 2.5]


def test_rate_limiter_waits_after_failed_requests_too():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[FakeResponse(500, {}), rg_ok({"name": "pop", "count": 2}), search_ok({"id": "b"})],
        clock=clock,
        rate_limit_seconds=1.0,
    )

    with pytest.raises(MusicBrainzError):
        client.search_recordings("q1")
    assert client.get_release_group_tags("rg-1") == ("pop",)
    assert client.search_recordings("q2") == [{"id": "b"}]

    assert [call["start"] for call in session.calls] == [100.0, 101.0, 102.0]
    assert clock.sleeps == [1.0, 1.0]


def test_no_sleep_when_enough_time_has_already_elapsed():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[search_ok({"id": "a"}), search_ok({"id": "b"}), search_ok({"id": "c"})],
        clock=clock,
        rate_limit_seconds=1.0,
    )

    client.search_recordings("q1")
    clock.now += 5.0  # time passed naturally between calls
    client.search_recordings("q2")
    client.search_recordings("q3")

    assert [call["start"] for call in session.calls] == [100.0, 105.0, 106.0]
    assert clock.sleeps == [1.0]


def test_rate_limiter_still_waits_interval_each_time_when_fake_sleep_does_not_advance_clock():
    clock = FixedClock(50.0)
    session = FakeSession(
        [search_ok({"id": "a"}), rg_ok({"name": "pop", "count": 2}), search_ok({"id": "b"})],
        clock=clock,
    )
    client = MusicBrainzClient(
        settings(rate_limit_seconds=1.0),
        session=session,
        sleep=clock.sleep,
        clock=clock.clock,
    )

    client.search_recordings("q1")
    client.get_release_group_tags("rg-1")
    client.search_recordings("q2")

    # Every request after the first must still wait a full interval.
    assert clock.sleeps == [1.0, 1.0]
    assert [call["start"] for call in session.calls] == [50.0, 50.0, 50.0]


def test_zero_rate_limit_disables_waiting():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[search_ok({"id": "a"}), rg_ok({"name": "pop", "count": 2}), search_ok({"id": "b"})],
        clock=clock,
        rate_limit_seconds=0.0,
    )

    client.search_recordings("q1")
    client.get_release_group_tags("rg-1")
    client.search_recordings("q2")

    assert [call["start"] for call in session.calls] == [100.0, 100.0, 100.0]
    assert clock.sleeps == []


def test_enrich_shares_one_limiter_across_search_and_rg_lookup(monkeypatch):
    match = make_match(recording_genres=(), release_group_id="rg-selected")
    stub_domain(monkeypatch, match=match)
    clock = FakeClock(100.0)
    tags = [{"name": "synthpop", "count": 9}, {"name": "rock", "count": 2}]
    client, session, _ = make_client(
        responses=[search_ok({"id": "rec-1"}), rg_ok(*tags), search_ok({"id": "rec-1"}), rg_ok(*tags)],
        clock=clock,
        rate_limit_seconds=1.0,
    )

    first = client.enrich(source())
    second = client.enrich(source())

    assert first is not None and second is not None
    assert first.genres == ("synthpop", "rock") and second.genres == ("synthpop", "rock")
    assert [call["url"] for call in session.calls] == [
        SEARCH_URL,
        f"{RG_BASE}/rg-selected",
        SEARCH_URL,
        f"{RG_BASE}/rg-selected",
    ]
    # search@100, rg@101, search@102, rg@103 -- one shared timeline.
    assert [call["start"] for call in session.calls] == [100.0, 101.0, 102.0, 103.0]
    assert clock.sleeps == [1.0, 1.0, 1.0]


# ===========================================================================
# 8. Low-level helpers: search_recordings / get_release_group_tags
# ===========================================================================


def test_search_recordings_returns_only_recording_objects_and_forwards_limit():
    client, session, clock = make_client(
        responses=[FakeResponse(200, {"recordings": [{"id": "a"}, "bad", 3, {"id": "b"}]})]
    )

    result = client.search_recordings("recording:\"x\"", limit=3)

    assert result == [{"id": "a"}, {"id": "b"}]
    assert session.calls[0]["params"] == {"query": 'recording:"x"', "fmt": "json", "limit": 3}
    assert clock.sleeps == []


def test_search_recordings_default_limit_is_ten():
    client, session, _ = make_client(responses=[search_ok()])
    assert client.search_recordings('recording:"x"') == []
    assert session.calls[0]["params"] == {"query": 'recording:"x"', "fmt": "json", "limit": 10}


def test_search_recordings_blank_query_makes_no_request():
    client, session, clock = make_client(responses=[])
    assert client.search_recordings("") == []
    assert client.search_recordings("   ") == []
    assert session.calls == []
    assert clock.sleeps == []


@pytest.mark.parametrize("limit", [0, -1, "not-an-int", None])
def test_search_recordings_invalid_limit_raises_without_request(limit):
    client, session, _ = make_client(responses=[])
    with pytest.raises(MusicBrainzError):
        client.search_recordings('recording:"x"', limit=limit)  # type: ignore[arg-type]
    assert session.calls == []


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(FakeResponse(500, {}), id="http-500"),
        pytest.param(FakeResponse(200, json_error=ValueError("bad json")), id="bad-json"),
        pytest.param(FakeResponse(200, {}), id="missing-recordings"),
        pytest.param(FakeResponse(200, {"recordings": "none"}), id="recordings-not-list"),
        pytest.param(FakeResponse(200, {"recordings": ["x", "y"]}), id="recordings-not-objects"),
        pytest.param(requests.Timeout("slow"), id="timeout"),
    ],
)
def test_search_recordings_errors_raise_musicbrainz_error(response):
    client, session, _ = make_client(responses=[response])
    with pytest.raises(MusicBrainzError):
        client.search_recordings('recording:"x"')
    assert len(session.calls) == 1


def test_get_release_group_tags_orders_by_count_then_name_and_caps_at_limit():
    session = FakeSession(
        [FakeResponse(200, {"release-group": {"id": "rg-x", "tag-list": RG_TAGS_UNSORTED}})]
    )
    clock = FakeClock(100.0)
    client = MusicBrainzClient(settings(), session=session, sleep=clock.sleep, clock=clock.clock)

    tags = client.get_release_group_tags("rg-x")

    assert tags == RG_TAGS_EXPECTED
    assert len(tags) == RELEASE_GROUP_TAG_LIMIT
    call = session.calls[0]
    assert call["url"] == f"{RG_BASE}/rg-x"
    assert call["params"] == {"inc": "tags", "fmt": "json"}
    assert call["timeout"] == 3.5
    assert call["headers"]["User-Agent"] == UA
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "group, expected",
    [
        pytest.param({}, (), id="missing-tag-list"),
        pytest.param({"tag-list": None}, (), id="null-tag-list"),
        pytest.param({"tag-list": []}, (), id="empty-tag-list"),
        pytest.param(
            {
                "tag-list": [
                    "not-a-mapping",
                    42,
                    {"name": ""},
                    {"name": "   ", "count": 99},
                    {"count": 4},
                    {"name": "  Rock  ", "count": "3"},
                    {"name": "rock", "count": 3},  # case-insensitive duplicate
                    {"name": "Pop"},
                    {"name": "Ambient", "count": 5},
                ]
            },
            ("Ambient", "Rock", "Pop"),
            id="odd-entries-ignored-and-deduped",
        ),
    ],
)
def test_get_release_group_tags_tolerates_missing_or_odd_tag_entries(group, expected):
    payload = {"release-group": {"id": "rg-x", **group}}
    client, session, _ = make_client(responses=[FakeResponse(200, payload)])
    assert client.get_release_group_tags("rg-x") == expected
    assert len(session.calls) == 1


@pytest.mark.parametrize("rg_id", ["", "   ", None])
def test_get_release_group_tags_blank_id_makes_no_request(rg_id):
    client, session, clock = make_client(responses=[])
    assert client.get_release_group_tags(rg_id) == ()  # type: ignore[arg-type]
    assert session.calls == []
    assert clock.sleeps == []


def test_get_release_group_tags_url_quotes_the_id():
    client, session, _ = make_client(responses=[rg_ok({"name": "pop", "count": 2})])
    assert client.get_release_group_tags(" rg/1?x=y ") == ("pop",)
    assert session.calls[0]["url"] == f"{RG_BASE}/rg%2F1%3Fx%3Dy"
    assert session.calls[0]["params"] == {"inc": "tags", "fmt": "json"}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(FakeResponse(500, {}), id="http-500"),
        pytest.param(FakeResponse(404, {}), id="http-404"),
        pytest.param(FakeResponse(200, json_error=ValueError("bad json")), id="bad-json"),
        pytest.param(FakeResponse(200, {}), id="missing-release-group"),
        pytest.param(FakeResponse(200, {"release-group": "not-a-mapping"}), id="release-group-not-object"),
        pytest.param(FakeResponse(200, {"release-group": {"id": "rg-x", "tag-list": "oops"}}), id="tag-list-not-list"),
        pytest.param(requests.Timeout("slow"), id="timeout"),
    ],
)
def test_get_release_group_tags_errors_raise_musicbrainz_error(payload):
    client, session, _ = make_client(responses=[payload])
    with pytest.raises(MusicBrainzError):
        client.get_release_group_tags("rg-x")
    assert len(session.calls) == 1


# ===========================================================================
# 9. End-to-end through the real domain policy
# ===========================================================================


def test_real_domain_enrichment_prefers_xw_release_and_fills_rg_genres():
    tags = [
        {"name": "rock", "count": 5},
        {"name": "synthpop", "count": 9},
        {"name": "dream pop", "count": 4},
    ]
    client, session, clock = make_client(responses=[search_ok(full_candidate()), rg_ok(*tags)])

    result = client.enrich(source())

    assert isinstance(result, MusicBrainzEnrichment)
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"  # official XW preferred over US and bootleg
    assert result.artist_ids == ("artist-m83",)
    assert result.isrc == "USABC1234567"
    assert result.label == "XW Label"
    assert result.catalog_number == "XW-CAT"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.date == "2011-10-17"
    assert result.genres == ("synthpop", "rock", "dream pop")
    assert result.confidence == 100.0
    assert result.release_aligned is True

    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-xw"]
    search_call, rg_call = session.calls
    assert search_call["params"] == {
        "query": 'recording:"Midnight City" AND artist:"M83"',
        "fmt": "json",
        "limit": 10,
    }
    assert rg_call["params"] == {"inc": "tags", "fmt": "json"}
    assert rg_call["headers"]["User-Agent"] == UA
    assert rg_call["timeout"] == 3.5
    assert [call["start"] for call in session.calls] == [100.0, 101.0]
    assert clock.sleeps == [1.0]


def test_real_domain_preferred_countries_setting_selects_us_release_and_its_rg():
    tags = [{"name": "pop", "count": 3}]
    client, session, clock = make_client(
        responses=[search_ok(full_candidate()), rg_ok(*tags)],
        preferred_countries=("US",),
    )

    result = client.enrich(source())

    assert result is not None
    assert result.release_id == "rel-us"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.date == "2011-10-18"
    assert result.label == "US Label"
    assert result.catalog_number == "US-CAT"
    assert result.genres == ("pop",)
    assert result.release_aligned is True
    # The RG lookup follows the release selected under the configured preference.
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-us"]
    assert clock.sleeps == [1.0]


def test_real_domain_rg_lookup_uses_only_selected_recordings_selected_release_group():
    # Three recordings with different release groups.  A naive "first result"
    # pick or a "leftover releases from the last loop iteration" bug would
    # fetch rg-other or rg-decoy; the selected middle recording's chosen
    # release group is rg-selected (never its own non-selected rg-leftover).
    other = make_recording(
        "rec-other",
        title="Completely Different Song",
        artist="Nobody",
        artist_id="artist-nobody",
        isrc="USZZZ0000001",
        releases=[make_release("rel-other", title="Other Album", country="US", date="2001-01-01", rg_id="rg-other", label="Other Label", catalog="OTH-1")],
    )
    selected = make_recording(
        "rec-selected",
        releases=[
            make_release("rel-boot", status="Bootleg", country="US", date="2011-01-01", rg_id="rg-leftover", label="Boot Label", catalog="BOOT-1"),
            make_release("rel-us", country="US", date="2011-10-18", rg_id="rg-us", label="US Label", catalog="US-CAT"),
            make_release("rel-xw", country="XW", date="2011-10-17", rg_id="rg-selected", label="XW Label", catalog="XW-CAT"),
        ],
    )
    decoy = make_recording(
        "rec-decoy",
        title="Totally Unrelated Track",
        artist="Nobody Else",
        artist_id="artist-nobody-else",
        isrc="USZZZ0000002",
        releases=[make_release("rel-decoy", title="Decoy Album", country="XW", date="1999-01-01", rg_id="rg-decoy", label="Decoy Label", catalog="DEC-1")],
    )
    tags = [{"name": "synthpop", "count": 9}, {"name": "dream pop", "count": 4}]
    client, session, clock = make_client(responses=[search_ok(other, selected, decoy), rg_ok(*tags)])

    result = client.enrich(source())

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.label == "XW Label"
    assert result.catalog_number == "XW-CAT"
    assert result.isrc == "USABC1234567"
    assert result.artist_ids == ("artist-m83",)
    assert result.genres == ("synthpop", "dream pop")
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-selected"]
    assert all("rg-other" not in call["url"] and "rg-decoy" not in call["url"] and "rg-leftover" not in call["url"] for call in session.calls)
    assert clock.sleeps == [1.0]


def test_real_domain_recording_genres_win_and_skip_rg_lookup():
    recording = full_candidate(tags=[("synthpop", 7), ("pop", 2)])
    client, session, _ = make_client(responses=[search_ok(recording)])

    result = client.enrich(source())

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.genres == ("synthpop", "pop")
    # Only the search: recording genres exist, so no RG lookup is made.
    assert [call["url"] for call in session.calls] == [SEARCH_URL]


def test_real_domain_source_genres_win_and_skip_rg_lookup():
    recording = full_candidate()  # recording has no genres
    client, session, _ = make_client(responses=[search_ok(recording)])

    result = client.enrich(source(genres=("Rock", "Indie")))

    assert result is not None
    assert result.release_id == "rel-xw"
    assert result.genres == ()  # nothing fetched from the release group
    assert [call["url"] for call in session.calls] == [SEARCH_URL]


def test_real_domain_rg_failure_keeps_recording_and_release_fields():
    logger = ListLogger()
    client, session, clock = make_client(
        responses=[search_ok(full_candidate()), FakeResponse(503, {"error": "unavailable"})],
        logger=logger,
    )

    result = client.enrich(source())

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.artist_ids == ("artist-m83",)
    assert result.isrc == "USABC1234567"
    assert result.label == "XW Label"
    assert result.catalog_number == "XW-CAT"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.date == "2011-10-17"
    assert result.genres == ()
    assert result.release_aligned is True
    assert result.confidence == 100.0
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-xw"]
    assert clock.sleeps == [1.0]
    assert any("release-group" in warning for warning in logger.warnings)


def test_real_domain_album_query_matches_and_stays_aligned():
    client, session, _ = make_client(
        responses=[search_ok(full_candidate()), rg_ok({"name": "synthpop", "count": 9})]
    )

    result = client.enrich(source(album="Hurry Up, We're Dreaming"))

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.release_aligned is True
    assert result.genres == ("synthpop",)
    assert session.calls[0]["params"]["query"] == (
        "recording:\"Midnight City\" AND artist:\"M83\" AND release:\"Hurry Up, We're Dreaming\""
    )
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-xw"]


def test_real_domain_album_mismatch_is_rejected_before_any_rg_lookup():
    wrong_album = make_recording(
        "rec-alt",
        releases=[make_release("rel-alt", title="Totally Different Album", country="XW", date="2019-01-01", rg_id="rg-alt", label="Alt Label", catalog="ALT-1")],
    )
    logger = ListLogger()
    client, session, clock = make_client(responses=[search_ok(wrong_album)], logger=logger)

    assert client.enrich(source(album="Hurry Up, We're Dreaming")) is None

    assert [call["url"] for call in session.calls] == [SEARCH_URL]
    assert clock.sleeps == []


def test_real_domain_no_releases_emits_no_release_fields_and_no_rg_lookup():
    recording = make_recording("rec-norelease", releases=None)
    client, session, _ = make_client(responses=[search_ok(recording)])

    result = client.enrich(source(album="Hurry Up, We're Dreaming"))

    assert result is not None
    assert result.recording_id == "rec-norelease"
    assert result.artist_ids == ("artist-m83",)
    assert result.isrc == "USABC1234567"
    # No selected release -> no release-derived fields and no RG fallback.
    assert result.release_id == ""
    assert result.album == ""
    assert result.date == ""
    assert result.label == ""
    assert result.catalog_number == ""
    assert result.release_aligned is False
    assert result.genres == ()
    assert [call["url"] for call in session.calls] == [SEARCH_URL]


def test_real_domain_unrelated_candidates_return_none_without_rg_lookup():
    unrelated = make_recording(
        "rec-other",
        title="Completely Different Song",
        artist="Nobody",
        artist_id="artist-nobody",
        isrc="USZZZ0000001",
        releases=[make_release("rel-other", title="Other Album", country="US", date="2001-01-01", rg_id="rg-other")],
    )
    logger = ListLogger()
    client, session, clock = make_client(responses=[search_ok(unrelated)], logger=logger)

    assert client.enrich(source()) is None

    assert [call["url"] for call in session.calls] == [SEARCH_URL]
    assert clock.sleeps == []


def test_real_domain_empty_search_returns_none_without_rg_lookup():
    client, session, clock = make_client(responses=[search_ok()])

    assert client.enrich(source()) is None

    assert [call["url"] for call in session.calls] == [SEARCH_URL]
    assert clock.sleeps == []


def test_real_domain_threshold_setting_changes_acceptance():
    # Exact title/artist but a poor MB relevance score -> confidence 63.41.
    low_relevance = make_recording("rec-low", score=40, releases=None)

    client, session, _ = make_client(responses=[search_ok(low_relevance)])
    assert client.enrich(source()) is None  # default threshold 82 rejects
    assert [call["url"] for call in session.calls] == [SEARCH_URL]

    client, session, _ = make_client(responses=[search_ok(low_relevance)], match_threshold=60.0)
    result = client.enrich(source())
    assert result is not None
    assert result.recording_id == "rec-low"
    assert result.confidence == pytest.approx(63.41)
    assert result.release_id == "" and result.release_aligned is False
    assert result.genres == ()
    assert [call["url"] for call in session.calls] == [SEARCH_URL]

    client, session, _ = make_client(responses=[search_ok(low_relevance)], match_threshold=70.0)
    assert client.enrich(source()) is None


def test_real_domain_title_only_scoring_with_fallback_artist():
    client, session, _ = make_client(
        responses=[search_ok(full_candidate()), rg_ok({"name": "synthpop", "count": 9})]
    )

    result = client.enrich(source(artists=(UNKNOWN_ARTIST,)))

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.genres == ("synthpop",)
    # The fallback artist must not appear in the Lucene query.
    assert session.calls[0]["params"]["query"] == 'recording:"Midnight City"'
    assert [call["url"] for call in session.calls] == [SEARCH_URL, f"{RG_BASE}/rg-xw"]


def test_real_domain_consecutive_enrichments_do_not_leak_state():
    first_rec = full_candidate(tags=[("synthpop", 5)])
    second_rec = make_recording(
        "rec-second",
        title="Another Song",
        artist="Other Artist",
        artist_id="artist-other",
        isrc="USZZZ0000001",
        tags=[("jazz", 3)],
        releases=[
            make_release("rel-second", title="Second Album", country="XW", date="2020-01-01", rg_id="rg-second", label="Second Label", catalog="SEC-1")
        ],
    )
    client, session, clock = make_client(responses=[search_ok(first_rec), search_ok(second_rec)])

    first = client.enrich(source())
    second = client.enrich(source(title="Another Song", artists=("Other Artist",)))

    assert first is not None and second is not None
    assert first.recording_id == "rec-selected"
    assert first.release_id == "rel-xw"
    assert first.label == "XW Label"
    assert first.genres == ("synthpop",)

    assert second.recording_id == "rec-second"
    assert second.release_id == "rel-second"
    assert second.album == "Second Album"
    assert second.date == "2020-01-01"
    assert second.label == "Second Label"
    assert second.catalog_number == "SEC-1"
    assert second.isrc == "USZZZ0000001"
    assert second.artist_ids == ("artist-other",)
    assert second.genres == ("jazz",)

    # Both recordings carried genres -> two searches only, spaced by the limiter.
    assert [call["url"] for call in session.calls] == [SEARCH_URL, SEARCH_URL]
    assert [call["start"] for call in session.calls] == [100.0, 101.0]
    assert clock.sleeps == [1.0]


# ===========================================================================
# 10. Request identity (User-Agent / contact / timeout)
# ===========================================================================


def test_user_agent_contains_version_and_configured_contact_on_every_request():
    clock = FakeClock(100.0)
    client, session, _ = make_client(
        responses=[search_ok({"id": "a"}), rg_ok({"name": "pop", "count": 2})],
        clock=clock,
        contact="team@example.org",
    )
    expected = f"ytm-sync/{__version__} ( team@example.org )"

    client.search_recordings('recording:"x"')
    client.get_release_group_tags("rg-1")

    assert expected == f"ytm-sync/{__version__} ( team@example.org )"
    assert [call["headers"]["User-Agent"] for call in session.calls] == [expected, expected]
    assert all("team@example.org" in call["headers"]["User-Agent"] for call in session.calls)


def test_timeout_setting_is_used_for_both_query_types():
    client, session, _ = make_client(
        responses=[search_ok({"id": "a"}), rg_ok({"name": "pop", "count": 2})],
        timeout=12.25,
    )

    client.search_recordings('recording:"x"')
    client.get_release_group_tags("rg-1")

    assert [call["timeout"] for call in session.calls] == [12.25, 12.25]


def test_default_requests_get_is_used_when_no_session_is_injected(monkeypatch):
    # Team convention: with session=None the module-level requests.get is
    # called, so tests can monkeypatch it instead of injecting a fake session.
    calls: list[tuple[str, dict]] = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/recording"):
            return FakeResponse(200, {"recordings": [full_candidate()]})
        return rg_ok({"name": "synthpop", "count": 9}, {"name": "rock", "count": 5})

    monkeypatch.setattr(mb_mod.requests, "get", fake_get)
    client = MusicBrainzClient(settings(rate_limit_seconds=0.0))

    result = client.enrich(source())

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.genres == ("synthpop", "rock")
    assert [url for url, _kwargs in calls] == [SEARCH_URL, f"{RG_BASE}/rg-xw"]
    search_kwargs = calls[0][1]
    assert search_kwargs["timeout"] == 3.5
    assert search_kwargs["headers"]["User-Agent"] == UA
    assert search_kwargs["params"] == {
        "query": 'recording:"Midnight City" AND artist:"M83"',
        "fmt": "json",
        "limit": 10,
    }
    assert calls[1][1]["params"] == {"inc": "tags", "fmt": "json"}
    assert calls[1][1]["headers"]["User-Agent"] == UA


def test_module_exports_and_error_type():
    assert issubclass(MusicBrainzError, RuntimeError)
    assert MUSICBRAINZ_BASE_URL == "https://musicbrainz.org/ws/2"
    assert MusicBrainzClient.__module__ == "ytm_sync.adapters.musicbrainz"


# ===========================================================================
# 11. Real requests.get against a local HTTP server (no external network)
# ===========================================================================


@pytest.fixture
def local_mb_server():
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            seen.append(
                {
                    "path": parsed.path,
                    "query": {key: values[-1] for key, values in query.items()},
                    "user_agent": self.headers.get("User-Agent"),
                    "accept": self.headers.get("Accept"),
                }
            )
            if parsed.path == "/ws/2/recording":
                payload: dict[str, Any] = {"recordings": [full_candidate()]}
                status = 200
            elif parsed.path == "/ws/2/release-group/rg-xw":
                payload = {
                    "release-group": {
                        "id": "rg-xw",
                        "tag-list": [{"name": "synthpop", "count": 9}, {"name": "dream pop", "count": 4}],
                    }
                }
                status = 200
            else:
                payload = {"error": "not found"}
                status = 404
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002 - silence test server
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(base_url=f"http://127.0.0.1:{server.server_address[1]}/ws/2", seen=seen)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_requests_session_enrichment_against_local_http_server(monkeypatch, local_mb_server):
    # No injected session/clock/sleep: the default real requests.get, real
    # monotonic clock and real time.sleep drive the shared rate limiter.  Only
    # the base URL is redirected to the local test server (no external network).
    monkeypatch.setattr(mb_mod, "MUSICBRAINZ_BASE_URL", local_mb_server.base_url)
    client = MusicBrainzClient(settings(rate_limit_seconds=0.2, contact="team@example.org"))

    started = time.monotonic()
    result = client.enrich(source())
    elapsed = time.monotonic() - started

    assert result is not None
    assert result.recording_id == "rec-selected"
    assert result.release_id == "rel-xw"
    assert result.album == "Hurry Up, We're Dreaming"
    assert result.genres == ("synthpop", "dream pop")
    assert result.release_aligned is True

    assert [entry["path"] for entry in local_mb_server.seen] == [
        "/ws/2/recording",
        "/ws/2/release-group/rg-xw",
    ]
    search, rg_lookup = local_mb_server.seen
    assert search["query"] == {"query": 'recording:"Midnight City" AND artist:"M83"', "fmt": "json", "limit": "10"}
    assert rg_lookup["query"] == {"inc": "tags", "fmt": "json"}
    expected_ua = f"ytm-sync/{__version__} ( team@example.org )"
    assert [entry["user_agent"] for entry in local_mb_server.seen] == [expected_ua, expected_ua]
    assert [entry["accept"] for entry in local_mb_server.seen] == ["application/json", "application/json"]
    # The real limiter waited between the search and the RG lookup.
    assert elapsed >= 0.15
