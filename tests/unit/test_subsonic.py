"""Tests for the Navidrome/Subsonic adapter.

Two test transports are used, neither of which contacts a real service:

* a local stdlib ``ThreadingHTTPServer`` bound to an ephemeral 127.0.0.1 port
  (real ``requests`` serialization, real HTTP status / JSON handling);
* a recording fake session for transport failures and timeout inspection.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from ytm_sync.adapters.subsonic import SubsonicClient, SubsonicEntry, SubsonicError, SubsonicPlaylist
from ytm_sync.config import NavidromeSettings
from ytm_sync.errors import ConfigError, ReadOnlyViolation

USER = "ytm-user"
PASSWORD = "navi-P@ssw0rd-very-secret"
SALT = "salt-9f3a2b"
TOKEN = hashlib.md5((PASSWORD + SALT).encode("utf-8")).hexdigest()
VER = "1.16.1"
CLIENT = "ytm-sync-test"
SECRETS = (PASSWORD, SALT, TOKEN)


# ---------------------------------------------------------------------------
# Local HTTP stub
# ---------------------------------------------------------------------------


class StubServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responder = None
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.port = 0

    def dispatch(self, req: dict[str, Any]):
        if self.responder is None:
            return 200, {"subsonic-response": {"status": "ok", "version": VER}}
        return self.responder(req)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture
def stub():
    s = StubServer()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib naming
            parsed = urlsplit(self.path)
            req = {
                "method": "GET",
                "path": parsed.path,
                "query": parse_qs(parsed.query, keep_blank_values=True),
                "raw_query": parsed.query,
            }
            s.requests.append(req)
            try:
                status, payload = s.dispatch(req)
            except Exception as exc:  # pragma: no cover - defensive
                status, payload = 500, json.dumps({"stub_error": repr(exc)})
            if isinstance(payload, (bytes, bytearray)):
                body = bytes(payload)
            elif isinstance(payload, str):
                body = payload.encode("utf-8")
            else:
                body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # silence test output
            pass

    s.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.port = s.server.server_address[1]
    s.thread = threading.Thread(target=s.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    s.thread.start()
    try:
        yield s
    finally:
        s.server.shutdown()
        s.server.server_close()
        s.thread.join(timeout=5)
        assert not s.thread.is_alive()


def make_settings(stub: StubServer | None = None, **overrides: Any) -> NavidromeSettings:
    url = overrides.pop("url", f"{stub.base_url}/" if stub is not None else "http://127.0.0.1:9")
    return NavidromeSettings(
        url=url,
        user=overrides.pop("user", USER),
        password=overrides.pop("password", PASSWORD),
        salt=overrides.pop("salt", SALT),
        api_version=overrides.pop("api_version", VER),
        client=overrides.pop("client", CLIENT),
        timeout=overrides.pop("timeout", 5.0),
    )


def ok(**fields: Any) -> dict:
    return {"subsonic-response": {"status": "ok", "version": VER, **fields}}


def failed(code: Any, message: str, status: str = "failed") -> dict:
    error: dict[str, Any] = {"message": message}
    if code is not None:
        error["code"] = code
    return {"subsonic-response": {"status": status, "version": VER, "error": error}}


def assert_auth(query: dict[str, list[str]], **overrides: str) -> None:
    expected = {
        "u": overrides.get("u", USER),
        "t": overrides.get("t", TOKEN),
        "s": overrides.get("s", SALT),
        "v": overrides.get("v", VER),
        "c": overrides.get("c", CLIENT),
        "f": "json",
    }
    for key, value in expected.items():
        assert query[key] == [value], f"auth param {key!r} mismatch: {query.get(key)!r}"
    # The token must be the md5 hex of password+salt, never the raw password.
    assert query["t"] == [hashlib.md5((PASSWORD + SALT).encode("utf-8")).hexdigest()]
    assert PASSWORD not in query["t"][0]


def assert_no_secrets(text: str, *, stub: StubServer | None = None) -> None:
    for secret in SECRETS:
        assert secret not in text, f"secret leaked into message: {text!r}"
    for query_marker in (f"u={USER}", f"t={TOKEN}", f"s={SALT}", "&f=json", "f=json"):
        assert query_marker not in text, f"query data leaked into message: {text!r}"
    assert "rest/" not in text, f"URL path leaked into message: {text!r}"
    assert "http://" not in text
    assert "https://" not in text
    if stub is not None:
        assert "127.0.0.1" not in text
        assert str(stub.port) not in text


# Real-shaped Navidrome entries: note there is no playlistEntryId and no songId.
def navidrome_entry(song_id: str, path: str, title: str = "", artist: str = "Artist", album: str = "Album") -> dict:
    return {
        "id": song_id,
        "parent": "album-1",
        "isDir": False,
        "title": title or f"Title {song_id}",
        "album": album,
        "artist": artist,
        "track": 1,
        "year": 2020,
        "genre": "Pop",
        "coverArt": "al-1",
        "size": 1234567,
        "contentType": "audio/opus",
        "suffix": "opus",
        "duration": 123,
        "bitRate": 128,
        "path": path,
        "playCount": 0,
        "discNumber": 1,
        "created": "2026-01-01T00:00:00Z",
        "albumId": "album-1",
        "artistId": "artist-1",
        "type": "music",
        "mediaType": "song",
        "isVideo": False,
    }


# ---------------------------------------------------------------------------
# Fakes for transport-level tests
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code: Any = 200, payload: Any = None, json_error: BaseException | None = None) -> None:
        self.status_code = status_code
        self.payload = payload
        self.json_error = json_error
        self.text = "fake body that must not be logged"

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeSession:
    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.response = response if response is not None else FakeResponse(200, ok())
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response


# ===========================================================================
# Token authentication and request shape
# ===========================================================================


def test_get_playlists_uses_md5_token_auth_and_rest_path(stub):
    stub.responder = lambda req: (
        200,
        ok(
            playlists={
                "playlist": [
                    {"id": "pl-1", "name": "spoticheck", "songCount": 2, "owner": USER, "public": False},
                    {"id": "pl-2", "name": "del", "songCount": 0, "owner": USER, "public": False},
                ]
            }
        ),
    )
    client = SubsonicClient(make_settings(stub))

    playlists = client.get_playlists()

    assert len(stub.requests) == 1
    req = stub.requests[0]
    assert req["method"] == "GET"
    assert req["path"] == "/rest/getPlaylists"
    assert_auth(req["query"])
    assert set(req["query"]) == {"u", "t", "s", "v", "c", "f"}
    assert playlists == [
        SubsonicPlaylist(id="pl-1", name="spoticheck", song_count=2, entries=()),
        SubsonicPlaylist(id="pl-2", name="del", song_count=0, entries=()),
    ]


def test_token_is_lowercase_md5_hex_of_password_plus_salt():
    client = SubsonicClient(make_settings(salt="1717000000", password="hunter2"))
    params = client._auth_params()
    assert params["t"] == hashlib.md5(b"hunter21717000000").hexdigest()
    assert len(params["t"]) == 32
    assert params["t"] == params["t"].lower()
    assert params["s"] == "1717000000"
    assert params["f"] == "json"
    assert "hunter2" not in params["t"]


def test_custom_api_version_and_client_are_sent(stub):
    stub.responder = lambda req: (200, ok(playlists={}))
    settings = make_settings(stub, api_version="1.15.0", client="custom-client")
    assert SubsonicClient(settings).get_playlists() == []
    assert_auth(stub.requests[0]["query"], v="1.15.0", c="custom-client")


def test_base_url_with_subpath_and_trailing_slash_is_normalised(stub):
    stub.responder = lambda req: (200, ok(playlists={}))
    settings = make_settings(stub, url=f"{stub.base_url}/navidrome/")
    assert SubsonicClient(settings).get_playlists() == []
    assert stub.requests[0]["path"] == "/navidrome/rest/getPlaylists"

    settings_no_slash = make_settings(stub, url=f"{stub.base_url}/navidrome")
    assert SubsonicClient(settings_no_slash).get_playlists() == []
    assert stub.requests[1]["path"] == "/navidrome/rest/getPlaylists"


def test_default_transport_uses_requests_get_with_timeout(monkeypatch):
    calls: list[dict[str, Any]] = []

    def fake_get(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(200, ok(playlists={"playlist": [{"id": "p", "name": "n", "songCount": 0}]}))

    monkeypatch.setattr("ytm_sync.adapters.subsonic.requests.get", fake_get)
    settings = make_settings(url="http://navi.local:4533", timeout=3.25)

    playlists = SubsonicClient(settings).get_playlists()

    assert [p.id for p in playlists] == ["p"]
    assert len(calls) == 1
    assert calls[0]["url"] == "http://navi.local:4533/rest/getPlaylists"
    assert calls[0]["timeout"] == 3.25
    assert calls[0]["params"]["u"] == USER
    assert calls[0]["params"]["t"] == TOKEN
    assert calls[0]["params"]["s"] == SALT
    assert calls[0]["params"]["v"] == VER
    assert calls[0]["params"]["c"] == CLIENT
    assert calls[0]["params"]["f"] == "json"


def test_injected_session_receives_timeout_and_params_without_calling_requests(monkeypatch):
    def forbidden(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("module-level requests helper must not be used with an injected session")

    monkeypatch.setattr("ytm_sync.adapters.subsonic.requests.get", forbidden)
    session = FakeSession(response=FakeResponse(200, ok(playlists={"playlist": []})))
    settings = make_settings(url="http://navi.local:4533/", timeout=7.5)

    assert SubsonicClient(settings, session=session).get_playlists() == []

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "http://navi.local:4533/rest/getPlaylists"
    assert call["timeout"] == 7.5
    assert call["params"]["t"] == TOKEN
    assert call["params"]["f"] == "json"


def test_get_playlist_sends_id_and_auth_params(stub):
    entry = navidrome_entry("song-1", "Artist/Album/Artist - Song.opus")
    stub.responder = lambda req: (
        200,
        ok(playlist={"id": "pl-1", "name": "del", "songCount": 1, "entry": [entry]}),
    )
    playlist = SubsonicClient(make_settings(stub)).get_playlist("pl-1")

    req = stub.requests[0]
    assert req["path"] == "/rest/getPlaylist"
    assert_auth(req["query"])
    assert req["query"]["id"] == ["pl-1"]
    assert playlist.id == "pl-1"


def test_get_playlist_encodes_unusual_playlist_id(stub):
    stub.responder = lambda req: (200, ok(playlist={"id": "id with & chars/ü", "name": "x", "entry": []}))
    client = SubsonicClient(make_settings(stub))

    playlist = client.get_playlist("id with & chars/ü")

    assert stub.requests[0]["query"]["id"] == ["id with & chars/ü"]
    assert playlist.id == "id with & chars/ü"


# ===========================================================================
# get_playlists parsing
# ===========================================================================


def test_get_playlists_empty_shapes(stub):
    client = SubsonicClient(make_settings(stub))
    stub.responder = lambda req: (200, ok(playlists={}))
    assert client.get_playlists() == []
    stub.responder = lambda req: (200, ok(playlists={"playlist": []}))
    assert client.get_playlists() == []
    stub.responder = lambda req: (200, ok(playlists=None))
    assert client.get_playlists() == []
    stub.responder = lambda req: (200, ok())
    assert client.get_playlists() == []
    stub.responder = lambda req: (200, ok(playlists={"playlist": None}))
    assert client.get_playlists() == []


def test_get_playlists_accepts_single_playlist_object(stub):
    stub.responder = lambda req: (200, ok(playlists={"playlist": {"id": "only", "name": "Only", "songCount": 4}}))
    playlists = SubsonicClient(make_settings(stub)).get_playlists()
    assert playlists == [SubsonicPlaylist(id="only", name="Only", song_count=4)]


def test_get_playlists_tolerates_missing_name_and_song_count(stub):
    stub.responder = lambda req: (200, ok(playlists={"playlist": [{"id": "p1"}, {"id": 42, "songCount": "3"}]}))
    playlists = SubsonicClient(make_settings(stub)).get_playlists()
    assert playlists == [
        SubsonicPlaylist(id="p1", name="", song_count=0),
        SubsonicPlaylist(id="42", name="", song_count=3),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        ok(playlists=[]),
        ok(playlists="nope"),
        ok(playlists={"playlist": "nope"}),
        ok(playlists={"playlist": [None]}),
        ok(playlists={"playlist": ["not-a-dict"]}),
        ok(playlists={"playlist": [{"name": "missing-id", "songCount": 1}]}),
        ok(playlists={"playlist": [{"id": "", "name": "blank-id"}]}),
    ],
)
def test_get_playlists_malformed_shapes_raise_subsonic_error(stub, payload):
    stub.responder = lambda req: (200, payload)
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    assert not isinstance(excinfo.value, ReadOnlyViolation)
    assert_no_secrets(str(excinfo.value), stub=stub)


# ===========================================================================
# get_playlist / entry parsing (real-shaped Navidrome entries)
# ===========================================================================


def test_get_playlist_parses_real_shaped_entries_without_playlist_entry_ids(stub):
    raw_entries = [
        navidrome_entry("song-a", "Artist/Album/Artist - Alpha.opus", title="Alpha", artist="Artist", album="Album"),
        navidrome_entry("song-b", "Artist/Album/Artist - Beta.opus", title="Beta", artist="Artist", album="Album"),
        navidrome_entry("song-c", "Other/Other/Other - Gamma.opus", title="Gamma", artist="Other", album="Other"),
    ]
    stub.responder = lambda req: (
        200,
        ok(
            playlist={
                "id": "pl-1",
                "name": "del",
                "comment": "",
                "owner": USER,
                "public": False,
                "songCount": 3,
                "duration": 369,
                "created": "2026-01-01T00:00:00Z",
                "changed": "2026-01-02T00:00:00Z",
                "entry": raw_entries,
            }
        ),
    )

    playlist = SubsonicClient(make_settings(stub)).get_playlist("pl-1")

    assert isinstance(playlist, SubsonicPlaylist)
    assert playlist.id == "pl-1"
    assert playlist.name == "del"
    assert playlist.song_count == 3
    assert len(playlist.entries) == 3
    for index, (entry, raw) in enumerate(zip(playlist.entries, raw_entries)):
        assert isinstance(entry, SubsonicEntry)
        assert entry.index == index
        # Real Navidrome omits these; they must be None, never fabricated.
        assert entry.playlist_entry_id is None
        assert entry.song_id == raw["id"]
        assert entry.path == raw["path"]
        assert entry.title == raw["title"]
        assert entry.artist == raw["artist"]
        assert entry.album == raw["album"]
        assert dict(entry.raw) == raw
    assert [e.song_id for e in playlist.entries] == ["song-a", "song-b", "song-c"]
    assert not hasattr(playlist.entries[0], "playlistEntryId")


def test_get_playlist_parses_optional_playlist_entry_and_song_ids(stub):
    raw_entries = [
        {"id": "song-1", "songId": "song-1-explicit", "playlistEntryId": "pe-42", "path": "a.opus", "title": "A"},
        {"id": "song-2", "playlistEntryId": 7, "path": "b.opus", "title": "B"},
        {"songId": "song-3", "path": "c.opus", "title": "C"},
        {"path": "d.opus"},
    ]
    stub.responder = lambda req: (200, ok(playlist={"id": "pl", "name": "n", "songCount": 4, "entry": raw_entries}))

    entries = SubsonicClient(make_settings(stub)).get_playlist("pl").entries

    assert [e.index for e in entries] == [0, 1, 2, 3]
    assert entries[0].song_id == "song-1-explicit"  # explicit songId wins over id
    assert entries[0].playlist_entry_id == "pe-42"
    assert entries[1].song_id == "song-2"
    assert entries[1].playlist_entry_id == "7"
    assert entries[2].song_id == "song-3"
    assert entries[2].playlist_entry_id is None
    assert entries[3].song_id is None
    assert entries[3].playlist_entry_id is None
    assert entries[3].path == "d.opus"
    assert entries[3].title == ""
    assert entries[3].artist == ""
    assert entries[3].album == ""
    assert dict(entries[3].raw) == {"path": "d.opus"}


def test_get_playlist_handles_absent_or_empty_entry_list(stub):
    client = SubsonicClient(make_settings(stub))
    stub.responder = lambda req: (200, ok(playlist={"id": "p", "name": "empty", "songCount": 0}))
    playlist = client.get_playlist("p")
    assert playlist.entries == ()
    assert playlist.song_count == 0

    stub.responder = lambda req: (200, ok(playlist={"id": "p", "name": "empty", "entry": None, "songCount": 0}))
    assert client.get_playlist("p").entries == ()

    stub.responder = lambda req: (200, ok(playlist={"id": "p", "name": "empty", "entry": []}))
    playlist = client.get_playlist("p")
    assert playlist.entries == ()
    assert playlist.song_count == 0  # absent songCount falls back to len(entries)


def test_get_playlist_accepts_single_entry_object(stub):
    raw = navidrome_entry("only", "Artist/Album/Only.opus")
    stub.responder = lambda req: (200, ok(playlist={"id": "p", "name": "one", "songCount": 1, "entry": raw}))
    playlist = SubsonicClient(make_settings(stub)).get_playlist("p")
    assert len(playlist.entries) == 1
    assert playlist.entries[0].index == 0
    assert playlist.entries[0].song_id == "only"


def test_get_playlist_falls_back_to_requested_id_and_song_count_to_entry_count(stub):
    stub.responder = lambda req: (
        200,
        ok(playlist={"name": "", "entry": [navidrome_entry("s1", "a"), navidrome_entry("s2", "b")]}),
    )
    playlist = SubsonicClient(make_settings(stub)).get_playlist("requested-id")
    assert playlist.id == "requested-id"
    assert playlist.name == ""
    assert playlist.song_count == 2


def test_get_playlist_song_count_string_is_coerced(stub):
    stub.responder = lambda req: (200, ok(playlist={"id": "p", "name": "n", "songCount": "5", "entry": []}))
    assert SubsonicClient(make_settings(stub)).get_playlist("p").song_count == 5


@pytest.mark.parametrize(
    "payload",
    [
        ok(),  # no playlist object
        ok(playlist=None),
        ok(playlist=[]),
        ok(playlist="nope"),
        ok(playlist={"id": "p", "entry": "nope"}),
        ok(playlist={"id": "p", "entry": ["not-a-dict"]}),
        ok(playlist={"id": "p", "entry": [navidrome_entry("s1", "a"), None]}),
        ok(playlist={"id": "p", "entry": [navidrome_entry("s1", "a"), "oops", navidrome_entry("s2", "b")]}),
    ],
)
def test_get_playlist_malformed_shapes_raise_subsonic_error(stub, payload):
    stub.responder = lambda req: (200, payload)
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlist("p")
    assert_no_secrets(str(excinfo.value), stub=stub)


def test_malformed_entry_is_rejected_not_skipped_so_indices_stay_aligned(stub):
    # If a malformed slot were silently dropped, the following entry would get
    # index 1 instead of its server occurrence index 2 and removals would hit
    # the wrong track.
    payload = ok(
        playlist={
            "id": "p",
            "name": "n",
            "entry": [navidrome_entry("s0", "a"), None, navidrome_entry("s2", "c")],
        }
    )
    stub.responder = lambda req: (200, payload)
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlist("p")
    assert "index 1" in str(excinfo.value)


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123, b"p"])
def test_get_playlist_rejects_empty_playlist_id_without_request(stub, bad_id):
    with pytest.raises(ValueError):
        SubsonicClient(make_settings(stub)).get_playlist(bad_id)  # type: ignore[arg-type]
    assert stub.requests == []


# ===========================================================================
# API error envelope, HTTP errors, malformed JSON
# ===========================================================================


def test_api_error_envelope_raises_with_code_and_message(stub):
    stub.responder = lambda req: (200, failed(70, "Requested data was not found"))
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlist("missing-id")

    exc = excinfo.value
    message = str(exc)
    assert exc.code == 70
    assert "Subsonic API error during getPlaylist" in message
    assert "code 70" in message
    assert "Requested data was not found" in message
    assert "failed" in message
    assert_no_secrets(message, stub=stub)


def test_api_error_message_is_redacted_even_if_server_echoes_credentials(stub):
    echoed = f"denied: user={USER} password={PASSWORD} salt={SALT} token={TOKEN}"
    stub.responder = lambda req: (200, failed(50, echoed))
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    message = str(excinfo.value)
    assert "Subsonic API error during getPlaylists" in message
    assert "code 50" in message
    assert "denied: user=" + USER in message
    for secret in SECRETS:
        assert secret not in message
    assert "***" in message


def test_api_error_without_error_object_mentions_failed_status(stub):
    stub.responder = lambda req: (200, {"subsonic-response": {"status": "failed", "version": VER}})
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    message = str(excinfo.value)
    assert excinfo.value.code is None
    assert "failed" in message
    assert "Subsonic API error" in message


def test_non_ok_status_even_without_failed_word_is_an_error(stub):
    for status in ("failed", "error", "OK", "ok ", None):
        stub.responder = lambda req, status=status: (200, {"subsonic-response": {"status": status, "version": VER}})
        with pytest.raises(SubsonicError):
            SubsonicClient(make_settings(stub)).get_playlists()


@pytest.mark.parametrize("http_status", [201, 204, 301, 400, 401, 403, 404, 429, 500, 502, 503])
def test_non_200_http_status_is_an_error_even_with_ok_body(stub, http_status):
    # A success envelope in an error response must never be treated as success.
    stub.responder = lambda req: (http_status, ok(playlists={"playlist": [{"id": "p", "name": "n", "songCount": 0}]}))
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    message = str(excinfo.value)
    assert "getPlaylists" in message
    assert str(http_status) in message
    assert "HTTP status" in message
    assert_no_secrets(message, stub=stub)


@pytest.mark.parametrize("body", ["<html>not json</html>", "{broken", "", "null", "[]", '"ok"', "42"])
def test_malformed_json_or_non_object_payload_is_an_error(stub, body):
    stub.responder = lambda req: (200, body)
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    message = str(excinfo.value)
    assert "getPlaylists" in message
    assert "<html>" not in message
    assert "broken" not in message
    assert_no_secrets(message, stub=stub)


@pytest.mark.parametrize(
    "payload",
    [
        {"foo": "bar"},
        {"subsonic-response": None},
        {"subsonic-response": []},
        {"subsonic-response": "ok"},
    ],
)
def test_bad_or_missing_envelope_is_an_error(stub, payload):
    stub.responder = lambda req: (200, payload)
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).get_playlists()
    message = str(excinfo.value)
    assert "getPlaylists" in message
    assert_no_secrets(message, stub=stub)


# ===========================================================================
# Removal: identity-safe index handling against a stateful stub
# ===========================================================================


def make_stateful(stub: StubServer, song_ids: list[str], playlist_id: str = "pl-1") -> dict:
    state: dict[str, Any] = {
        "playlist_id": playlist_id,
        "entries": [{"id": sid, "path": f"Artist/Album/{sid}.opus", "title": sid} for sid in song_ids],
        "updates": [],
    }

    def responder(req: dict[str, Any]):
        path = req["path"]
        query = req["query"]
        if path.endswith("/rest/getPlaylists"):
            return 200, ok(
                playlists={
                    "playlist": [
                        {
                            "id": state["playlist_id"],
                            "name": "del",
                            "songCount": len(state["entries"]),
                        }
                    ]
                }
            )
        if path.endswith("/rest/getPlaylist"):
            if query.get("id") != [state["playlist_id"]]:
                return 200, failed(70, "Playlist not found")
            return 200, ok(
                playlist={
                    "id": state["playlist_id"],
                    "name": "del",
                    "songCount": len(state["entries"]),
                    "entry": [dict(entry) for entry in state["entries"]],
                }
            )
        if path.endswith("/rest/updatePlaylist"):
            if query.get("playlistId") != [state["playlist_id"]]:
                return 200, failed(70, "Playlist not found")
            raw_indices = query.get("songIndexToRemove", [])
            try:
                indices = sorted({int(value) for value in raw_indices}, reverse=True)
            except ValueError:
                return 200, failed(0, "invalid index")
            for index in indices:
                if not 0 <= index < len(state["entries"]):
                    return 200, failed(0, f"index {index} out of range")
                state["updates"].append(state["entries"][index]["id"])
                del state["entries"][index]
            return 200, ok()
        return 404, failed(0, "unknown endpoint")

    state["responder"] = responder
    stub.responder = responder
    return state


def test_remove_entry_sends_single_song_index_and_updates_state(stub):
    state = make_stateful(stub, ["s0", "s1", "s2", "s3"])
    client = SubsonicClient(make_settings(stub))

    assert client.remove_entry("pl-1", 2) is None

    update_reqs = [r for r in stub.requests if r["path"] == "/rest/updatePlaylist"]
    assert len(update_reqs) == 1
    query = update_reqs[0]["query"]
    assert_auth(query)
    assert query["playlistId"] == ["pl-1"]
    assert query["songIndexToRemove"] == ["2"]
    assert "id" not in query
    assert state["updates"] == ["s2"]
    assert [e["id"] for e in state["entries"]] == ["s0", "s1", "s3"]

    fresh = client.get_playlist("pl-1")
    assert [entry.song_id for entry in fresh.entries] == ["s0", "s1", "s3"]
    assert [entry.index for entry in fresh.entries] == [0, 1, 2]


def test_remove_indices_sends_repeated_params_in_given_order(stub):
    state = make_stateful(stub, ["s0", "s1", "s2", "s23", "s4", "s5"])
    client = SubsonicClient(make_settings(stub))

    snapshot = client.get_playlist("pl-1")
    targets = [e for e in snapshot.entries if e.song_id in {"s1", "s23", "s4"}]
    descending = sorted((e.index for e in targets), reverse=True)
    assert descending == [4, 3, 1]

    client.remove_indices("pl-1", descending)

    update_reqs = [r for r in stub.requests if r["path"] == "/rest/updatePlaylist"]
    assert len(update_reqs) == 1
    query = update_reqs[0]["query"]
    assert_auth(query)
    assert query["playlistId"] == ["pl-1"]
    # Repeated query parameters preserve order.
    assert query["songIndexToRemove"] == ["4", "3", "1"]
    assert update_reqs[0]["raw_query"].count("songIndexToRemove=") == 3
    # Exactly the intended identities were removed; the duplicate-looking title
    # prefix ("s2" vs "s23") was not confused.
    assert state["updates"] == ["s4", "s23", "s1"]
    assert [e["id"] for e in state["entries"]] == ["s0", "s2", "s5"]


def test_sequential_removal_from_fresh_snapshots_removes_intended_tracks(stub):
    state = make_stateful(stub, ["a", "b", "c", "d"])
    client = SubsonicClient(make_settings(stub))

    # Delete "b" then "d": each removal is computed from a fresh snapshot.
    snapshot = client.get_playlist("pl-1")
    client.remove_entry("pl-1", next(e.index for e in snapshot.entries if e.song_id == "b"))
    snapshot = client.get_playlist("pl-1")
    assert [e.song_id for e in snapshot.entries] == ["a", "c", "d"]
    client.remove_entry("pl-1", next(e.index for e in snapshot.entries if e.song_id == "d"))

    assert [e["id"] for e in state["entries"]] == ["a", "c"]
    update_queries = [r["query"] for r in stub.requests if r["path"] == "/rest/updatePlaylist"]
    assert [q["songIndexToRemove"] for q in update_queries] == [["1"], ["2"]]


def test_remove_indices_empty_sequence_is_a_noop(stub):
    make_stateful(stub, ["a", "b"])
    client = SubsonicClient(make_settings(stub))
    assert client.remove_indices("pl-1", []) is None
    assert client.remove_indices("pl-1", ()) is None
    assert stub.requests == []


def test_update_playlist_api_error_raises_subsonic_error_without_retry(stub):
    state = make_stateful(stub, ["a", "b", "c"])
    state["playlist_id"] = "pl-1"

    def deny(req):
        if req["path"].endswith("/rest/updatePlaylist"):
            return 200, failed(50, f"User is not authorized; token={TOKEN} password={PASSWORD} salt={SALT}")
        return state["responder"](req)

    stub.responder = deny
    client = SubsonicClient(make_settings(stub))

    with pytest.raises(SubsonicError) as excinfo:
        client.remove_entry("pl-1", 1)

    exc = excinfo.value
    message = str(exc)
    assert exc.code == 50
    assert "Subsonic API error during updatePlaylist" in message
    assert "50" in message
    for secret in SECRETS:
        assert secret not in message
    assert "***" in message
    assert_no_secrets(message, stub=stub)
    update_reqs = [r for r in stub.requests if r["path"] == "/rest/updatePlaylist"]
    assert len(update_reqs) == 1  # adapter never retries
    assert [e["id"] for e in state["entries"]] == ["a", "b", "c"]


def test_update_playlist_http_error_raises_subsonic_error(stub):
    make_stateful(stub, ["a", "b"])

    def boom(req):
        if req["path"].endswith("/rest/updatePlaylist"):
            return 503, "service unavailable secret " + PASSWORD
        return 200, ok()

    stub.responder = boom
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).remove_indices("pl-1", [1])
    message = str(excinfo.value)
    assert "updatePlaylist" in message
    assert "503" in message
    assert PASSWORD not in message
    assert_no_secrets(message, stub=stub)


def test_update_playlist_malformed_json_raises_subsonic_error(stub):
    stub.responder = lambda req: (200, "not-json-at-all")
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).remove_entry("pl-1", 0)
    message = str(excinfo.value)
    assert "updatePlaylist" in message
    assert "not-json-at-all" not in message
    assert_no_secrets(message, stub=stub)


def test_update_playlist_failed_envelope_raises_without_error_object(stub):
    stub.responder = lambda req: (200, {"subsonic-response": {"status": "failed", "version": VER}})
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(stub)).remove_entry("pl-1", 0)
    assert excinfo.value.code is None
    assert "updatePlaylist" in str(excinfo.value)


# ===========================================================================
# Read-only mode
# ===========================================================================


def test_read_only_client_allows_reads_but_refuses_mutations(stub):
    state = make_stateful(stub, ["a", "b", "c"])
    client = SubsonicClient(make_settings(stub), read_only=True)
    assert client.read_only is True

    # Reads are allowed in read-only mode (needed for inventory / audit).
    playlists = client.get_playlists()
    assert [p.id for p in playlists] == ["pl-1"]
    snapshot = client.get_playlist("pl-1")
    assert [e.song_id for e in snapshot.entries] == ["a", "b", "c"]
    assert all(r["path"].endswith(("/rest/getPlaylists", "/rest/getPlaylist")) for r in stub.requests)

    requests_before = len(stub.requests)
    with pytest.raises(ReadOnlyViolation):
        client.remove_entry("pl-1", 1)
    with pytest.raises(ReadOnlyViolation):
        client.remove_indices("pl-1", [2, 0])
    # Even invalid input must not produce a mutation attempt in read-only mode.
    with pytest.raises(ReadOnlyViolation):
        client.remove_indices("pl-1", [-1, "x"])  # type: ignore[list-item]
    with pytest.raises(ReadOnlyViolation):
        client.remove_entry("", -5)

    assert len(stub.requests) == requests_before
    assert not any(r["path"].endswith("/rest/updatePlaylist") for r in stub.requests)
    assert [e["id"] for e in state["entries"]] == ["a", "b", "c"]


def test_default_client_is_writable(stub):
    make_stateful(stub, ["a"])
    client = SubsonicClient(make_settings(stub))
    assert client.read_only is False
    client.remove_entry("pl-1", 0)
    assert [r["path"] for r in stub.requests] == ["/rest/updatePlaylist"]


# ===========================================================================
# Input validation (no request may be sent for invalid indices)
# ===========================================================================


@pytest.mark.parametrize(
    "bad_indices",
    [
        [-1],
        [1, -2],
        ["0"],
        [1.0],
        [1.5],
        [True],
        [False],
        [None],
        [2, 2],
        [0, 3, 0],
        "12",
        b"12",
        bytearray(b"12"),
        None,
        5,
        {"0": 1},
    ],
)
def test_remove_indices_rejects_invalid_input_without_request(stub, bad_indices):
    make_stateful(stub, ["a", "b", "c", "d"])
    client = SubsonicClient(make_settings(stub))
    with pytest.raises(ValueError):
        client.remove_indices("pl-1", bad_indices)  # type: ignore[arg-type]
    assert stub.requests == []


@pytest.mark.parametrize("bad_index", [-1, "0", 1.0, True, False, None, [1], (1,)])
def test_remove_entry_rejects_invalid_index_without_request(stub, bad_index):
    make_stateful(stub, ["a", "b"])
    client = SubsonicClient(make_settings(stub))
    with pytest.raises(ValueError):
        client.remove_entry("pl-1", bad_index)  # type: ignore[arg-type]
    assert stub.requests == []


@pytest.mark.parametrize("bad_playlist_id", ["", "   ", None, 123, b"pl"])
def test_remove_rejects_invalid_playlist_id_without_request(stub, bad_playlist_id):
    make_stateful(stub, ["a"])
    client = SubsonicClient(make_settings(stub))
    with pytest.raises(ValueError):
        client.remove_entry(bad_playlist_id, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        client.remove_indices(bad_playlist_id, [0])  # type: ignore[arg-type]
    assert stub.requests == []


# ===========================================================================
# Transport errors: generic, secret-free, no request URL/query
# ===========================================================================


def test_connection_error_is_generic_and_does_not_leak_url_or_query():
    leaky = (
        f"HTTPSConnectionPool(host='navi.secret', port=4533): Max retries exceeded with url: "
        f"/rest/getPlaylists?u={USER}&t={TOKEN}&s={SALT}&v={VER}&c={CLIENT}&f=json "
        f"(password {PASSWORD})"
    )
    session = FakeSession(error=requests.ConnectionError(leaky))
    settings = make_settings(url="https://navi.secret:4533", timeout=4.0)

    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(settings, session=session).get_playlists()

    exc = excinfo.value
    message = str(exc)
    assert message == "Navidrome getPlaylists request failed: connection error"
    assert exc.__cause__ is None
    assert exc.__suppress_context__ is True
    assert_no_secrets(message)
    assert "navi.secret" not in message
    assert "4533" not in message
    assert len(session.calls) == 1
    assert session.calls[0]["timeout"] == 4.0


@pytest.mark.parametrize(
    ("error", "expected_reason"),
    [
        (requests.Timeout(f"Read timed out https://navi.secret/rest/getPlaylist?t={TOKEN}"), "timed out"),
        (requests.ConnectTimeout(f"connect timeout t={TOKEN}"), "timed out"),
        (TimeoutError(f"t={TOKEN}"), "timed out"),
        (requests.ConnectionError(f"conn error t={TOKEN}"), "connection error"),
        (ConnectionError(f"conn error t={TOKEN}"), "connection error"),
        (requests.RequestException(f"request error t={TOKEN} s={SALT}"), "request error"),
        (OSError(f"socket error t={TOKEN}"), "OSError"),
        (RuntimeError(f"unexpected {PASSWORD} {TOKEN}"), "RuntimeError"),
    ],
)
def test_transport_failures_are_generic_and_secret_free(error, expected_reason):
    session = FakeSession(error=error)
    settings = make_settings(url="https://navi.secret:4533", timeout=2.0)
    client = SubsonicClient(settings, session=session)

    for call in (lambda: client.get_playlists(), lambda: client.get_playlist("pl-1"), lambda: client.remove_entry("pl-1", 1)):
        with pytest.raises(SubsonicError) as excinfo:
            call()
        message = str(excinfo.value)
        assert "Navidrome" in message and "request failed" in message
        assert expected_reason in message
        assert_no_secrets(message)
        assert "navi.secret" not in message
        assert "unexpected" not in message
        assert "socket error" not in message
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__suppress_context__ is True
    assert len(session.calls) == 3
    # The mutation was attempted exactly once and never retried.
    assert all(call["timeout"] == 2.0 for call in session.calls)


def test_fake_response_json_that_raises_is_malformed_json_error():
    session = FakeSession(response=FakeResponse(200, json_error=ValueError("Expecting value: line 1 column 1 (char 0)")))
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(url="http://navi.local:4533"), session=session).get_playlists()
    message = str(excinfo.value)
    assert message == "Navidrome getPlaylists returned malformed JSON"
    assert "Expecting value" not in message
    assert_no_secrets(message)


def test_missing_status_code_is_an_http_error_not_success():
    class NoStatus:
        status_code = None

        def json(self):  # pragma: no cover - must not be reached
            raise AssertionError("must not parse JSON for a non-200 response")

    session = FakeSession(response=NoStatus())
    with pytest.raises(SubsonicError) as excinfo:
        SubsonicClient(make_settings(url="http://navi.local:4533"), session=session).get_playlists()
    assert "HTTP status None" in str(excinfo.value)


# ===========================================================================
# Configuration guards
# ===========================================================================


def test_incomplete_settings_raise_config_error_before_any_request():
    session = FakeSession(error=AssertionError("must not be called"))
    for settings in (
        NavidromeSettings(),
        NavidromeSettings(url="http://navi.local:4533", user=USER, password=PASSWORD, salt=None),
        NavidromeSettings(url="http://navi.local:4533", user=USER, password=None, salt=SALT),
        NavidromeSettings(url="http://navi.local:4533", user=None, password=PASSWORD, salt=SALT),
    ):
        client = SubsonicClient(settings, session=session)
        with pytest.raises(ConfigError):
            client.get_playlists()
        with pytest.raises(ConfigError):
            client.remove_entry("pl-1", 0)
    assert session.calls == []


def test_invalid_navidrome_url_raises_config_error():
    session = FakeSession(error=AssertionError("must not be called"))
    settings = NavidromeSettings(url="not-a-url", user=USER, password=PASSWORD, salt=SALT)
    with pytest.raises(ConfigError):
        SubsonicClient(settings, session=session).get_playlists()
    assert session.calls == []


def test_config_errors_do_not_contain_secrets():
    settings = NavidromeSettings(url=None, user=USER, password=PASSWORD, salt=SALT)
    with pytest.raises(ConfigError) as excinfo:
        SubsonicClient(settings, session=FakeSession()).get_playlists()
    message = str(excinfo.value)
    for secret in (PASSWORD, SALT, TOKEN):
        assert secret not in message
