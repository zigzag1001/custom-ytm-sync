"""Tests for the yt-dlp adapter.

No test contacts YouTube or any external service.  Flat inspection and
download behaviour is exercised through an injected fake yt-dlp factory.  The
read-only cookie guarantee is additionally verified against the real installed
``yt_dlp.YoutubeDL`` with ``extract_info`` monkeypatched (so yt-dlp performs
its real constructor/cookie-load/close/save cycle without any network I/O).

A live smoke test at the bottom is opt-in only: it is marked ``live`` and
skipped unless ``YTM_RUN_LIVE=1``.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yt_dlp
from yt_dlp.utils import DownloadError, ExtractorError

from ytm_sync.adapters import ytmusic as ytmusic_module
from ytm_sync.adapters.ytmusic import SourceInspectionError, TrackDownloadError, YtMusicAdapter
from ytm_sync.config import YouTubeSettings
from ytm_sync.errors import ReadOnlyViolation
from ytm_sync.models import DownloadedTrack, FailureCategory, ListedEntry, SourceKind, SourceListing

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

VIDEO = "dQw4w9WgXcQ"
OTHER_VIDEO = "aaaaaaaaaaa"
THIRD_VIDEO = "bbbbbbbbbbb"
WATCH_URL = f"https://music.youtube.com/watch?v={VIDEO}"
PLAYLIST_ID = "PLabc1234567890"
ALBUM_ID = "OLAK5uy_album1234567"
PLAYLIST_URL = f"https://music.youtube.com/playlist?list={PLAYLIST_ID}"

PO_TOKEN = "MANUAL_PO_TOKEN_SECRET_7c1d"
COOKIE_VALUE = "SID_SECRET_COOKIE_VALUE_9f3a2b"
HTTPONLY_VALUE = "HSID_SECRET_HTTPONLY_VALUE_5e6f"
COOKIE_TEXT = (
    "# Netscape HTTP Cookie File\n"
    "# custom comment kept only when the file is untouched\n"
    f".youtube.com\tTRUE\t/\tTRUE\t2147483647\tSID\t{COOKIE_VALUE}\n"
    f"#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t2147483647\tHSID\t{HTTPONLY_VALUE}\n"
)
DEFAULT_BGUTIL = "http://bgutil-provider:4416"


class FakeYDL:
    """Minimal context-manager stand-in for ``yt_dlp.YoutubeDL``."""

    def __init__(self, options: dict[str, Any], outcome: Any) -> None:
        self.options = options
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def __enter__(self) -> "FakeYDL":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.closed = True
        return False

    def extract_info(self, url, download=False, **kwargs):
        self.calls.append({"url": url, "download": download, "kwargs": kwargs})
        outcome = self.outcome
        if callable(outcome):
            outcome = outcome(url, download, self.options)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeFactory:
    """Injected ``ydl_factory`` recording every instance and call."""

    def __init__(self, outcome: Any = None) -> None:
        self.outcome = outcome
        self.ydls: list[FakeYDL] = []

    def __call__(self, options):
        ydl = FakeYDL(dict(options), self.outcome)
        self.ydls.append(ydl)
        return ydl

    @property
    def created(self) -> int:
        return len(self.ydls)

    @property
    def options(self) -> dict[str, Any]:
        assert self.ydls, "yt-dlp was never opened"
        return self.ydls[0].options

    @property
    def calls(self) -> list[dict[str, Any]]:
        return [call for ydl in self.ydls for call in ydl.calls]


class RecordingLogger:
    def __init__(self, *, explode: bool = False) -> None:
        self.messages: list[tuple[str, str]] = []
        self.explode = explode

    def _record(self, level: str, message: str) -> None:
        self.messages.append((level, message))
        if self.explode:
            raise RuntimeError("logger exploded")

    def debug(self, message: str) -> None:
        self._record("debug", message)

    def info(self, message: str) -> None:
        self._record("info", message)

    def warning(self, message: str) -> None:
        self._record("warning", message)

    def error(self, message: str) -> None:
        self._record("error", message)

    @property
    def text(self) -> str:
        return "\n".join(message for _, message in self.messages)


def make_settings(*, cookies: Path | None = None, po_token: str | None = None, bgutil_url: Any = DEFAULT_BGUTIL, socket_timeout: float = 30.0) -> YouTubeSettings:
    return YouTubeSettings(cookies=cookies, po_token=po_token, bgutil_url=bgutil_url, socket_timeout=socket_timeout)


def make_adapter(outcome: Any = None, *, read_only: bool = False, logger: Any = None, **settings_kwargs: Any):
    factory = FakeFactory(outcome)
    adapter = YtMusicAdapter(make_settings(**settings_kwargs), read_only=read_only, logger=logger, ydl_factory=factory)
    return adapter, factory


def write_cookie_file(tmp_path: Path, name: str = "cookies.txt") -> Path:
    path = tmp_path / name
    path.write_text(COOKIE_TEXT, encoding="utf-8")
    return path


def flat_playlist_info(entries: Any, *, playlist_id: str = PLAYLIST_ID, title: str = "Road Trip") -> dict[str, Any]:
    info: dict[str, Any] = {"_type": "playlist", "id": playlist_id, "title": title}
    if entries is not _ABSENT:
        info["entries"] = entries
    return info


_ABSENT = object()


def playlist_entry(video_id: str, title: str = "", *, url: str | None = None, availability: Any = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "_type": "url",
        "id": video_id,
        "title": title,
        "url": f"https://music.youtube.com/watch?v={video_id}" if url is None else url,
    }
    if availability is not None:
        entry["availability"] = availability
    return entry


def direct_video_info(video_id: str = VIDEO, *, title: str = "Never Gonna Give You Up", availability: Any = "public", webpage_url: Any = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {"id": video_id, "title": title, "availability": availability}
    if webpage_url is not _ABSENT:
        info["webpage_url"] = webpage_url
    if extra:
        info.update(extra)
    return info


def write_artifacts(
    staging: Path,
    video_id: str = VIDEO,
    *,
    audio_ext: str = "webm",
    thumb_ext: str = "webp",
    audio: bool = True,
    thumb: bool = True,
    info_json: bool = True,
    extra_files: tuple[tuple[str, Any], ...] = (),
) -> dict[str, Path]:
    written: dict[str, Path] = {}
    if audio:
        path = staging / f"{video_id}.{audio_ext}"
        path.write_bytes(b"FAKE-AUDIO-BYTES" * 8)
        written["audio"] = path
    if thumb:
        path = staging / f"{video_id}.{thumb_ext}"
        path.write_bytes(b"FAKE-THUMBNAIL-BYTES")
        written["thumb"] = path
    if info_json:
        path = staging / f"{video_id}.info.json"
        path.write_text(json.dumps({"id": video_id, "title": "Test Track"}), encoding="utf-8")
        written["info_json"] = path
    for name, data in extra_files:
        target = staging / name
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(str(data), encoding="utf-8")
    return written


def download_info(
    video_id: str = VIDEO,
    *,
    artifacts: dict[str, Path] | None = None,
    availability: Any = "public",
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a yt-dlp-shaped successful download info dict.

    Real yt-dlp 2026.12.12 returns top-level ``id``/``title``/``ext`` and puts
    the audio/info-json paths on ``requested_downloads[0]``; top-level
    ``thumbnails[*].filepath`` points at the written thumbnail.
    """

    info: dict[str, Any] = {
        "id": video_id,
        "title": "Test Track",
        "availability": availability,
        "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        "ext": "webm",
    }
    requested: dict[str, Any] = {}
    if artifacts:
        if "audio" in artifacts:
            requested["filepath"] = str(artifacts["audio"])
            requested["_filename"] = str(artifacts["audio"])
        if "info_json" in artifacts:
            requested["infojson_filename"] = str(artifacts["info_json"])
        if "thumb" in artifacts:
            info["thumbnails"] = [{"id": "0", "url": "https://i.ytimg.com/vi/x/maxresdefault.webp", "filepath": str(artifacts["thumb"])}]
    info["requested_downloads"] = [requested]
    if extras:
        info.update(extras)
    return info


def writing_outcome(staging: Path, video_id: str = VIDEO, *, availability: Any = "public", extras: dict[str, Any] | None = None, **artifact_kwargs: Any):
    """Outcome callback that writes artifacts to staging and returns shaped info."""

    def outcome(url, download, options):
        artifacts = write_artifacts(staging, video_id, **artifact_kwargs)
        return download_info(video_id, artifacts=artifacts, availability=availability, extras=extras)

    return outcome


def raising_outcome(error_factory):
    def outcome(url, download, options):
        raise error_factory()

    return outcome


# ===========================================================================
# Flat inspection: playlists and albums
# ===========================================================================


def test_inspect_playlist_url_returns_ordered_entries():
    info = flat_playlist_info(
        [
            playlist_entry(VIDEO, "Song A"),
            playlist_entry(OTHER_VIDEO, "Song B"),
            playlist_entry(THIRD_VIDEO, "Song C", availability="unavailable"),
        ]
    )
    adapter, factory = make_adapter(info)

    listing = adapter.inspect_source(PLAYLIST_URL)

    assert listing == SourceListing(
        kind=SourceKind.PLAYLIST,
        youtube_id=PLAYLIST_ID,
        title="Road Trip",
        url=PLAYLIST_URL,
        entries=(
            ListedEntry(video_id=VIDEO, url=f"https://music.youtube.com/watch?v={VIDEO}", title="Song A", availability=None),
            ListedEntry(video_id=OTHER_VIDEO, url=f"https://music.youtube.com/watch?v={OTHER_VIDEO}", title="Song B", availability=None),
            ListedEntry(video_id=THIRD_VIDEO, url=f"https://music.youtube.com/watch?v={THIRD_VIDEO}", title="Song C", availability="unavailable"),
        ),
    )
    assert factory.created == 1
    assert factory.ydls[0].closed is True
    assert factory.calls == [{"url": PLAYLIST_URL, "download": False, "kwargs": {}}]
    opts = factory.options
    assert opts["extract_flat"] == "in_playlist"
    assert opts["skip_download"] is True
    assert opts["ignoreerrors"] is True
    assert opts["cachedir"] is False
    assert opts["socket_timeout"] == 30.0
    assert "cookiefile" not in opts
    assert "outtmpl" not in opts


def test_inspect_watch_url_with_list_is_a_playlist():
    url = f"https://music.youtube.com/watch?v={VIDEO}&list={PLAYLIST_ID}"
    info = flat_playlist_info([playlist_entry(OTHER_VIDEO, "First"), playlist_entry(THIRD_VIDEO, "Second")])
    adapter, factory = make_adapter(info)

    listing = adapter.inspect_source(url)

    assert listing.kind is SourceKind.PLAYLIST
    assert listing.youtube_id == PLAYLIST_ID
    assert listing.url == url
    assert [e.video_id for e in listing.entries] == [OTHER_VIDEO, THIRD_VIDEO]
    assert factory.calls[0]["url"] == url


def test_inspect_radio_watch_url_with_rd_list_is_a_playlist():
    url = f"https://www.youtube.com/watch?v={VIDEO}&list=RD{VIDEO}"
    info = flat_playlist_info([playlist_entry(VIDEO, "One"), playlist_entry(OTHER_VIDEO, "Two")], playlist_id=f"RD{VIDEO}", title="Mix")
    adapter, _ = make_adapter(info)
    listing = adapter.inspect_source(url)
    assert listing.kind is SourceKind.PLAYLIST
    assert listing.title == "Mix"
    assert len(listing.entries) == 2


@pytest.mark.parametrize(
    ("url", "info_id", "title", "expected_kind"),
    [
        (f"https://music.youtube.com/playlist?list={ALBUM_ID}", ALBUM_ID, "Album X", SourceKind.ALBUM),
        ("https://music.youtube.com/browse/MPREb_abc123", ALBUM_ID, "Album X", SourceKind.ALBUM),
        ("https://music.youtube.com/album/MPREb_abc123", ALBUM_ID, "Album X", SourceKind.ALBUM),
        (f"https://music.youtube.com/watch?v={VIDEO}&list={ALBUM_ID}", ALBUM_ID, "Album X", SourceKind.ALBUM),
        # A result whose id starts with OLAK5uy_ is an album even via a plain URL.
        (f"https://www.youtube.com/playlist?list={PLAYLIST_ID}", ALBUM_ID, "Album X", SourceKind.ALBUM),
    ],
)
def test_inspect_album_variants(url, info_id, title, expected_kind):
    info = flat_playlist_info([playlist_entry(VIDEO, "Track 1"), playlist_entry(OTHER_VIDEO, "Track 2")], playlist_id=info_id, title=title)
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(url)

    assert listing.kind is expected_kind
    assert listing.youtube_id == info_id
    assert listing.title == title
    assert listing.url == url
    assert [e.video_id for e in listing.entries] == [VIDEO, OTHER_VIDEO]


def test_inspect_plain_playlist_url_stays_playlist():
    info = flat_playlist_info([playlist_entry(VIDEO, "A")], playlist_id=PLAYLIST_ID, title="Mix")
    for url in (
        f"https://www.youtube.com/playlist?list={PLAYLIST_ID}",
        f"https://youtube.com/playlist?list={PLAYLIST_ID}",
        f"https://music.youtube.com/playlist?list={PLAYLIST_ID}&si=abc",
    ):
        adapter, _ = make_adapter(info)
        listing = adapter.inspect_source(url)
        assert listing.kind is SourceKind.PLAYLIST
        assert listing.youtube_id == PLAYLIST_ID


def test_inspect_playlist_skips_none_and_malformed_entries():
    info = flat_playlist_info(
        [
            None,
            playlist_entry(VIDEO, "Good", availability="public"),
            {"_type": "url", "title": "Missing id", "url": "https://music.youtube.com/watch?v=x"},
            {"_type": "url", "id": "", "title": "Empty id"},
            {"_type": "url", "id": "   ", "title": "Blank id"},
            "garbage",
            42,
            ["nested"],
            {"_type": "url", "id": OTHER_VIDEO, "url": "not-a-url", "title": "Second"},
            {"_type": "url", "id": THIRD_VIDEO, "webpage_url": f"https://www.youtube.com/watch?v={THIRD_VIDEO}"},
        ]
    )
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(PLAYLIST_URL)

    assert listing.youtube_id == PLAYLIST_ID
    assert [e.video_id for e in listing.entries] == [VIDEO, OTHER_VIDEO, THIRD_VIDEO]
    assert listing.entries[0].availability == "public"
    assert listing.entries[0].url == f"https://music.youtube.com/watch?v={VIDEO}"
    # Non-http entry url and missing url both fall back to the canonical watch URL.
    assert listing.entries[1].url == f"https://music.youtube.com/watch?v={OTHER_VIDEO}"
    assert listing.entries[1].title == "Second"
    assert listing.entries[2].url == f"https://www.youtube.com/watch?v={THIRD_VIDEO}"
    assert listing.entries[2].title == ""


@pytest.mark.parametrize("entries", [None, _ABSENT, [], [None, None], [{"title": "no id"}, "junk"]])
def test_inspect_playlist_with_no_usable_entries_yields_empty_listing(entries):
    info = flat_playlist_info(entries)
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(PLAYLIST_URL)

    assert listing.kind is SourceKind.PLAYLIST
    assert listing.youtube_id == PLAYLIST_ID
    assert listing.title == "Road Trip"
    assert listing.entries == ()


def test_inspect_playlist_missing_title_and_id_falls_back_to_url():
    info = {"_type": "playlist", "entries": [playlist_entry(VIDEO, "A")]}
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(PLAYLIST_URL)

    assert listing.youtube_id == PLAYLIST_ID
    assert listing.title == PLAYLIST_ID
    assert listing.entries[0].video_id == VIDEO

    # /browse/ URL: id falls back to the browse id; no title -> id.
    info2 = {"_type": "playlist", "title": "", "entries": []}
    adapter2, _ = make_adapter(info2)
    listing2 = adapter2.inspect_source("https://music.youtube.com/browse/MPREb_abc123")
    assert listing2.youtube_id == "MPREb_abc123"
    assert listing2.title == "MPREb_abc123"
    assert listing2.kind is SourceKind.ALBUM


def test_inspect_playlist_result_without_type_but_with_entries_is_playlist():
    info = {"id": PLAYLIST_ID, "title": "Type-less playlist", "entries": [playlist_entry(VIDEO, "A")]}
    adapter, _ = make_adapter(info)
    listing = adapter.inspect_source(PLAYLIST_URL)
    assert listing.kind is SourceKind.PLAYLIST
    assert [e.video_id for e in listing.entries] == [VIDEO]


# ===========================================================================
# Flat inspection: single videos
# ===========================================================================


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        (f"https://music.youtube.com/watch?v={VIDEO}", VIDEO),
        (f"https://www.youtube.com/watch?v={VIDEO}", VIDEO),
        (f"https://m.youtube.com/watch?v={VIDEO}", VIDEO),
        (f"https://music.youtube.com/watch?v={VIDEO}&si=trackingvalue", VIDEO),
        (f"https://www.youtube.com/watch?feature=share&v={VIDEO}", VIDEO),
        (f"https://youtu.be/{VIDEO}", VIDEO),
        (f"https://youtu.be/{VIDEO}?si=abc123", VIDEO),
        (f"https://www.youtube.com/shorts/{VIDEO}", VIDEO),
        (f"https://www.youtube.com/shorts/{VIDEO}?feature=share", VIDEO),
        (f"https://www.youtube.com/live/{VIDEO}", VIDEO),
        (f"https://www.youtube.com/embed/{VIDEO}", VIDEO),
        (f"https://music.youtube.com/watch?v={VIDEO}&list=", VIDEO),  # empty list param is not a playlist
    ],
)
def test_inspect_single_video_urls_return_track_listing(url, expected_id):
    # Real flat behavior on a single video URL: a direct info dict with no
    # _type and no entries.
    info = direct_video_info(
        expected_id,
        title="Never Gonna Give You Up",
        webpage_url=f"https://www.youtube.com/watch?v={expected_id}",
        extra={"url": f"https://music.youtube.com/watch?v={expected_id}"},
    )
    adapter, factory = make_adapter(info)

    listing = adapter.inspect_source(url)

    assert listing == SourceListing(
        kind=SourceKind.TRACK,
        youtube_id=expected_id,
        title="Never Gonna Give You Up",
        url=url,
        entries=(
            ListedEntry(
                video_id=expected_id,
                url=f"https://www.youtube.com/watch?v={expected_id}",
                title="Never Gonna Give You Up",
                availability="public",
            ),
        ),
    )
    assert factory.created == 1
    assert factory.calls == [{"url": url, "download": False, "kwargs": {}}]
    assert factory.options["extract_flat"] == "in_playlist"


def test_inspect_single_video_without_webpage_url_uses_canonical_watch_url():
    url = f"https://youtu.be/{VIDEO}"
    info = {"id": VIDEO, "title": "T", "availability": "public", "url": "https://rr1.googlevideo.com/videoplayback?expire=1"}
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(url)

    assert listing.kind is SourceKind.TRACK
    assert listing.url == url
    assert listing.entries[0].url == f"https://music.youtube.com/watch?v={VIDEO}"


def test_inspect_single_video_without_webpage_url_uses_url_only_for_flat_url_result():
    url = "https://example.com/track/one"
    info = {"_type": "url", "id": "generic-id-1", "title": "Generic", "url": "https://example.com/track/one"}
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(url)

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == "generic-id-1"
    assert listing.entries[0].url == "https://example.com/track/one"
    assert listing.url == url


def test_inspect_single_video_missing_id_uses_id_parsed_from_url():
    info = {"title": "Title only", "availability": "public", "webpage_url": f"https://www.youtube.com/watch?v={VIDEO}"}
    adapter, _ = make_adapter(info)

    listing = adapter.inspect_source(f"https://youtu.be/{VIDEO}?si=x")

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == VIDEO
    assert listing.entries[0].video_id == VIDEO
    assert listing.title == "Title only"


def test_inspect_single_video_uses_info_id_when_it_differs_from_url():
    info = direct_video_info(OTHER_VIDEO, title="Resolved", webpage_url=f"https://www.youtube.com/watch?v={OTHER_VIDEO}")
    adapter, _ = make_adapter(info)
    listing = adapter.inspect_source(f"https://music.youtube.com/watch?v={VIDEO}")
    assert listing.youtube_id == OTHER_VIDEO
    assert listing.entries[0].video_id == OTHER_VIDEO
    assert listing.entries[0].url == f"https://www.youtube.com/watch?v={OTHER_VIDEO}"


def test_inspect_non_youtube_urls_are_parsed_by_result_shape():
    # /album/ marker on a non-YouTube URL -> ALBUM when the result is playlist-shaped.
    album_url = "https://example.com/album/great-record"
    album_info = {"_type": "playlist", "id": "generic-album", "title": "Generic Album", "entries": [{"_type": "url", "id": "g0000000001", "title": "G", "url": "https://example.com/watch?v=g0000000001"}]}
    adapter, _ = make_adapter(album_info)
    listing = adapter.inspect_source(album_url)
    assert listing.kind is SourceKind.ALBUM
    assert listing.youtube_id == "generic-album"
    assert listing.entries[0].video_id == "g0000000001"
    assert listing.entries[0].url == "https://example.com/watch?v=g0000000001"

    # No album marker -> PLAYLIST.
    adapter2, _ = make_adapter({"_type": "playlist", "id": "generic-list", "title": "List", "entries": []})
    assert adapter2.inspect_source("https://example.com/list/1").kind is SourceKind.PLAYLIST

    # A direct video info -> TRACK, keeping the original URL as the entry URL
    # when there is no webpage_url.
    adapter3, _ = make_adapter({"id": "generic-video", "title": "G"})
    listing3 = adapter3.inspect_source("https://example.com/video/1")
    assert listing3.kind is SourceKind.TRACK
    assert listing3.youtube_id == "generic-video"
    assert listing3.entries[0].url == "https://example.com/video/1"


# ===========================================================================
# Single-video fallback (unavailable / failed flat inspection)
# ===========================================================================


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        (f"https://music.youtube.com/watch?v={VIDEO}", VIDEO),
        (f"https://www.youtube.com/watch?v={VIDEO}", VIDEO),
        (f"https://www.youtube.com/watch?v={VIDEO}&si=abc", VIDEO),
        (f"https://youtu.be/{VIDEO}", VIDEO),
        (f"https://youtu.be/{VIDEO}?t=42", VIDEO),
        (f"https://www.youtube.com/shorts/{VIDEO}", VIDEO),
        (f"https://www.youtube.com/live/{VIDEO}", VIDEO),
    ],
)
def test_inspect_single_video_falls_back_to_track_when_flat_returns_none(url, expected_id):
    # Real yt-dlp with ignoreerrors=True returns None for an unavailable video.
    adapter, factory = make_adapter(None)

    listing = adapter.inspect_source(url)

    assert listing == SourceListing(
        kind=SourceKind.TRACK,
        youtube_id=expected_id,
        title="",
        url=url,
        entries=(ListedEntry(video_id=expected_id, url=url, title="", availability=None),),
    )
    assert factory.created == 1
    assert factory.calls == [{"url": url, "download": False, "kwargs": {}}]  # no retry


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable"),
        lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable. This video is private"),
        lambda: ExtractorError("Private video. Sign in if you've been granted access to this video", video_id=VIDEO, ie="Youtube"),
        lambda: DownloadError("ERROR: HTTP Error 429: Too Many Requests"),
        lambda: RuntimeError("unexpected flat failure"),
    ],
)
def test_inspect_single_video_falls_back_to_track_when_flat_raises(error_factory):
    url = f"https://www.youtube.com/shorts/{VIDEO}"
    adapter, factory = make_adapter(raising_outcome(error_factory))

    listing = adapter.inspect_source(url)

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == VIDEO
    assert listing.title == ""
    assert listing.url == url
    assert listing.entries == (ListedEntry(video_id=VIDEO, url=url, title="", availability=None),)
    assert len(factory.calls) == 1


@pytest.mark.parametrize("bad_result", ["garbage", ["a", "list"], 42, ("tuple",)])
def test_inspect_single_video_falls_back_when_flat_returns_non_mapping(bad_result):
    url = f"https://music.youtube.com/watch?v={VIDEO}"
    adapter, factory = make_adapter(bad_result)

    listing = adapter.inspect_source(url)

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == VIDEO
    assert listing.entries == (ListedEntry(video_id=VIDEO, url=url, title="", availability=None),)
    assert len(factory.calls) == 1


@pytest.mark.parametrize("url", [PLAYLIST_URL, f"https://music.youtube.com/watch?v={VIDEO}&list={PLAYLIST_ID}", "https://music.youtube.com/browse/MPREb_abc123"])
def test_inspect_playlist_like_urls_never_fall_back(url):
    adapter, factory = make_adapter(None)
    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source(url)
    assert excinfo.value.category is FailureCategory.TRANSIENT
    assert "failed to inspect source" in str(excinfo.value)
    assert len(factory.calls) == 1


# ===========================================================================
# Playlist inspection failures -> SourceInspectionError(category via classifier)
# ===========================================================================


@pytest.mark.parametrize(
    ("error_factory", "expected_category", "expected_code", "expected_reason"),
    [
        (
            lambda: DownloadError("ERROR: [youtube] PLabc1234567890: Video unavailable"),
            FailureCategory.PERMANENT,
            "unavailable",
            "unavailable",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] PLabc1234567890: Video unavailable. This video is private"),
            FailureCategory.PERMANENT,
            "unavailable_private",
            "private",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] PLabc1234567890: This video has been removed by the uploader"),
            FailureCategory.PERMANENT,
            "unavailable_removed",
            "removed",
        ),
        (
            lambda: DownloadError("ERROR: HTTP Error 429: Too Many Requests"),
            FailureCategory.TRANSIENT,
            "rate_limited",
            None,
        ),
        (
            lambda: ExtractorError("Sign in to confirm you're not a bot", video_id=PLAYLIST_ID, ie="Youtube"),
            FailureCategory.TRANSIENT,
            "bot_check",
            None,
        ),
        (
            lambda: DownloadError("ERROR: Unable to download webpage: <urlopen error timed out>"),
            FailureCategory.TRANSIENT,
            "timeout",
            None,
        ),
        (
            lambda: DownloadError("ERROR: Unable to download webpage: <urlopen error [Errno 11001] getaddrinfo failed>"),
            FailureCategory.TRANSIENT,
            "network_error",
            None,
        ),
        (
            lambda: OSError(28, "No space left on device"),
            FailureCategory.LOCAL,
            "disk_full",
            None,
        ),
        (
            lambda: RuntimeError("something totally opaque"),
            FailureCategory.TRANSIENT,
            "unknown",
            None,
        ),
    ],
)
def test_playlist_inspection_failure_is_classified(error_factory, expected_category, expected_code, expected_reason):
    logger = RecordingLogger()
    adapter, factory = make_adapter(raising_outcome(error_factory), logger=logger)

    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source(PLAYLIST_URL)

    exc = excinfo.value
    assert isinstance(exc, RuntimeError)
    assert exc.category is expected_category
    assert exc.code == expected_code
    assert exc.permanent_reason == expected_reason
    message = str(exc)
    assert message == exc.message
    assert "failed to inspect source" in message
    assert exc.__cause__ is not None
    assert len(factory.calls) == 1
    assert factory.ydls[0].closed is True
    # The failure is logged too (and never as a debug-only message).
    assert any(level == "warning" for level, _ in logger.messages)


@pytest.mark.parametrize(
    "bad_result",
    [
        "garbage",
        ["list", "not", "mapping"],
        42,
        {"_type": "playlist", "id": PLAYLIST_ID, "title": "X", "entries": "not-a-list"},
        {"_type": "playlist", "id": PLAYLIST_ID, "title": "X", "entries": {"entry": "dict"}},
    ],
)
def test_playlist_inspection_malformed_result_raises_source_inspection_error(bad_result):
    adapter, factory = make_adapter(bad_result)
    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source(PLAYLIST_URL)
    exc = excinfo.value
    assert exc.category is FailureCategory.TRANSIENT
    assert "failed to inspect source" in str(exc)
    assert len(factory.calls) == 1


def test_unknown_non_youtube_url_failure_raises_without_fallback():
    error = DownloadError("ERROR: Unsupported URL: https://example.com/nope")
    adapter, factory = make_adapter(error)
    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source("https://example.com/nope")
    assert excinfo.value.category is FailureCategory.TRANSIENT
    assert len(factory.calls) == 1


def test_single_video_mapping_without_any_id_raises():
    adapter, _ = make_adapter({"title": "No id anywhere"})
    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source("https://example.com/video/no-id")
    assert excinfo.value.category is FailureCategory.TRANSIENT
    assert "did not include a video id" in str(excinfo.value)


# ===========================================================================
# Options: flat inspection and download
# ===========================================================================


def test_flat_options_are_strictly_read_only():
    adapter, factory = make_adapter(direct_video_info(), socket_timeout=12.5)
    adapter.inspect_source(WATCH_URL)

    opts = factory.options
    assert opts["extract_flat"] == "in_playlist"
    assert opts["skip_download"] is True
    assert opts["ignoreerrors"] is True
    assert opts["cachedir"] is False
    assert opts["socket_timeout"] == 12.5
    # No manual PO token: player_client is NOT forced, only the bgutil provider entry is passed.
    assert opts["extractor_args"] == {"youtubepot-bgutilhttp": {"base_url": [DEFAULT_BGUTIL]}}
    assert "youtube" not in opts["extractor_args"]
    # No output/write option may be enabled for flat inspection.
    for key in (
        "writethumbnail",
        "writeinfojson",
        "write_all_thumbnails",
        "writesubtitles",
        "writeautomaticsub",
        "writedescription",
        "writeplaylistmetafiles",
        "outtmpl",
        "download_archive",
        "postprocessors",
    ):
        assert not opts.get(key), f"flat inspection must not enable {key!r}"
    assert "cookiefile" not in opts
    assert "paths" not in opts


def test_flat_options_include_po_token_and_custom_bgutil():
    adapter, factory = make_adapter(direct_video_info(), po_token=PO_TOKEN, bgutil_url="http://bgutil.internal:9999")
    adapter.inspect_source(WATCH_URL)

    args = factory.options["extractor_args"]
    assert args["youtube"]["player_client"] == ["web_music", "mweb"]
    assert args["youtube"]["po_token"] == [f"mweb.gvs+{PO_TOKEN}"]
    assert args["youtubepot-bgutilhttp"] == {"base_url": ["http://bgutil.internal:9999"]}


def test_flat_options_omit_po_token_and_bgutil_when_not_configured():
    adapter, factory = make_adapter(direct_video_info(), po_token=None, bgutil_url=None)
    adapter.inspect_source(WATCH_URL)

    # Nothing configured: yt-dlp's default player clients apply and no provider entry is added.
    args = factory.options["extractor_args"]
    assert args == {}
    assert "youtube" not in args
    assert "youtubepot-bgutilhttp" not in args


@pytest.mark.parametrize(
    ("po_token", "bgutil_url", "expected"),
    [
        # No manual token, no provider -> no player_client override, no provider args.
        (None, None, {}),
        # No manual token, provider configured -> only the bgutil entry; yt-dlp defaults pick the clients.
        (None, DEFAULT_BGUTIL, {"youtubepot-bgutilhttp": {"base_url": [DEFAULT_BGUTIL]}}),
        # Manual token alone -> forced web_music/mweb clients plus the mweb.gvs+ token.
        (
            PO_TOKEN,
            None,
            {"youtube": {"player_client": ["web_music", "mweb"], "po_token": [f"mweb.gvs+{PO_TOKEN}"]}},
        ),
        # Manual token and provider -> both entries.
        (
            PO_TOKEN,
            "http://bgutil.internal:9999",
            {
                "youtube": {"player_client": ["web_music", "mweb"], "po_token": [f"mweb.gvs+{PO_TOKEN}"]},
                "youtubepot-bgutilhttp": {"base_url": ["http://bgutil.internal:9999"]},
            },
        ),
    ],
)
def test_player_client_is_only_forced_when_manual_po_token_is_provided(tmp_path, po_token, bgutil_url, expected):
    # Flat inspection options.
    adapter, factory = make_adapter(direct_video_info(), po_token=po_token, bgutil_url=bgutil_url)
    adapter.inspect_source(WATCH_URL)
    assert factory.options["extractor_args"] == expected

    # Download options.
    staging = tmp_path / "stage"
    staging.mkdir()
    download_adapter, download_factory = make_adapter(
        writing_outcome(staging, thumb=False, info_json=False), po_token=po_token, bgutil_url=bgutil_url
    )
    download_adapter.download(VIDEO, WATCH_URL, staging)
    assert download_factory.options["extractor_args"] == expected


def test_read_only_flat_inspection_passes_cookie_text_as_stringio_and_touches_nothing(tmp_path):
    cookies = write_cookie_file(tmp_path)
    before_bytes = cookies.read_bytes()
    before_mtime = cookies.stat().st_mtime_ns
    adapter, factory = make_adapter(direct_video_info(), read_only=True, cookies=cookies)

    listing = adapter.inspect_source(WATCH_URL)

    assert listing.kind is SourceKind.TRACK
    opts = factory.options
    stream = opts["cookiefile"]
    assert isinstance(stream, io.StringIO)
    assert stream.getvalue() == COOKIE_TEXT
    assert opts["cachedir"] is False
    # The cookie file was only read: bytes, mtime and directory contents unchanged.
    assert cookies.read_bytes() == before_bytes
    assert cookies.stat().st_mtime_ns == before_mtime
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cookies.txt"]
    assert factory.calls == [{"url": WATCH_URL, "download": False, "kwargs": {}}]


def test_read_write_flat_inspection_passes_cookie_path(tmp_path):
    cookies = write_cookie_file(tmp_path)
    adapter, factory = make_adapter(direct_video_info(), read_only=False, cookies=cookies)

    adapter.inspect_source(WATCH_URL)

    opts = factory.options
    assert isinstance(opts["cookiefile"], str)
    assert opts["cookiefile"] == str(cookies)
    assert not isinstance(opts["cookiefile"], io.StringIO)
    assert opts["cachedir"] is False


def test_default_factory_resolves_yt_dlp_youtubedl_at_call_time(monkeypatch):
    created: list[Any] = []

    class PatchedYDL(FakeYDL):
        def __init__(self, options):
            super().__init__(dict(options), direct_video_info())
            created.append(self)

    monkeypatch.setattr(ytmusic_module.yt_dlp, "YoutubeDL", PatchedYDL)
    adapter = YtMusicAdapter(make_settings(bgutil_url=None), read_only=True)

    listing = adapter.inspect_source(WATCH_URL)

    assert listing.kind is SourceKind.TRACK
    assert len(created) == 1
    assert created[0].closed is True
    assert created[0].options["extract_flat"] == "in_playlist"
    assert created[0].options["cachedir"] is False
    assert "cookiefile" not in created[0].options


# ===========================================================================
# Download: options, single pass, artifact discovery
# ===========================================================================


def test_download_builds_expected_options_and_returns_paths(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    cookies = write_cookie_file(tmp_path)
    logger = RecordingLogger()
    outcome = writing_outcome(staging, availability="public")
    adapter, factory = make_adapter(outcome, read_only=False, logger=logger, cookies=cookies, po_token=PO_TOKEN, bgutil_url=DEFAULT_BGUTIL, socket_timeout=12.5)
    url = f"https://music.youtube.com/watch?v={VIDEO}"

    track = adapter.download(VIDEO, url, staging)

    assert isinstance(track, DownloadedTrack)
    assert track.video_id == VIDEO
    assert track.audio_path == staging / f"{VIDEO}.webm"
    assert track.thumbnail_path == staging / f"{VIDEO}.webp"
    assert track.info_json_path == staging / f"{VIDEO}.info.json"
    assert track.audio_path.exists() and track.thumbnail_path.exists() and track.info_json_path.exists()
    assert track.info["id"] == VIDEO
    assert track.info["title"] == "Test Track"

    # Exactly one yt-dlp instance, one extract_info call, always closed.
    assert factory.created == 1
    assert len(factory.calls) == 1
    assert factory.ydls[0].closed is True
    call = factory.calls[0]
    assert call["url"] == url
    assert call["download"] is True
    assert call["kwargs"] == {}

    opts = factory.options
    assert opts["format"] == "bestaudio/best"
    assert opts["ignoreerrors"] is False
    assert opts["noplaylist"] is True
    assert opts["writethumbnail"] is True
    assert opts["writeinfojson"] is True
    assert opts["cachedir"] is False
    assert opts["outtmpl"] == str(staging / "%(id)s.%(ext)s")
    assert "%(id)s" in opts["outtmpl"] and "%(ext)s" in opts["outtmpl"]
    assert opts["socket_timeout"] == 12.5
    assert opts["postprocessors"] == []
    assert not opts.get("extract_flat")
    assert not opts.get("skip_download")
    # Read-write mode passes the cookie file path through (yt-dlp may refresh it).
    assert isinstance(opts["cookiefile"], str)
    assert opts["cookiefile"] == str(cookies)
    assert opts["extractor_args"] == {
        "youtube": {"player_client": ["web_music", "mweb"], "po_token": [f"mweb.gvs+{PO_TOKEN}"]},
        "youtubepot-bgutilhttp": {"base_url": [DEFAULT_BGUTIL]},
    }


def test_download_options_without_optional_settings(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    adapter, factory = make_adapter(writing_outcome(staging), po_token=None, bgutil_url=None)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == staging / f"{VIDEO}.webm"
    opts = factory.options
    assert "cookiefile" not in opts
    # No manual token and no provider: yt-dlp's default player clients are used.
    assert opts["extractor_args"] == {}
    assert "youtube" not in opts["extractor_args"]
    assert opts["format"] == "bestaudio/best"
    assert opts["ignoreerrors"] is False
    assert opts["noplaylist"] is True
    assert opts["writethumbnail"] is True
    assert opts["writeinfojson"] is True
    assert opts["cachedir"] is False
    assert opts["postprocessors"] == []


def test_download_options_support_custom_bgutil_and_no_manual_token(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    adapter, factory = make_adapter(writing_outcome(staging), po_token=None, bgutil_url="http://bgutil:8888")

    adapter.download(VIDEO, WATCH_URL, staging)

    args = factory.options["extractor_args"]
    # Without a manual PO token, player_client is not forced (yt-dlp defaults
    # find audio formats); only the configured bgutil provider entry is passed.
    assert args == {"youtubepot-bgutilhttp": {"base_url": ["http://bgutil:8888"]}}
    assert "youtube" not in args


def test_download_scan_finds_audio_thumbnail_and_info_json_without_hints(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    artifacts = write_artifacts(
        staging,
        audio_ext="m4a",
        thumb_ext="jpg",
        extra_files=(
            (f"{VIDEO}.m4a.part", b"PARTIAL-DOWNLOAD"),
            (f"{VIDEO}.webp.part", b"PARTIAL-THUMB"),
            (f"{VIDEO}.description", "description text"),
            (f"{VIDEO}.ytdl", "{}"),
            ("other.info.json", json.dumps({"id": "other"})),
            ("other.jpg", b"other-thumb"),
            ("other.webm", b"other-audio"),
        ),
    )
    info = download_info(
        VIDEO,
        artifacts=None,
        extras={"requested_downloads": [], "thumbnails": [{"id": "0", "url": "https://i.ytimg.com/vi/x/maxresdefault.webp"}]},
    )
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == artifacts["audio"]
    assert track.thumbnail_path == artifacts["thumb"]
    assert track.info_json_path == artifacts["info_json"]
    # .part / .ytdl / .description / other-id files were never selected.
    assert track.audio_path.suffix == ".m4a"
    assert track.thumbnail_path.suffix == ".jpg"
    assert track.info_json_path.name == f"{VIDEO}.info.json"


def test_download_scan_prefers_audio_matching_video_id(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    write_artifacts(staging, "zzzotherid1", audio=True, thumb=False, info_json=False, audio_ext="webm")
    write_artifacts(staging, VIDEO, audio=True, thumb=False, info_json=False, audio_ext="webm")
    write_artifacts(staging, "mmmmmmmmmmm", audio=True, thumb=False, info_json=False, audio_ext="m4a")
    info = download_info(VIDEO, artifacts=None, extras={"requested_downloads": []})
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == staging / f"{VIDEO}.webm"
    assert track.thumbnail_path is None
    assert track.info_json_path is None


def test_download_ignores_part_file_hint_and_uses_real_audio(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    artifacts = write_artifacts(staging, extra_files=((f"{VIDEO}.webm.part", b"PARTIAL"),))
    part = staging / f"{VIDEO}.webm.part"
    info = download_info(
        VIDEO,
        artifacts=artifacts,
        extras={"requested_downloads": [{"filepath": str(part), "_filename": str(part)}]},
    )
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == artifacts["audio"]
    assert track.audio_path.name == f"{VIDEO}.webm"


@pytest.mark.parametrize("hint_key", ["filepath", "_filename"])
def test_download_uses_top_level_path_hints_before_scanning(tmp_path, hint_key):
    staging = tmp_path / "stage"
    staging.mkdir()
    # Deliberately non-id-matching names so only the hints can select them.
    audio = staging / "renamed-audio.webm"
    audio.write_bytes(b"AUDIO")
    thumb = staging / "renamed-cover.jpg"
    thumb.write_bytes(b"THUMB")
    info_json = staging / "renamed-meta.info.json"
    info_json.write_text("{}", encoding="utf-8")
    decoy = staging / "zzz-decoy.webm"
    decoy.write_bytes(b"DECOY")
    info = download_info(
        VIDEO,
        artifacts=None,
        extras={
            "requested_downloads": [],
            hint_key: str(audio),
            "infojson_filename": str(info_json),
            "thumbnails": [{"id": "0", "url": "https://i.ytimg.com/x.webp", "filepath": str(thumb)}],
        },
    )
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == audio
    assert track.thumbnail_path == thumb
    assert track.info_json_path == info_json


def test_download_uses_requested_downloads_filename_infojson_and_thumbnail_hints(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    audio = staging / "audio-only.m4a"
    audio.write_bytes(b"AUDIO")
    thumb = staging / "cover-art.png"
    thumb.write_bytes(b"THUMB")
    info_json = staging / "meta-for-track.info.json"
    info_json.write_text("{}", encoding="utf-8")
    (staging / "decoy.webm").write_bytes(b"DECOY")
    info = download_info(
        VIDEO,
        artifacts=None,
        extras={
            "requested_downloads": [
                {
                    "_filename": str(audio),
                    "infojson_filename": str(info_json),
                    "thumbnails": [{"id": "0", "url": "https://i.ytimg.com/x.png", "filepath": str(thumb)}],
                }
            ]
        },
    )
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == audio
    assert track.thumbnail_path == thumb
    assert track.info_json_path == info_json


def test_download_accepts_relative_bare_filename_hint(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    artifacts = write_artifacts(staging)
    info = download_info(VIDEO, artifacts=None, extras={"requested_downloads": [{"filepath": f"{VIDEO}.webm"}]})
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == artifacts["audio"]


def test_download_missing_thumbnail_and_info_json_are_none(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    artifacts = write_artifacts(staging, thumb=False, info_json=False)
    info = download_info(VIDEO, artifacts=None, extras={"requested_downloads": [{"filepath": str(artifacts["audio"])}], "thumbnails": [{"id": "0", "url": "https://i.ytimg.com/x.webp"}]})
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == artifacts["audio"]
    assert track.thumbnail_path is None
    assert track.info_json_path is None


def test_download_nonexistent_hints_fall_back_to_scan(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    artifacts = write_artifacts(staging)
    missing = staging / "gone"
    info = download_info(
        VIDEO,
        artifacts=None,
        extras={
            "requested_downloads": [{"filepath": str(missing / "a.webm"), "infojson_filename": str(missing / "a.info.json")}],
            "thumbnails": [{"id": "0", "url": "https://i.ytimg.com/x.webp", "filepath": str(missing / "a.webp")}],
        },
    )
    adapter, _ = make_adapter(info)

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path == artifacts["audio"]
    assert track.thumbnail_path == artifacts["thumb"]
    assert track.info_json_path == artifacts["info_json"]


def test_download_creates_no_files_outside_staging(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    staging = tmp_path / "stage"
    staging.mkdir()
    monkeypatch.chdir(cwd)
    adapter, _ = make_adapter(writing_outcome(staging))

    track = adapter.download(VIDEO, WATCH_URL, staging)

    assert track.audio_path.parent == staging
    assert sorted(p.name for p in staging.iterdir()) == [f"{VIDEO}.info.json", f"{VIDEO}.webm", f"{VIDEO}.webp"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cwd", "stage"]
    assert list(cwd.iterdir()) == []


# ===========================================================================
# Download failures: structured classification through domain.failures
# ===========================================================================


@pytest.mark.parametrize(
    ("error_factory", "expected_category", "expected_code", "expected_reason", "snippet"),
    [
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable. This video is private"),
            FailureCategory.PERMANENT,
            "unavailable_private",
            "private",
            "This video is private",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable"),
            FailureCategory.PERMANENT,
            "unavailable",
            "unavailable",
            "Video unavailable",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: This video has been removed by the uploader"),
            FailureCategory.PERMANENT,
            "unavailable_removed",
            "removed",
            "removed by the uploader",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm your age. This video may be inappropriate for some users."),
            FailureCategory.PERMANENT,
            "unavailable_age_restricted",
            "age_restricted",
            "confirm your age",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Video unavailable. This video is available to YouTube Premium members only."),
            FailureCategory.PERMANENT,
            "unavailable_premium_only",
            "premium_only",
            "Premium",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Join this channel to get access to members-only content"),
            FailureCategory.PERMANENT,
            "unavailable_members_only",
            "members_only",
            "members-only",
        ),
        (
            lambda: DownloadError("ERROR: HTTP Error 429: Too Many Requests"),
            FailureCategory.TRANSIENT,
            "rate_limited",
            None,
            "Too Many Requests",
        ),
        (
            lambda: DownloadError("ERROR: Unable to download webpage: <urlopen error [Errno 11001] getaddrinfo failed>"),
            FailureCategory.TRANSIENT,
            "network_error",
            None,
            "getaddrinfo failed",
        ),
        (
            lambda: DownloadError("ERROR: Unable to download webpage: <urlopen error timed out>"),
            FailureCategory.TRANSIENT,
            "timeout",
            None,
            "timed out",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies for the authentication."),
            FailureCategory.TRANSIENT,
            "bot_check",
            None,
            "not a bot",
        ),
        (
            lambda: DownloadError("ERROR: [youtube] dQw4w9WgXcQ: bgutil token provider unavailable"),
            FailureCategory.TRANSIENT,
            "po_token_provider",
            None,
            "bgutil",
        ),
        (
            lambda: DownloadError("ERROR: HTTP Error 503: Service Unavailable"),
            FailureCategory.TRANSIENT,
            "server_error",
            None,
            "503",
        ),
        (
            lambda: OSError(28, "No space left on device"),
            FailureCategory.LOCAL,
            "disk_full",
            None,
            "No space left on device",
        ),
        (
            lambda: OSError(13, "Permission denied", "staging/track.webm"),
            FailureCategory.LOCAL,
            "permission_denied",
            None,
            "Permission denied",
        ),
        (
            lambda: FileNotFoundError(2, "No such file or directory", "staging/track.webm"),
            FailureCategory.LOCAL,
            "local_os_error",
            None,
            "No such file or directory",
        ),
        (
            lambda: TimeoutError("operation timed out"),
            FailureCategory.TRANSIENT,
            "timeout",
            None,
            "timed out",
        ),
        (
            lambda: ConnectionError("connection refused"),
            FailureCategory.TRANSIENT,
            "network_error",
            None,
            "connection refused",
        ),
        (
            lambda: RuntimeError("something totally unexpected"),
            FailureCategory.TRANSIENT,
            "unknown",
            None,
            "something totally unexpected",
        ),
        (
            lambda: ValueError("bad value"),
            FailureCategory.TRANSIENT,
            "unknown",
            None,
            "bad value",
        ),
    ],
)
def test_download_exception_is_classified_into_track_download_error(tmp_path, error_factory, expected_category, expected_code, expected_reason, snippet):
    staging = tmp_path / "stage"
    staging.mkdir()
    logger = RecordingLogger()
    error = error_factory()
    adapter, factory = make_adapter(error, logger=logger)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert isinstance(exc, RuntimeError)
    assert exc.category is expected_category
    assert exc.code == expected_code
    assert exc.permanent_reason == expected_reason
    assert isinstance(exc.message, str) and exc.message
    assert str(exc) == exc.message
    assert snippet in exc.message
    assert exc.__cause__ is error
    # Never retried inside the adapter; yt-dlp instance always closed.
    assert factory.created == 1
    assert len(factory.calls) == 1
    assert factory.calls[0]["download"] is True
    assert factory.ydls[0].closed is True
    assert any(level == "warning" for level, _ in logger.messages)
    assert list(staging.iterdir()) == []


def test_download_uses_availability_hint_from_exception_info_dict(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    error = ExtractorError("upstream failure with no permanent wording", video_id=VIDEO, ie="Youtube")
    error.info_dict = {"id": VIDEO, "availability": "private"}
    adapter, _ = make_adapter(error)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.PERMANENT
    assert exc.code == "unavailable_private"
    assert exc.permanent_reason == "private"
    assert "upstream failure" in exc.message


def test_download_uses_availability_hint_from_nested_exception_chain(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    inner = ExtractorError("inner extraction failure", video_id=VIDEO, ie="Youtube")
    inner.info_dict = {"availability": "premium_only"}
    outer = DownloadError("ERROR: inner extraction failure", exc_info=(type(inner), inner, None))
    adapter, _ = make_adapter(outer)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.PERMANENT
    assert exc.code == "unavailable_premium_only"
    assert exc.permanent_reason == "premium_only"


@pytest.mark.parametrize(
    ("availability", "expected_code", "expected_reason"),
    [
        ("private", "unavailable_private", "private"),
        ("unavailable", "unavailable", "unavailable"),
        ("premium_only", "unavailable_premium_only", "premium_only"),
        ("subscriber_only", "unavailable_subscriber_only", "subscriber_only"),
        ("needs_auth", "unavailable_needs_auth", "needs_auth"),
        ("age_restricted", "unavailable_age_restricted", "age_restricted"),
        ("removed", "unavailable_removed", "removed"),
        ("terminated", "unavailable_terminated", "terminated"),
    ],
)
def test_download_missing_audio_after_success_with_permanent_availability_is_permanent(tmp_path, availability, expected_code, expected_reason):
    staging = tmp_path / "stage"
    staging.mkdir()
    # No audio, only non-audio leftovers.
    write_artifacts(staging, audio=False, extra_files=((f"{VIDEO}.webm.part", b"PARTIAL"),))
    info = download_info(
        VIDEO,
        artifacts=None,
        availability=availability,
        extras={"requested_downloads": [{"filepath": str(staging / f"{VIDEO}.webm.part")}]},
    )
    logger = RecordingLogger()
    adapter, factory = make_adapter(info, logger=logger)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.PERMANENT
    assert exc.code == expected_code
    assert exc.permanent_reason == expected_reason
    assert availability in exc.message
    assert "no audio" in exc.message
    assert factory.created == 1 and len(factory.calls) == 1  # no retry
    assert any(level == "warning" for level, _ in logger.messages)


@pytest.mark.parametrize("availability", ["public", "unlisted", None, "some_future_value"])
def test_download_missing_audio_after_success_without_permanent_availability_is_local(tmp_path, availability):
    staging = tmp_path / "stage"
    staging.mkdir()
    # Only ignored artifacts: partial audio, info JSON, thumbnail, description.
    write_artifacts(
        staging,
        audio=False,
        thumb=True,
        info_json=True,
        extra_files=((f"{VIDEO}.webm.part", b"PARTIAL"), (f"{VIDEO}.description", "desc"), (f"{VIDEO}.ytdl", "{}")),
    )
    info = download_info(VIDEO, artifacts=None, availability=availability, extras={"requested_downloads": []})
    adapter, factory = make_adapter(info)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.LOCAL
    assert exc.code == "audio_file_missing"
    assert exc.permanent_reason is None
    assert "no audio file was found" in exc.message
    assert str(staging) in exc.message
    assert factory.created == 1 and len(factory.calls) == 1


@pytest.mark.parametrize("bad_info", [None, "nope", ["not", "a", "mapping"], 42])
def test_download_non_mapping_result_is_a_transient_error(tmp_path, bad_info):
    staging = tmp_path / "stage"
    staging.mkdir()
    adapter, factory = make_adapter(bad_info)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.TRANSIENT
    assert exc.code == "unknown"
    assert exc.permanent_reason is None
    assert "no usable information" in exc.message
    assert factory.created == 1 and len(factory.calls) == 1


# ===========================================================================
# Staging directory and read-only guards
# ===========================================================================


def test_download_missing_staging_dir_is_local_error_and_creates_nothing(tmp_path):
    staging = tmp_path / "does-not-exist"
    adapter, factory = make_adapter(writing_outcome(staging), read_only=False)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.LOCAL
    assert exc.code == "staging_dir_missing"
    assert exc.permanent_reason is None
    assert str(staging) in exc.message
    assert factory.created == 0
    assert not staging.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_staging_path_that_is_a_file_is_local_error(tmp_path):
    staging = tmp_path / "stage"
    staging.write_bytes(b"i am a file")
    adapter, factory = make_adapter(None)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    exc = excinfo.value
    assert exc.category is FailureCategory.LOCAL
    assert exc.code == "staging_dir_not_directory"
    assert factory.created == 0
    assert staging.read_bytes() == b"i am a file"


def test_download_read_only_raises_before_any_work(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    cookies = write_cookie_file(tmp_path)
    before = (cookies.read_bytes(), cookies.stat().st_mtime_ns)
    adapter, factory = make_adapter(None, read_only=True, cookies=cookies)
    assert adapter.read_only is True

    with pytest.raises(ReadOnlyViolation):
        adapter.download(VIDEO, WATCH_URL, staging)
    assert factory.created == 0
    assert list(staging.iterdir()) == []
    assert cookies.read_bytes() == before[0]
    assert cookies.stat().st_mtime_ns == before[1]

    # Even a missing staging directory is not created in read-only mode.
    missing = tmp_path / "missing-stage"
    with pytest.raises(ReadOnlyViolation):
        adapter.download(VIDEO, WATCH_URL, missing)
    assert factory.created == 0
    assert not missing.exists()


# ===========================================================================
# Secret redaction (PO token, cookie path, cookie values)
# ===========================================================================


def test_download_error_and_logs_redact_po_token_cookie_path_and_cookie_values(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    cookies = write_cookie_file(tmp_path)
    logger = RecordingLogger()
    leaky = (
        f"ERROR: auth failed: po={PO_TOKEN} sid={COOKIE_VALUE} hsid={HTTPONLY_VALUE} "
        f"cookiefile={cookies} url=https://www.youtube.com/watch?v={VIDEO}"
    )
    adapter, _ = make_adapter(raising_outcome(lambda: DownloadError(leaky)), read_only=False, cookies=cookies, po_token=PO_TOKEN, logger=logger)

    with pytest.raises(TrackDownloadError) as excinfo:
        adapter.download(VIDEO, WATCH_URL, staging)

    message = str(excinfo.value)
    for secret in (PO_TOKEN, COOKIE_VALUE, HTTPONLY_VALUE, str(cookies)):
        assert secret not in message, f"secret leaked into error message: {secret!r}"
    assert PO_TOKEN in leaky and COOKIE_VALUE in leaky  # sanity: the leaky message really contained them
    assert "***" in message
    assert "<cookie-file>" in message
    assert "auth failed" in message

    logged = logger.text
    assert logged  # warning/info/debug lines were emitted
    for secret in (PO_TOKEN, COOKIE_VALUE, HTTPONLY_VALUE, str(cookies)):
        assert secret not in logged, f"secret leaked into log output: {secret!r}"


def test_inspect_failure_and_logs_redact_secrets(tmp_path):
    cookies = write_cookie_file(tmp_path)
    logger = RecordingLogger()
    leaky = f"ERROR: cookie {COOKIE_VALUE} token {PO_TOKEN} cookiefile={cookies}"
    adapter, _ = make_adapter(raising_outcome(lambda: DownloadError(leaky)), read_only=True, cookies=cookies, po_token=PO_TOKEN, logger=logger)

    with pytest.raises(SourceInspectionError) as excinfo:
        adapter.inspect_source(PLAYLIST_URL)

    message = str(excinfo.value)
    for secret in (PO_TOKEN, COOKIE_VALUE, HTTPONLY_VALUE, str(cookies)):
        assert secret not in message
    assert "***" in message
    assert "<cookie-file>" in message
    for secret in (PO_TOKEN, COOKIE_VALUE, HTTPONLY_VALUE, str(cookies)):
        assert secret not in logger.text


def test_single_video_fallback_debug_log_redacts_secrets(tmp_path):
    cookies = write_cookie_file(tmp_path)
    logger = RecordingLogger()
    leaky = f"ERROR: token {PO_TOKEN} cookie {COOKIE_VALUE} file {cookies}"
    adapter, _ = make_adapter(raising_outcome(lambda: DownloadError(leaky)), read_only=True, cookies=cookies, po_token=PO_TOKEN, logger=logger)

    listing = adapter.inspect_source(WATCH_URL)

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == VIDEO
    assert any(level == "debug" for level, _ in logger.messages)
    for secret in (PO_TOKEN, COOKIE_VALUE, HTTPONLY_VALUE, str(cookies)):
        assert secret not in logger.text


def test_broken_logger_never_breaks_inspection_or_download(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    logger = RecordingLogger(explode=True)

    adapter, _ = make_adapter(None, logger=logger)
    listing = adapter.inspect_source(WATCH_URL)
    assert listing.kind is SourceKind.TRACK

    adapter2, _ = make_adapter(raising_outcome(lambda: DownloadError("ERROR: HTTP Error 500: boom")), logger=logger)
    with pytest.raises(TrackDownloadError) as excinfo:
        adapter2.download(VIDEO, WATCH_URL, staging)
    assert excinfo.value.category is FailureCategory.TRANSIENT


def test_logger_with_only_callable_is_supported(tmp_path):
    seen: list[str] = []
    adapter, _ = make_adapter(direct_video_info(), logger=seen.append)
    adapter.inspect_source(WATCH_URL)
    assert any("inspected" in message for message in seen)

    adapter2, _ = make_adapter(None, logger=seen.append)
    adapter2.inspect_source(WATCH_URL)
    assert any("falling back to track" in message for message in seen)


# ===========================================================================
# Real installed yt-dlp: cookie handling without any network I/O
# ===========================================================================


def _fake_real_extract(seen: dict[str, Any]):
    def fake_extract(self, url, download=False, **kwargs):
        seen["url"] = url
        seen["download"] = download
        seen["kwargs"] = kwargs
        seen["cookiefile"] = self.params.get("cookiefile")
        seen["cookies"] = sorted(cookie.name for cookie in self.cookiejar)
        seen["cookie_values"] = {cookie.name: cookie.value for cookie in self.cookiejar}
        seen["cachedir"] = self.params.get("cachedir")
        seen["extract_flat"] = self.params.get("extract_flat")
        seen["skip_download"] = self.params.get("skip_download")
        seen["ignoreerrors"] = self.params.get("ignoreerrors")
        seen["writethumbnail"] = self.params.get("writethumbnail")
        seen["writeinfojson"] = self.params.get("writeinfojson")
        seen["outtmpl"] = self.params.get("outtmpl")
        return {
            "id": VIDEO,
            "title": "Never Gonna Give You Up",
            "availability": "public",
            "webpage_url": f"https://www.youtube.com/watch?v={VIDEO}",
        }

    return fake_extract


def test_real_ytdlp_read_only_inspection_does_not_rewrite_cookie_file_or_create_files(tmp_path, monkeypatch):
    cookies = write_cookie_file(tmp_path)
    before_bytes = cookies.read_bytes()
    before_stat = cookies.stat()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", _fake_real_extract(seen))

    # No injected factory: this is the real installed yt-dlp 2026.12.12 path.
    adapter = YtMusicAdapter(YouTubeSettings(cookies=cookies), read_only=True)
    listing = adapter.inspect_source(WATCH_URL)

    assert listing.kind is SourceKind.TRACK
    assert listing.youtube_id == VIDEO
    assert listing.title == "Never Gonna Give You Up"
    assert listing.entries[0].url == f"https://www.youtube.com/watch?v={VIDEO}"
    assert seen["url"] == WATCH_URL and seen["download"] is False
    # yt-dlp loaded the cookies from the in-memory stream...
    assert seen["cookies"] == ["HSID", "SID"]
    assert seen["cookie_values"] == {"SID": COOKIE_VALUE, "HSID": HTTPONLY_VALUE}
    assert isinstance(seen["cookiefile"], io.StringIO)
    assert seen["cachedir"] is False
    assert seen["extract_flat"] == "in_playlist"
    assert seen["skip_download"] is True
    assert seen["ignoreerrors"] is True
    assert not seen["writethumbnail"]
    assert not seen["writeinfojson"]
    # yt-dlp's normalised default outtmpl is in effect (no staging outtmpl was passed).
    assert "stage" not in str(seen["outtmpl"])
    # ...and on close yt-dlp rewrote only the in-memory stream, not the file.
    assert seen["cookiefile"].getvalue() != COOKIE_TEXT  # yt-dlp's save() wrote into the StringIO
    assert cookies.read_bytes() == before_bytes
    assert cookies.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cookies.txt", "cwd"]
    assert list(cwd.iterdir()) == []


def test_real_ytdlp_read_write_inspection_passes_path_and_lets_ytdlp_rewrite_cookies(tmp_path, monkeypatch):
    cookies = write_cookie_file(tmp_path)
    before_bytes = cookies.read_bytes()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", _fake_real_extract(seen))

    adapter = YtMusicAdapter(YouTubeSettings(cookies=cookies), read_only=False)
    listing = adapter.inspect_source(WATCH_URL)

    assert listing.kind is SourceKind.TRACK
    assert isinstance(seen["cookiefile"], str)
    assert seen["cookiefile"] == str(cookies)
    assert seen["cookies"] == ["HSID", "SID"]
    assert seen["cachedir"] is False
    # Read-write deliberately lets yt-dlp refresh the cookie file at close.
    after_bytes = cookies.read_bytes()
    assert after_bytes != before_bytes
    assert COOKIE_VALUE.encode() in after_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cookies.txt", "cwd"]
    assert list(cwd.iterdir()) == []


def test_real_ytdlp_accepts_full_download_options_without_network(tmp_path):
    # Real YoutubeDL construction with the full download options (including the
    # manual-token extractor args and the bgutil provider entry) must succeed
    # and normalise the options as expected; no network is touched by
    # construction/close and the configured staging directory is the only path.
    staging = tmp_path / "stage"
    staging.mkdir()
    adapter = YtMusicAdapter(YouTubeSettings(po_token=PO_TOKEN), read_only=False)
    opts = adapter._download_options(staging)
    assert opts["extractor_args"] == {
        "youtube": {"player_client": ["web_music", "mweb"], "po_token": [f"mweb.gvs+{PO_TOKEN}"]},
        "youtubepot-bgutilhttp": {"base_url": [DEFAULT_BGUTIL]},
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        params = ydl.params
        assert params["format"] == "bestaudio/best"
        assert params["ignoreerrors"] is False
        assert params["noplaylist"] is True
        assert params["writethumbnail"] is True
        assert params["writeinfojson"] is True
        assert params["cachedir"] is False
        assert params["postprocessors"] == []
        assert params["extractor_args"]["youtube"]["player_client"] == ["web_music", "mweb"]
        # yt-dlp normalises outtmpl into a template dict; the default entry is still under staging.
        assert params["outtmpl"]["default"] == str(staging / "%(id)s.%(ext)s")

    assert list(staging.iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stage"]

    # A missing staging directory is rejected locally before any yt-dlp call.
    adapter2, factory = make_adapter(None)
    with pytest.raises(TrackDownloadError) as excinfo:
        adapter2.download(VIDEO, WATCH_URL, tmp_path / "missing")
    assert excinfo.value.category is FailureCategory.LOCAL
    assert excinfo.value.code == "staging_dir_missing"
    assert factory.created == 0


# ===========================================================================
# Exception types and live smoke test
# ===========================================================================


def test_exception_types_expose_documented_attributes():
    inspection = SourceInspectionError(FailureCategory.PERMANENT, "cannot inspect")
    assert isinstance(inspection, RuntimeError)
    assert inspection.category is FailureCategory.PERMANENT
    assert inspection.message == "cannot inspect"
    assert str(inspection) == "cannot inspect"

    download = TrackDownloadError(FailureCategory.LOCAL, "audio_file_missing", "no audio", None)
    assert isinstance(download, RuntimeError)
    assert download.category is FailureCategory.LOCAL
    assert download.code == "audio_file_missing"
    assert download.message == "no audio"
    assert download.permanent_reason is None
    assert str(download) == "no audio"

    permanent = TrackDownloadError(FailureCategory.PERMANENT, "unavailable_private", "private", "private")
    assert permanent.permanent_reason == "private"
    assert isinstance(permanent.category, FailureCategory)


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("YTM_RUN_LIVE") != "1", reason="live smoke tests require YTM_RUN_LIVE=1")
def test_live_flat_inspection_smoke():
    """Opt-in smoke test against real YouTube Music (never runs by default)."""

    url = os.environ.get("YTM_LIVE_URL", WATCH_URL)
    adapter = YtMusicAdapter(YouTubeSettings(), read_only=True)
    try:
        listing = adapter.inspect_source(url)
    except SourceInspectionError as exc:
        pytest.fail(f"live flat inspection failed ({exc.category}): {exc}")
    assert listing.url == url
    assert listing.youtube_id
    assert listing.kind in (SourceKind.TRACK, SourceKind.PLAYLIST, SourceKind.ALBUM)
    if listing.kind is SourceKind.TRACK:
        assert listing.entries and listing.entries[0].video_id == listing.youtube_id
        # A real flat result carries the title; the URL-only fallback (unavailable
        # or blocked single video) has an empty title.
        assert listing.title, "live inspection only produced a URL-only fallback listing"
