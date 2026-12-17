"""yt-dlp adapter: flat source inspection and single-pass staged downloads.

Two operations, each opening yt-dlp exactly once:

``inspect_source(url)``
    Flat, read-only inspection (``extract_flat="in_playlist"``,
    ``skip_download=True``, ``ignoreerrors=True``, ``cachedir=False``).  A
    playlist/album result becomes an ordered :class:`SourceListing`; a
    single-video result becomes a ``TRACK`` listing with one entry.  A clearly
    single-video URL (``watch?v=...`` without ``list``, ``youtu.be/...``,
    ``/shorts/...``, ``/live/...``, ``/embed/...``) whose flat inspection
    fails still yields a ``TRACK`` listing with the id parsed from the URL and
    the original URL, so the download step can classify the failure and the
    service can record the track as unavailable instead of losing the source.
    Playlist/album inspection failures raise :class:`SourceInspectionError`.

``download(video_id, url, staging_dir)``
    Exactly one ``extract_info(url, download=True)`` pass with
    ``ignoreerrors=False``, ``format="bestaudio/best"``,
    ``writethumbnail=True``, ``writeinfojson=True``, ``noplaylist=True`` and
    no audio postprocessors (the pipeline transcodes to Opus itself).  The raw
    audio, thumbnail and info JSON are located in ``staging_dir`` and returned
    as a :class:`DownloadedTrack`.  Failures are classified through
    ``domain.failures.classify_download_error`` and raised as
    :class:`TrackDownloadError`; the adapter never retries and never writes
    outside ``staging_dir``.

Read-only safety
----------------
yt-dlp rewrites the cookie file when a ``YoutubeDL`` instance closes
(``cookiejar.save()``), even for a flat inspection.  In read-only mode the
cookie file is therefore read into an in-memory ``io.StringIO`` and that
stream is passed as ``cookiefile``; yt-dlp may refresh cookies in memory but
only the StringIO is rewritten, never the file on disk.  ``cachedir=False`` is
always set so yt-dlp creates no cache directory, flat inspection enables no
output options, and ``download`` refuses to run in read-only mode
(``ReadOnlyViolation``) before creating options or calling yt-dlp.  In
read-write mode the cookie file path is passed through so yt-dlp can refresh
it as usual.

Secrets
-------
Error messages and log lines are redacted for the configured PO token, the
cookie file path and cookie values parsed from that file.  Cookie file
contents and the PO token are never logged.
"""

from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

import yt_dlp

from ..config import YouTubeSettings
from ..domain.failures import classify_download_error, is_permanent_availability
from ..errors import ReadOnlyViolation
from ..models import (
    DOWNLOAD_AUDIO_EXTENSIONS,
    DownloadedTrack,
    FailureCategory,
    ListedEntry,
    SourceKind,
    SourceListing,
)

__all__ = ["SourceInspectionError", "TrackDownloadError", "YtMusicAdapter"]

#: Thumbnail suffixes yt-dlp may write next to the audio file.
THUMBNAIL_EXTENSIONS = frozenset({".webp", ".jpg", ".jpeg", ".png"})

#: Hosts treated as YouTube for URL classification (single-video fallback).
_YOUTU_BE_HOSTS = frozenset({"youtu.be", "www.youtu.be"})
_YOUTUBE_DOMAINS = ("youtube.com", "youtube-nocookie.com")
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALBUM_LIST_PREFIX = "OLAK5uy_"
_DEFAULT_WATCH_URL = "https://music.youtube.com/watch?v={video_id}"


class SourceInspectionError(RuntimeError):
    """Flat inspection of a playlist/album (or the source in general) failed.

    ``category`` is the :class:`FailureCategory` returned by
    ``domain.failures.classify_download_error`` for the underlying error.
    """

    def __init__(
        self,
        category: FailureCategory,
        message: str,
        *,
        code: str | None = None,
        permanent_reason: str | None = None,
    ) -> None:
        self.category = FailureCategory(category)
        self.message = message
        self.code = code
        self.permanent_reason = permanent_reason
        super().__init__(message)


class TrackDownloadError(RuntimeError):
    """A single track download failed; classified for the service's retry logic.

    ``code`` is a stable machine code from ``classify_download_error`` (or an
    adapter code such as ``audio_file_missing`` when yt-dlp reported success
    without producing an audio file).  ``permanent_reason`` is set for
    permanent failures and ``None`` otherwise.  The adapter never retries.
    """

    def __init__(
        self,
        category: FailureCategory,
        code: str,
        message: str,
        permanent_reason: str | None = None,
    ) -> None:
        self.category = FailureCategory(category)
        self.code = str(code)
        self.message = message
        self.permanent_reason = permanent_reason
        super().__init__(message)


# ---------------------------------------------------------------------------
# Pure helpers: URL classification, field extraction, exception inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _UrlHint:
    """What the URL alone tells us before yt-dlp is consulted."""

    is_youtube: bool = False
    single_video: bool = False
    video_id: str | None = None
    playlist_id: str | None = None
    list_id: str | None = None
    album: bool = False


def _as_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _clean_video_id(value: Any) -> str:
    """Return a plausible YouTube video id, or ``""`` for malformed input."""

    text = _as_text(value).strip()
    if text and _YOUTUBE_ID_RE.fullmatch(text):
        return text
    return ""


def _first_query_value(query: Mapping[str, list[str]], name: str) -> str | None:
    for raw in query.get(name, ()):
        value = raw.strip()
        if value:
            return value
    return None


def _is_youtube_host(host: str) -> bool:
    if not host:
        return False
    if host in _YOUTU_BE_HOSTS:
        return True
    return any(host == domain or host.endswith("." + domain) for domain in _YOUTUBE_DOMAINS)


def _classify_url(url: str) -> _UrlHint:
    """Classify a source URL without any network access.

    * Any URL carrying a non-empty ``list=`` query parameter is playlist-like
      (``watch?v=...&list=...``, ``playlist?list=...``).
    * ``/album/``, ``/browse/`` and list ids starting with ``OLAK5uy_`` mark
      an album.
    * Clearly single-video YouTube URLs are ``watch?v=...`` without ``list``,
      ``youtu.be/<id>``, ``/shorts/<id>``, ``/live/<id>``, ``/embed/<id>`` and
      legacy ``/v/<id>`` -- provided no ``list=``/album marker is present.
    """

    raw = (url or "").strip()
    if not raw:
        return _UrlHint()
    candidate = raw
    if "://" not in candidate:
        candidate = ("https:" + candidate) if candidate.startswith("//") else ("https://" + candidate)
    try:
        split = urlsplit(candidate)
        host = (split.hostname or "").lower()
        path = split.path or ""
        query = parse_qs(split.query, keep_blank_values=True)
    except ValueError:
        return _UrlHint()

    segments = [unquote(part) for part in path.split("/") if part]
    lowered = [part.lower() for part in segments]
    list_id = _first_query_value(query, "list")
    v_param = _first_query_value(query, "v")
    is_youtube = _is_youtube_host(host)
    path_lower = path.lower()
    browse_id = ""
    if "browse" in lowered:
        index = lowered.index("browse")
        if index + 1 < len(segments):
            browse_id = segments[index + 1]
    album = "/album/" in path_lower or "/browse/" in path_lower or (list_id or "").startswith(_ALBUM_LIST_PREFIX)

    video_id = ""
    if is_youtube:
        if host in _YOUTU_BE_HOSTS:
            if segments:
                video_id = _clean_video_id(segments[0])
        elif "watch" in lowered and v_param:
            video_id = _clean_video_id(v_param)
        else:
            for marker in ("shorts", "live", "embed", "v"):
                if marker in lowered:
                    index = lowered.index(marker)
                    if index + 1 < len(segments):
                        video_id = _clean_video_id(segments[index + 1])
                    break

    single_video = bool(is_youtube and video_id and not list_id and not album)
    playlist_id = list_id or (browse_id if browse_id else "") or None
    return _UrlHint(
        is_youtube=is_youtube,
        single_video=single_video,
        video_id=video_id or None,
        playlist_id=playlist_id,
        list_id=list_id,
        album=album,
    )


def _is_playlist_info(info: Mapping[str, Any]) -> bool:
    info_type = info.get("_type")
    if info_type in ("playlist", "multi_video"):
        return True
    if info_type in ("url", "url_transparent", "video"):
        return False
    return "entries" in info


def _availability_value(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text
    return None


def _http_url(value: Any) -> str:
    text = _as_text(value).strip()
    if text.lower().startswith(("http://", "https://")):
        return text
    return ""


def _exception_message(exc: BaseException) -> str:
    text = str(exc).strip()
    if not text:
        args = getattr(exc, "args", ())
        try:
            text = " ".join(str(arg) for arg in args if arg is not None).strip()
        except Exception:  # noqa: BLE001 - defensive only
            text = ""
    return text or type(exc).__name__


def _availability_from_exception(exc: BaseException, _depth: int = 0) -> str | None:
    """Best-effort availability lookup from a yt-dlp exception chain."""

    if exc is None or _depth > 4:
        return None
    info = getattr(exc, "info_dict", None)
    if isinstance(info, Mapping):
        value = _availability_value(info.get("availability"))
        if value:
            return value
    cause = getattr(exc, "cause", None)
    if isinstance(cause, BaseException):
        value = _availability_from_exception(cause, _depth + 1)
        if value:
            return value
    exc_info = getattr(exc, "exc_info", None)
    if isinstance(exc_info, tuple) and len(exc_info) >= 2:
        inner = exc_info[1]
        if isinstance(inner, BaseException) and inner is not exc:
            value = _availability_from_exception(inner, _depth + 1)
            if value:
                return value
    return None


def _default_ydl_factory(options: Mapping[str, Any]) -> Any:
    return yt_dlp.YoutubeDL(dict(options))


def _is_audio_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    name = path.name.lower()
    if name.endswith((".part", ".ytdl", ".info.json")):
        return False
    return path.suffix.lower() in DOWNLOAD_AUDIO_EXTENSIONS


def _is_thumbnail_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    return path.suffix.lower() in THUMBNAIL_EXTENSIONS


def _is_info_json_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    name = path.name.lower()
    return name.endswith(".json") and name not in {"info.json", ".info.json"}


class YtMusicAdapter:
    """yt-dlp boundary for flat inspection and staged single-track downloads."""

    def __init__(
        self,
        settings: YouTubeSettings,
        *,
        read_only: bool = False,
        logger: Any = None,
        ydl_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._read_only = read_only
        self._logger = logger if logger is not None else logging.getLogger(__name__)
        # Optional seam for tests: called with the options dict and must return
        # a context manager exposing extract_info(url, download=...).  The
        # default resolves ``yt_dlp.YoutubeDL`` at call time so monkeypatching
        # the module attribute works too.
        self._ydl_factory = ydl_factory if ydl_factory is not None else _default_ydl_factory

    @property
    def read_only(self) -> bool:
        return self._read_only

    # ------------------------------------------------------------------ public
    def inspect_source(self, url: str) -> SourceListing:
        """Inspect ``url`` in flat mode and return a typed source listing."""

        source_url = url if isinstance(url, str) else str(url)
        hint = _classify_url(source_url)

        # Building options can only fail on the cookie file (read-only loads it
        # into memory).  That is a configuration/local problem, never a reason
        # to fall back to a track listing.
        try:
            options = self._flat_options()
        except Exception as exc:  # noqa: BLE001 - converted to SourceInspectionError
            error = self._inspection_error_for_exception(exc)
            self._log("warning", f"flat inspection could not start for {source_url}: {_exception_message(exc)}")
            raise error from exc

        try:
            with self._ydl_factory(options) as ydl:
                info = ydl.extract_info(source_url, download=False)
        except Exception as exc:  # noqa: BLE001 - classified below
            if hint.single_video and hint.video_id:
                self._log(
                    "debug",
                    f"flat inspection failed for single-video URL {source_url} "
                    f"({type(exc).__name__}: {_exception_message(exc)}); falling back to track {hint.video_id}",
                )
                return self._fallback_track_listing(source_url, hint)
            error = self._inspection_error_for_exception(exc)
            self._log(
                "warning",
                f"flat inspection failed for {source_url} ({type(exc).__name__}: {_exception_message(exc)})",
            )
            raise error from exc

        if not isinstance(info, Mapping):
            if hint.single_video and hint.video_id:
                self._log(
                    "debug",
                    f"flat inspection returned no information for single-video URL {source_url}; "
                    f"falling back to track {hint.video_id}",
                )
                return self._fallback_track_listing(source_url, hint)
            error = self._inspection_error(
                f"flat inspection returned no usable information for {source_url}",
                exception_type="SourceInspectionError",
            )
            self._log("warning", error.message)
            raise error

        try:
            listing = self._listing_from_flat_info(source_url, info, hint)
        except SourceInspectionError as error:
            self._log("warning", f"flat inspection returned a malformed result for {source_url}: {error.message}")
            raise
        except Exception as exc:  # noqa: BLE001 - defensive: malformed result parsing
            error = self._inspection_error(
                f"flat inspection returned a malformed result for {source_url}: {_exception_message(exc)}",
                exception_type=type(exc).__name__,
            )
            self._log("warning", error.message)
            raise error from exc
        self._log(
            "debug",
            f"inspected {source_url}: {listing.kind.value} {listing.youtube_id!r} with {len(listing.entries)} entries",
        )
        return listing

    def download(self, video_id: str, url: str, staging_dir: Path) -> DownloadedTrack:
        """Download one track into an existing ``staging_dir`` in a single pass."""

        if self._read_only:
            raise ReadOnlyViolation("yt-dlp download is disabled in read-only mode")

        requested_video_id = _as_text(video_id).strip()
        target_url = url if isinstance(url, str) else str(url)
        staging = Path(staging_dir)
        try:
            staging_ok = staging.is_dir()
        except OSError as exc:
            raise TrackDownloadError(
                FailureCategory.LOCAL,
                "staging_dir_unavailable",
                self._redact(f"staging directory is not accessible: {staging}: {exc}"),
                None,
            ) from exc
        if not staging_ok:
            if staging.exists():
                raise TrackDownloadError(
                    FailureCategory.LOCAL,
                    "staging_dir_not_directory",
                    self._redact(f"staging path is not a directory: {staging}"),
                    None,
                )
            raise TrackDownloadError(
                FailureCategory.LOCAL,
                "staging_dir_missing",
                self._redact(f"staging directory does not exist: {staging}"),
                None,
            )

        try:
            options = self._download_options(staging)
        except Exception as exc:  # noqa: BLE001 - e.g. cookie file unreadable
            error = self._download_error_for_exception(exc)
            self._log("warning", f"download could not start for {requested_video_id or target_url}: {error.message}")
            raise error from exc

        self._log("debug", f"downloading {requested_video_id or target_url} into {staging}")
        try:
            with self._ydl_factory(options) as ydl:
                info = ydl.extract_info(target_url, download=True)
        except TrackDownloadError:
            raise
        except Exception as exc:  # noqa: BLE001 - yt-dlp DownloadError / ExtractorError / OSError / anything
            error = self._download_error_for_exception(exc)
            self._log(
                "warning",
                f"download failed for {requested_video_id or target_url} "
                f"({type(exc).__name__}: {_exception_message(exc)})",
            )
            raise error from exc

        if not isinstance(info, Mapping):
            error = self._download_error_for_exception(
                RuntimeError(f"yt-dlp returned no usable information for {target_url}")
            )
            self._log("warning", f"download failed for {requested_video_id or target_url}: {error.message}")
            raise error

        info_id = _as_text(info.get("id")).strip() or requested_video_id
        preferred_ids = self._preferred_ids(info_id, requested_video_id)
        audio_path = self._find_audio(info, staging, preferred_ids)
        if audio_path is None:
            error = self._missing_audio_error(info, info_id=info_id, staging=staging)
            self._log("warning", error.message)
            raise error

        thumbnail_path = self._find_thumbnail(info, staging, preferred_ids, audio_path)
        info_json_path = self._find_info_json(info, staging, preferred_ids, audio_path)
        self._log(
            "debug",
            f"downloaded {info_id or requested_video_id!s}: audio={audio_path.name}, "
            f"thumbnail={thumbnail_path.name if thumbnail_path else None}, "
            f"info_json={info_json_path.name if info_json_path else None}",
        )
        return DownloadedTrack(
            video_id=info_id or requested_video_id,
            info=info,
            audio_path=audio_path,
            thumbnail_path=thumbnail_path,
            info_json_path=info_json_path,
        )

    # -------------------------------------------------------------- yt-dlp opts
    def _cookie_option(self) -> Any:
        """Return the ``cookiefile`` value for the current mode (or None).

        Read-only: the cookie file is loaded into an in-memory ``StringIO`` so
        yt-dlp's close-time ``cookiejar.save()`` can never rewrite the file.
        Read-write: the path is passed through so yt-dlp may refresh it.
        """

        cookies = self._settings.cookies
        if cookies is None:
            return None
        if self._read_only:
            # Raises OSError/UnicodeDecodeError, handled by the caller as a local failure.
            return io.StringIO(Path(cookies).read_text(encoding="utf-8"))
        return str(cookies)

    def _extractor_args(self) -> dict[str, Any]:
        """Build ``extractor_args`` for the current YouTube settings.

        ``youtube.player_client=["web_music", "mweb"]`` is only forced when a
        manual ``YTDL_PO_TOKEN`` is configured (the token is minted for the
        ``mweb`` client as ``mweb.gvs+<token>``).  Without a manual token the
        client list is left to yt-dlp's defaults: forcing ``web_music``/
        ``mweb`` without a PO token makes the real extractor report
        "Requested format is not available" even for public videos.

        The bgutil provider entry is only passed when ``bgutil_url`` is set
        (the default is the deployment provider URL; set it to ``None``/empty
        to disable the plugin).
        """

        args: dict[str, Any] = {}
        po_token = self._settings.po_token
        if po_token:
            args["youtube"] = {
                "player_client": ["web_music", "mweb"],
                "po_token": [f"mweb.gvs+{po_token}"],
            }
        bgutil_url = self._settings.bgutil_url
        if bgutil_url:
            args["youtubepot-bgutilhttp"] = {"base_url": [bgutil_url]}
        return args

    def _flat_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            # Flat metadata only: never resolve every entry, never download.
            "extract_flat": "in_playlist",
            "skip_download": True,
            "ignoreerrors": True,
            # No cache directory / cache files of any kind.
            "cachedir": False,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "socket_timeout": self._settings.socket_timeout,
            "extractor_args": self._extractor_args(),
        }
        cookie = self._cookie_option()
        if cookie is not None:
            options["cookiefile"] = cookie
        return options

    def _download_options(self, staging: Path) -> dict[str, Any]:
        options: dict[str, Any] = {
            "format": "bestaudio/best",
            "ignoreerrors": False,
            "noplaylist": True,
            "writethumbnail": True,
            "writeinfojson": True,
            "cachedir": False,
            "outtmpl": str(staging / "%(id)s.%(ext)s"),
            "socket_timeout": self._settings.socket_timeout,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            # We transcode to Opus ourselves: no yt-dlp audio postprocessing.
            "postprocessors": [],
            "extractor_args": self._extractor_args(),
        }
        cookie = self._cookie_option()
        if cookie is not None:
            options["cookiefile"] = cookie
        return options

    # ---------------------------------------------------------- flat result parse
    def _listing_from_flat_info(self, source_url: str, info: Mapping[str, Any], hint: _UrlHint) -> SourceListing:
        if _is_playlist_info(info):
            return self._playlist_listing(source_url, info, hint)
        return self._track_listing(source_url, info, hint)

    def _playlist_listing(self, source_url: str, info: Mapping[str, Any], hint: _UrlHint) -> SourceListing:
        raw_entries = info.get("entries")
        if raw_entries is None:
            items: list[Any] = []
        elif isinstance(raw_entries, (str, bytes, bytearray, Mapping)):
            raise self._inspection_error(
                f"flat playlist result for {source_url} has malformed entries",
                exception_type="SourceInspectionError",
            )
        else:
            try:
                items = list(raw_entries)
            except TypeError as exc:
                raise self._inspection_error(
                    f"flat playlist result for {source_url} has malformed entries",
                    exception_type=type(exc).__name__,
                ) from exc

        playlist_id = _as_text(info.get("id")).strip() or hint.playlist_id or hint.video_id or ""
        title = _as_text(info.get("title")).strip() or playlist_id or "playlist"
        is_album = bool(
            hint.album
            or (hint.list_id or "").startswith(_ALBUM_LIST_PREFIX)
            or playlist_id.startswith(_ALBUM_LIST_PREFIX)
        )
        entries: list[ListedEntry] = []
        for item in items:
            entry = self._listed_entry(item)
            if entry is not None:
                entries.append(entry)
        return SourceListing(
            kind=SourceKind.ALBUM if is_album else SourceKind.PLAYLIST,
            youtube_id=playlist_id,
            title=title,
            url=source_url,
            entries=tuple(entries),
        )

    @staticmethod
    def _listed_entry(item: Any) -> ListedEntry | None:
        """Convert one flat playlist entry; malformed/unavailable ones are skipped."""

        if not isinstance(item, Mapping):
            return None
        video_id = _clean_video_id(item.get("id"))
        if not video_id:
            return None
        title = _as_text(item.get("title")).strip()
        raw_url = _http_url(item.get("url")) or _http_url(item.get("webpage_url"))
        if not raw_url:
            raw_url = _DEFAULT_WATCH_URL.format(video_id=video_id)
        return ListedEntry(
            video_id=video_id,
            url=raw_url,
            title=title,
            availability=_availability_value(item.get("availability")),
        )

    def _track_listing(self, source_url: str, info: Mapping[str, Any], hint: _UrlHint) -> SourceListing:
        video_id = _clean_video_id(info.get("id")) or hint.video_id or ""
        if not video_id:
            raise self._inspection_error(
                f"flat inspection result for {source_url} did not include a video id",
                exception_type="SourceInspectionError",
            )
        title = _as_text(info.get("title")).strip()
        entry_url = _http_url(info.get("webpage_url"))
        if not entry_url and info.get("_type") in ("url", "url_transparent"):
            entry_url = _http_url(info.get("url"))
        if not entry_url:
            entry_url = _DEFAULT_WATCH_URL.format(video_id=video_id) if hint.is_youtube else source_url
        return SourceListing(
            kind=SourceKind.TRACK,
            youtube_id=video_id,
            title=title,
            url=source_url,
            entries=(
                ListedEntry(
                    video_id=video_id,
                    url=entry_url,
                    title=title,
                    availability=_availability_value(info.get("availability")),
                ),
            ),
        )

    @staticmethod
    def _fallback_track_listing(source_url: str, hint: _UrlHint) -> SourceListing:
        video_id = hint.video_id or ""
        return SourceListing(
            kind=SourceKind.TRACK,
            youtube_id=video_id,
            title="",
            url=source_url,
            entries=(ListedEntry(video_id=video_id, url=source_url, title="", availability=None),),
        )

    # ------------------------------------------------------------ error builders
    def _inspection_error(self, detail: str, *, availability: str | None = None, exception_type: str | None = None) -> SourceInspectionError:
        failure = classify_download_error(detail, availability=availability, exception_type=exception_type)
        message = self._redact(f"failed to inspect source: {failure.message or detail}")
        return SourceInspectionError(
            failure.category,
            message,
            code=failure.code,
            permanent_reason=failure.permanent_reason,
        )

    def _inspection_error_for_exception(self, exc: BaseException) -> SourceInspectionError:
        failure = classify_download_error(
            _exception_message(exc),
            availability=_availability_from_exception(exc),
            exception_type=type(exc).__name__,
        )
        message = self._redact(f"failed to inspect source: {failure.message or _exception_message(exc)}")
        return SourceInspectionError(
            failure.category,
            message,
            code=failure.code,
            permanent_reason=failure.permanent_reason,
        )

    def _download_error_for_exception(self, exc: BaseException) -> TrackDownloadError:
        failure = classify_download_error(
            _exception_message(exc),
            availability=_availability_from_exception(exc),
            exception_type=type(exc).__name__,
        )
        message = self._redact(failure.message or _exception_message(exc) or type(exc).__name__)
        return TrackDownloadError(
            failure.category,
            failure.code or "download_failed",
            message,
            failure.permanent_reason,
        )

    def _missing_audio_error(self, info: Mapping[str, Any], *, info_id: str, staging: Path) -> TrackDownloadError:
        """yt-dlp reported success but no audio file exists in staging.

        Permanently unavailable videos (when yt-dlp reports success with an
        ``availability`` such as ``private``) are permanent failures; anything
        else is a local staging problem (never retried against YouTube).
        """

        availability = _availability_value(info.get("availability"))
        label = info_id or "<unknown>"
        if is_permanent_availability(availability):
            failure = classify_download_error(
                f"video is unavailable ({availability}); no audio file was produced",
                availability=availability,
                exception_type="DownloadError",
            )
            code = (
                failure.code
                if failure.category == FailureCategory.PERMANENT and failure.code
                else "audio_missing_unavailable"
            )
            message = self._redact(
                f"download reported success but produced no audio for {label}: video is unavailable ({availability})"
            )
            return TrackDownloadError(
                FailureCategory.PERMANENT,
                code,
                message,
                failure.permanent_reason or availability,
            )
        message = self._redact(
            f"download reported success but no audio file was found for {label} in staging directory {staging}"
        )
        return TrackDownloadError(FailureCategory.LOCAL, "audio_file_missing", message, None)

    # -------------------------------------------------------------- file lookup
    def _resolve_hint(self, raw: Any, staging: Path) -> Path | None:
        if isinstance(raw, os.PathLike):
            raw = os.fspath(raw)
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        candidate = Path(text)
        candidates = [candidate] if candidate.is_absolute() else [staging / candidate, candidate]
        for path in candidates:
            try:
                if path.is_file():
                    return path
            except OSError:
                continue
        return None

    @staticmethod
    def _preferred_ids(info_id: str, requested_video_id: str) -> list[str]:
        ids: list[str] = []
        for value in (info_id, requested_video_id):
            if value and value not in ids:
                ids.append(value)
        return ids

    def _audio_hint_paths(self, info: Mapping[str, Any]) -> list[Any]:
        raws: list[Any] = []
        requested = info.get("requested_downloads")
        if isinstance(requested, (list, tuple)):
            for item in requested:
                if isinstance(item, Mapping):
                    for key in ("filepath", "_filename"):
                        if item.get(key):
                            raws.append(item[key])
        for key in ("filepath", "_filename"):
            if info.get(key):
                raws.append(info[key])
        return raws

    def _find_audio(self, info: Mapping[str, Any], staging: Path, preferred_ids: Sequence[str]) -> Path | None:
        # 1) Authoritative paths reported by yt-dlp (requested_downloads[].filepath,
        #    then top-level filepath/_filename).
        for raw in self._audio_hint_paths(info):
            path = self._resolve_hint(raw, staging)
            if path is not None and _is_audio_file(path):
                return path
        # 2) Fall back to scanning staging for a real audio artifact (never a
        #    .part/.ytdl/.info.json/thumbnail/description file).
        try:
            files = [entry for entry in staging.iterdir() if _is_audio_file(entry)]
        except OSError:
            return None
        if not files:
            return None
        return min(files, key=lambda path: self._audio_rank(path, preferred_ids))

    @staticmethod
    def _audio_rank(path: Path, preferred_ids: Sequence[str]) -> tuple:
        name = path.name.lower()
        stem = path.stem.lower()
        for index, ident in enumerate(preferred_ids):
            lowered = ident.lower()
            if stem == lowered:
                return (index, 0, name)
        for index, ident in enumerate(preferred_ids):
            lowered = ident.lower()
            if name.startswith(lowered):
                return (index, 1, name)
        for index, ident in enumerate(preferred_ids):
            if ident.lower() in name:
                return (index, 2, name)
        return (len(preferred_ids), 3, name)

    def _thumbnail_hint_paths(self, info: Mapping[str, Any]) -> list[Any]:
        raws: list[Any] = []
        containers: list[Any] = [info]
        requested = info.get("requested_downloads")
        if isinstance(requested, (list, tuple)):
            containers.extend(item for item in requested if isinstance(item, Mapping))
        for container in containers:
            thumbs = container.get("thumbnails") if isinstance(container, Mapping) else None
            if isinstance(thumbs, (list, tuple)):
                for thumb in thumbs:
                    if isinstance(thumb, Mapping) and thumb.get("filepath"):
                        raws.append(thumb["filepath"])
        return raws

    def _find_thumbnail(
        self,
        info: Mapping[str, Any],
        staging: Path,
        preferred_ids: Sequence[str],
        audio_path: Path,
    ) -> Path | None:
        for raw in self._thumbnail_hint_paths(info):
            path = self._resolve_hint(raw, staging)
            if path is not None and _is_thumbnail_file(path):
                return path
        try:
            files = [entry for entry in staging.iterdir() if _is_thumbnail_file(entry)]
        except OSError:
            return None
        if not files:
            return None
        audio_stem = audio_path.stem.lower()
        ids = [ident.lower() for ident in preferred_ids]

        def rank(path: Path) -> tuple:
            name = path.name.lower()
            stem = path.stem.lower()
            if stem == audio_stem:
                return (0, 0, name)
            for index, ident in enumerate(ids):
                if stem == ident:
                    return (1, index, name)
            for index, ident in enumerate(ids):
                if name.startswith(ident):
                    return (2, index, name)
            return (3, 0, name)

        return min(files, key=rank)

    def _info_json_hint_paths(self, info: Mapping[str, Any]) -> list[Any]:
        raws: list[Any] = []
        containers: list[Any] = [info]
        requested = info.get("requested_downloads")
        if isinstance(requested, (list, tuple)):
            containers.extend(item for item in requested if isinstance(item, Mapping))
        for container in containers:
            for key in ("infojson_filename", "__infojson_filename"):
                if isinstance(container, Mapping) and container.get(key):
                    raws.append(container[key])
        return raws

    def _find_info_json(
        self,
        info: Mapping[str, Any],
        staging: Path,
        preferred_ids: Sequence[str],
        audio_path: Path,
    ) -> Path | None:
        for raw in self._info_json_hint_paths(info):
            path = self._resolve_hint(raw, staging)
            if path is not None and _is_info_json_file(path):
                return path
        try:
            files = [
                entry
                for entry in staging.iterdir()
                if entry.name.lower().endswith(".info.json") and _is_info_json_file(entry)
            ]
        except OSError:
            return None
        if not files:
            return None
        ids = [ident.lower() for ident in preferred_ids]
        audio_stem = audio_path.stem.lower()

        def rank(path: Path) -> tuple:
            name = path.name.lower()
            for index, ident in enumerate(ids):
                if name == f"{ident}.info.json":
                    return (0, index, name)
            if name == f"{audio_stem}.info.json":
                return (0, len(ids), name)
            for index, ident in enumerate(ids):
                if name.startswith(ident):
                    return (1, index, name)
            if name.startswith(audio_stem):
                return (1, len(ids), name)
            return (2, 0, name)

        return min(files, key=rank)

    # ----------------------------------------------------------- redaction / log
    def _redaction_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        po_token = self._settings.po_token
        if po_token:
            pairs.append((po_token, "***"))
        cookies = self._settings.cookies
        if cookies is not None:
            path_text = str(cookies)
            if path_text:
                pairs.append((path_text, "<cookie-file>"))
            try:
                raw = Path(cookies).read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw = ""
            for line in raw.splitlines():
                if not line.strip():
                    continue
                if line.startswith("#HttpOnly_"):
                    line = line[len("#HttpOnly_") :]
                elif line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 7:
                    value = parts[-1].strip()
                    if len(value) >= 4:
                        pairs.append((value, "***"))
        unique: dict[str, str] = {}
        for needle, replacement in pairs:
            if needle and needle not in unique:
                unique[needle] = replacement
        return sorted(unique.items(), key=lambda item: -len(item[0]))

    def _redact(self, text: object) -> str:
        """Remove the PO token, cookie path and cookie values from ``text``."""

        result = str(text)
        for needle, replacement in self._redaction_pairs():
            result = result.replace(needle, replacement)
        return result

    def _log(self, level: str, message: str) -> None:
        logger = self._logger
        if logger is None:
            return
        try:
            safe = self._redact(message)
            method = getattr(logger, level, None)
            if callable(method):
                method(safe)
            elif callable(logger):
                logger(safe)
        except Exception:  # noqa: BLE001 - logging must never break inspection/download
            pass
