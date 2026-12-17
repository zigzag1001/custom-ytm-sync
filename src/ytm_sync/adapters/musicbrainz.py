"""Rate-limited MusicBrainz enrichment client (recording search + RG tags).

The adapter is deliberately thin: it builds a Lucene query from the cleaned
source metadata, fetches candidate recordings, and delegates *all* scoring and
release selection to the pure domain policy (:func:`choose_match`).  Whatever
the policy selects -- recording ids, ISRC, artist ids, genres and the aligned
release fields -- is converted into a :class:`MusicBrainzEnrichment` by
:func:`enrichment_from_match`.

Reliability rules
-----------------
* One shared rate limiter covers **both** recording searches and release-group
  lookups: request starts are at least ``settings.rate_limit_seconds`` apart,
  and the very first request goes out immediately (injectable ``clock`` /
  ``sleep`` make this deterministic in tests).
* Recording-level genres are supplemented from the *selected* recording's
  chosen release group only when the recording has no genres of its own and
  the source has no genres.  The lookup failure is best effort: the match is
  still returned (with no RG genres) because the optional genre supplement
  must never throw away a confident recording/release match.
* Any failure of the recording search, matching, or payload parsing is logged
  and yields ``None``; enrichment never prevents the track from being saved.
* Disabled settings short-circuit before any request.  Nothing is written and
  nothing is cached; only HTTP GETs are issued.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import quote

import requests

from .. import __version__
from ..config import MusicBrainzSettings
from ..domain.metadata import enrichment_from_match
from ..domain.release_policy import MatchQuery, choose_match
from ..models import (
    UNKNOWN_ALBUM,
    UNKNOWN_ARTIST,
    UNKNOWN_TITLE,
    MusicBrainzEnrichment,
    SourceMetadata,
)

__all__ = [
    "MusicBrainzClient",
    "MusicBrainzError",
    "MUSICBRAINZ_BASE_URL",
    "SEARCH_LIMIT",
    "build_recording_query",
]

logger = logging.getLogger(__name__)

MUSICBRAINZ_BASE_URL = "https://musicbrainz.org/ws/2"
SEARCH_LIMIT = 10
#: Popular release-group tags are a genre *supplement*; at most five names are
#: propagated (the domain policy also enforces the five-genre cap).
RELEASE_GROUP_TAG_LIMIT = 5

_SearchResult = list[dict[str, Any]]
_Clock = Callable[[], float]
_Sleep = Callable[[float], None]


class MusicBrainzError(RuntimeError):
    """A MusicBrainz request/response failed (network, HTTP, JSON or shape).

    Raised by the low-level :meth:`MusicBrainzClient.search_recordings` and
    :meth:`MusicBrainzClient.get_release_group_tags` helpers, and always caught
    by :meth:`MusicBrainzClient.enrich` which logs and degrades gracefully.
    """


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", "replace")
    return " ".join(str(value).split())


def _escape_lucene(value: str) -> str:
    """Escape the two characters that could break a quoted Lucene phrase."""

    return value.replace("\\", "\\\\").replace('"', '\\"')


def _is_placeholder(value: str, fallback: str) -> bool:
    return value.casefold() == fallback.casefold()


def _match_inputs(source: SourceMetadata) -> tuple[str, tuple[str, ...], str]:
    """Normalise source fields for query building and ``MatchQuery``.

    Missing/fallback placeholders (``Unknown Title`` / ``Unknown Artist`` /
    ``Unknown`` album) are treated as absent so they never leak into the
    Lucene query as literal search terms.
    """

    title = _normalize(getattr(source, "title", ""))
    if _is_placeholder(title, UNKNOWN_TITLE):
        title = ""
    raw_artists: Any = getattr(source, "artists", ()) or ()
    if isinstance(raw_artists, (str, bytes)):
        raw_artists = (raw_artists,)
    artists: list[str] = []
    for raw in raw_artists:
        name = _normalize(raw)
        if name:
            artists.append(name)
    album = _normalize(getattr(source, "album", ""))
    if _is_placeholder(album, UNKNOWN_ALBUM):
        album = ""
    return title, tuple(artists), album


def build_recording_query(source: SourceMetadata) -> str:
    """Build the MusicBrainz recording search query for ``source``.

    ``recording:"<title>"`` is always present for a real title; the primary
    artist clause is added only for a real artist (not the ``Unknown Artist``
    fallback) and ``release:"<album>"`` only when the source already has an
    album.  An empty string means there is nothing meaningful to search for.
    """

    title, artists, album = _match_inputs(source)
    if not title:
        return ""
    parts = [f'recording:"{_escape_lucene(title)}"']
    primary = artists[0] if artists else ""
    if primary and not _is_placeholder(primary, UNKNOWN_ARTIST):
        parts.append(f'artist:"{_escape_lucene(primary)}"')
    if album:
        parts.append(f'release:"{_escape_lucene(album)}"')
    return " AND ".join(parts)


def _match_query(source: SourceMetadata) -> MatchQuery:
    title, artists, album = _match_inputs(source)
    # ``album`` is "" when absent; artists includes the fallback if the source
    # carried it, which the release policy recognises as "no real artist".
    return MatchQuery(title=title, artists=artists, album=album)


# ---------------------------------------------------------------------------
# Shared rate limiter
# ---------------------------------------------------------------------------


class _RateLimiter:
    """Enforce a minimum interval between request *starts*.

    The first request never waits.  Each later request waits until at least
    ``interval`` seconds after the previous request's start.  The clock is
    read again after sleeping so real elapsed time (or a fake clock advanced
    by the injected sleep) is respected.
    """

    def __init__(self, interval: float, *, clock: _Clock, sleep: _Sleep) -> None:
        try:
            self._interval = max(0.0, float(interval))
        except (TypeError, ValueError):
            self._interval = 0.0
        self._clock = clock
        self._sleep = sleep
        self._last_start: float | None = None
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = float(self._clock())
            if self._last_start is not None and self._interval > 0.0:
                remaining = self._last_start + self._interval - now
                if remaining > 0.0:
                    self._sleep(remaining)
                    now = float(self._clock())
                    if now < self._last_start:
                        # A clock that jumped backwards must not make the next
                        # gap shorter than configured.
                        now = self._last_start
            self._last_start = now


# ---------------------------------------------------------------------------
# Tag helpers
# ---------------------------------------------------------------------------


def _tag_entries(tags: Any) -> tuple[str, ...]:
    """Return popular tag names: count desc, then name (case-insensitive)."""

    if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes, bytearray)):
        return ()
    entries: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, Mapping):
            continue
        name = _normalize(tag.get("name"))
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        try:
            count = int(tag.get("count", 0) or 0)
        except (TypeError, ValueError):
            count = 0
        entries.append((-count, key, name))
    entries.sort()
    return tuple(name for _neg_count, _key, name in entries[:RELEASE_GROUP_TAG_LIMIT])


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class MusicBrainzClient:
    """Rate-limited MusicBrainz client used for optional track enrichment."""

    def __init__(
        self,
        settings: MusicBrainzSettings,
        *,
        session: Any | None = None,
        sleep: _Sleep = time.sleep,
        clock: _Clock = time.monotonic,
        logger: Any | None = None,
    ) -> None:
        self._settings = settings
        # When no session is injected, use ``requests.get`` directly so tests
        # (and callers) can monkeypatch the module-level helper as well.
        self._session = session
        self._sleep = sleep
        self._clock = clock
        self._log = logger if logger is not None else logging.getLogger(__name__)
        self._limiter = _RateLimiter(settings.rate_limit_seconds, clock=clock, sleep=sleep)

    # -- HTTP ---------------------------------------------------------------

    @property
    def user_agent(self) -> str:
        """MusicBrainz-identifying User-Agent including the contact string."""

        contact = _normalize(getattr(self._settings, "contact", ""))
        version = __version__
        if contact:
            return f"ytm-sync/{version} ( {contact} )"
        return f"ytm-sync/{version}"

    def _get_json(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Rate-limited GET returning a decoded JSON object, else raise."""

        self._limiter.acquire()
        url = f"{MUSICBRAINZ_BASE_URL}/{path.lstrip('/')}"
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        getter = self._session.get if self._session is not None else requests.get
        try:
            timeout = self._settings.timeout
            response = getter(
                url,
                params=dict(params or {}),
                headers=headers,
                timeout=timeout,
            )
        except Exception as exc:
            raise MusicBrainzError(f"MusicBrainz request failed for {path}: {exc}") from exc

        status = getattr(response, "status_code", None)
        if status != 200:
            raise MusicBrainzError(f"MusicBrainz returned HTTP {status} for {path}")
        try:
            data = response.json()
        except Exception as exc:
            raise MusicBrainzError(f"MusicBrainz returned invalid JSON for {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise MusicBrainzError(f"MusicBrainz returned a non-object JSON payload for {path}")
        return data

    # -- Low-level queries (may raise MusicBrainzError; enrich catches) ------

    def search_recordings(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Search recordings for a Lucene ``query``; returns raw recording dicts.

        A blank query performs no request and returns ``[]``.  Network, HTTP,
        malformed JSON and malformed payload errors raise :class:`MusicBrainzError`.
        """

        text = str(query or "").strip()
        if not text:
            return []
        try:
            limit_value = int(limit)
        except (TypeError, ValueError) as exc:
            raise MusicBrainzError(f"invalid search limit {limit!r}") from exc
        if limit_value < 1:
            raise MusicBrainzError(f"invalid search limit {limit_value} (must be >= 1)")

        data = self._get_json(
            "recording",
            {"query": text, "fmt": "json", "limit": limit_value},
        )
        recordings = data.get("recordings")
        if not isinstance(recordings, list):
            raise MusicBrainzError(
                "malformed MusicBrainz recording search response: 'recordings' is not a list"
            )
        result = [item for item in recordings if isinstance(item, dict)]
        if recordings and not result:
            raise MusicBrainzError(
                "malformed MusicBrainz recording search response: no recording objects"
            )
        return result

    def get_release_group_tags(self, release_group_id: str) -> tuple[str, ...]:
        """Fetch popular tags for one release group, most popular first.

        The URL is ``/ws/2/release-group/<id>`` with ``inc=tags&fmt=json``.
        Returns at most :data:`RELEASE_GROUP_TAG_LIMIT` names ordered by tag
        count descending then name (deterministic, independent of API order).
        A blank id returns ``()`` without a request; network/HTTP/JSON/shape
        errors raise :class:`MusicBrainzError`.
        """

        rg_id = str(release_group_id or "").strip()
        if not rg_id:
            return ()
        data = self._get_json(
            f"release-group/{quote(rg_id, safe='')}",
            {"inc": "tags", "fmt": "json"},
        )
        group = data.get("release-group")
        if not isinstance(group, Mapping):
            raise MusicBrainzError(
                "malformed MusicBrainz release-group response: missing 'release-group' object"
            )
        tags = group.get("tag-list", [])
        if tags is None:
            return ()
        if not isinstance(tags, list):
            raise MusicBrainzError(
                "malformed MusicBrainz release-group response: 'tag-list' is not a list"
            )
        return _tag_entries(tags)

    # -- Enrichment -----------------------------------------------------------

    @staticmethod
    def _needs_release_group_tags(source: SourceMetadata, match: Any) -> bool:
        """RG tags are fetched only when neither source nor recording has genres."""

        source_genres = [
            genre for genre in (getattr(source, "genres", ()) or ()) if _normalize(genre)
        ]
        if source_genres:
            return False
        recording_genres = [
            genre for genre in (getattr(match, "recording_genres", ()) or ()) if _normalize(genre)
        ]
        if recording_genres:
            return False
        rg_id = _normalize(getattr(match, "release_group_id", ""))
        return bool(rg_id)

    def _fetch_release_group_tags_best_effort(self, release_group_id: str) -> tuple[str, ...]:
        """Fetch RG tags; a failure is logged and treated as "no tags"."""

        rg_id = _normalize(release_group_id)
        if not rg_id:
            return ()
        try:
            return self.get_release_group_tags(rg_id)
        except Exception as exc:
            self._log.warning(
                "MusicBrainz release-group tag lookup failed for %s (continuing without RG genres): %s",
                rg_id,
                exc,
            )
            return ()

    def enrich(self, source: SourceMetadata) -> MusicBrainzEnrichment | None:
        """Enrich one source track with a confident MusicBrainz match.

        Returns ``None`` when enrichment is disabled, there is nothing to
        search for, the recording search fails or returns no acceptable match.
        A failed release-group tag lookup after a successful match is
        best-effort: the enrichment is still returned, with no RG genres.
        This method never raises.
        """

        if not self._settings.enabled:
            return None

        title = _normalize(getattr(source, "title", ""))
        try:
            query = build_recording_query(source)
            if not query:
                self._log.debug("MusicBrainz enrichment skipped: no real title to search for")
                return None
            match_query = _match_query(source)
            recordings = self.search_recordings(query, limit=SEARCH_LIMIT)
            match = choose_match(
                recordings,
                match_query,
                threshold=self._settings.match_threshold,
                preferred_countries=self._settings.preferred_countries,
            )
        except Exception as exc:
            self._log.warning("MusicBrainz enrichment failed for %r: %s", title, exc)
            return None

        if match is None:
            self._log.debug("MusicBrainz: no acceptable match for %r", title)
            return None

        # Genres may be supplemented from the selected recording's chosen
        # release group, but only when neither the source nor the recording
        # already provides genres.  RG lookup failure keeps the match.
        rg_tags: tuple[str, ...] = ()
        if self._needs_release_group_tags(source, match):
            rg_tags = self._fetch_release_group_tags_best_effort(
                str(getattr(match, "release_group_id", "") or "")
            )

        try:
            return enrichment_from_match(match, release_group_tags=rg_tags)
        except Exception as exc:
            self._log.warning("MusicBrainz enrichment mapping failed for %r: %s", title, exc)
            return None
