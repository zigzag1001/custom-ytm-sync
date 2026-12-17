"""MusicBrainz candidate scoring and deterministic release selection.

Pure functions only: no I/O, no env, no MusicBrainz client.  RapidFuzz is used
for text similarity.  The scoring constants below are the complete policy; any
change here is a behaviour change.

Scoring model
-------------

1. **Normalisation** -- both sides are run through ``naming.clean_title``
   (NFKC + YouTube noise removal), NFKD-diacritic-folded, casefolded, ``&``
   expanded to ``and``, apostrophes removed, and all remaining punctuation /
   whitespace collapsed to single spaces.  Similarities are RapidFuzz
   ``fuzz.token_sort_ratio`` in ``0..100`` (word-order insensitive, exact-token
   sensitive: no partial-substring credit for a longer different title).

2. **Gates** (a candidate failing any gate is rejected before scoring):

   * title similarity >= ``TITLE_GATE`` (82.0) when a real artist is credited;
     >= ``TITLE_ONLY_GATE`` (92.0) when the query has no real artist (empty or
     the ``Unknown Artist`` fallback) -- title-only scoring is stricter.
   * primary-artist similarity >= ``ARTIST_GATE`` (75.0) when a real artist is
     credited.  The query's primary (first) artist is compared with the
     candidate recording's primary (first) credited artist.
   * when the query has a non-empty album AND the candidate lists releases:
     best album similarity >= ``ALBUM_GATE`` (80.0).  A same-titled recording
     whose releases all belong to a clearly different album is rejected.
     Candidates with no release information are not album-gated; their
     album-derived fields are simply never applied (``release_aligned`` False
     / no release).

3. **Confidence** -- a weighted mean over the components that are available
   for the candidate (weights renormalised over the available ones):

   ===========  ======  =============================================
   component    weight  available when
   ===========  ======  =============================================
   relevance    0.50    the MB recording carries a numeric ``score``
   title        0.22    always
   artist       0.10    the query has a real credited artist
   album        0.18    query album non-empty and candidate lists releases
   ===========  ======  =============================================

   The MB relevance score is clamped to ``0..100``.  Confidence is rounded to
   two decimals.  Candidates with ``confidence < threshold`` (default 82.0)
   are rejected; a candidate exactly at the threshold passes.

4. **Choice** -- highest confidence wins; ties break deterministically by
   ascending recording id (``str(recording.get("id", ""))``), independent of
   API result order.

Release selection
-----------------

``select_release`` sorts the candidate recording's own releases with this
key, in order:

1. album alignment first when a query album is present: releases whose title
   aligns with the album (similarity >= ``ALBUM_ALIGNMENT_THRESHOLD`` 90.0)
   rank before non-aligning ones;
2. official status (``status`` case-insensitively ``"Official"`` ranks first);
3. preferred-country priority: each release's countries are its top-level
   ``country`` plus every ``release-event-list[].area["iso-3166-1-code-list"]``
   code; the earliest preferred country matched decides (``XW`` before ``US``
   for the default ``("XW", "US")``), releases matching none rank after those
   that match;
4. earliest release date (``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``; missing or
   unparseable dates sort last);
5. ascending release id.

``release_aligned`` is True when the query has no album, or when the selected
release title aligns with the query album (same 90.0 threshold).  Release
derived fields (album/date/label/catalog/release id) are only ever emitted by
``metadata.enrichment_from_match`` when a release is selected and
``release_aligned`` is True; recording-level fields (recording id, ISRC,
artist ids, genres) come from the selected recording regardless, since the
candidate already passed the confidence policy above.

Fallback genres come only from the selected recording's chosen (selected)
release group: ``MatchResult.release_group_id`` is the ``release-group.id`` of
the selected release (never a loop-leftover release from another recording;
a recording with no selected release has ``release_group_id=None``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from rapidfuzz import fuzz

from ..models import UNKNOWN_ARTIST
from .naming import clean_title

__all__ = [
    "ALBUM_ALIGNMENT_THRESHOLD",
    "ALBUM_GATE",
    "ARTIST_GATE",
    "GENRE_LIMIT",
    "MatchQuery",
    "MatchResult",
    "TITLE_GATE",
    "TITLE_ONLY_GATE",
    "album_similarity",
    "albums_align",
    "choose_match",
    "extract_recording_genres",
    "select_release",
]

# --- Scoring constants (documented above; changing these is a policy change) --
TITLE_GATE = 82.0
TITLE_ONLY_GATE = 92.0
ARTIST_GATE = 75.0
ALBUM_GATE = 80.0
ALBUM_ALIGNMENT_THRESHOLD = 90.0

#: Component weights used as a weighted mean; unavailable components are
#: dropped and the remaining weights are renormalised.
WEIGHTS: Mapping[str, float] = {
    "relevance": 0.50,
    "title": 0.22,
    "artist": 0.10,
    "album": 0.18,
}

#: Maximum number of genre tags ever returned (recording genres or RG fallback).
GENRE_LIMIT = 5

_ALBUM_KEYS = ("release-list", "releases")
_APOSTROPHE_RE = re.compile(r"['\u2019\u02bc`]")
_NON_WORD_RE = re.compile(r"[\W_]+")
_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


@dataclass(frozen=True)
class MatchQuery:
    """What the adapter knows about the track it is trying to match."""

    title: str
    artists: tuple[str, ...] = ()
    album: str = ""


@dataclass(frozen=True)
class MatchResult:
    """A confident MusicBrainz match and the deterministic release choice."""

    recording: Mapping[str, Any]  # raw MB recording dict
    release: Mapping[str, Any] | None  # selected preferred release
    release_aligned: bool  # safe to apply release-derived fields
    confidence: float  # 0..100
    title_similarity: float
    artist_similarity: float | None
    album_similarity: float | None
    recording_genres: tuple[str, ...]
    release_group_id: str | None


# ---------------------------------------------------------------------------
# Text normalisation / similarity
# ---------------------------------------------------------------------------


def _normalize_text(text: Any) -> str:
    """Normalise text for fuzzy comparison (see module docstring)."""

    if text is None:
        return ""
    cleaned = clean_title(str(text))
    if not cleaned:
        return ""
    decomposed = unicodedata.normalize("NFKD", cleaned)
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = folded.casefold().replace("&", " and ")
    lowered = _APOSTROPHE_RE.sub("", lowered)
    return _NON_WORD_RE.sub(" ", lowered).strip()


def _ratio(norm_a: str, norm_b: str) -> float:
    if not norm_a or not norm_b:
        return 0.0
    return float(fuzz.token_sort_ratio(norm_a, norm_b))


def _clean_album(album: Any) -> str:
    """Clean an album query the same way source metadata cleans it."""

    if album is None:
        return ""
    return clean_title(str(album)).strip()


def album_similarity(query_album: str, release_title: str) -> float:
    """Rounded similarity (0..100) between a query album and a release title."""

    norm_a = _normalize_text(query_album)
    norm_b = _normalize_text(release_title)
    return round(_ratio(norm_a, norm_b), 2)


def albums_align(query_album: str, release_title: str) -> bool:
    """True when ``release_title`` aligns with ``query_album``.

    An absent/blank/noise-only query album counts as aligned (nothing to
    compare against).  Otherwise the same ``ALBUM_ALIGNMENT_THRESHOLD`` used
    by :func:`select_release` applies.
    """

    norm_a = _normalize_text(query_album)
    if not norm_a:
        return True
    return album_similarity(query_album, release_title) >= ALBUM_ALIGNMENT_THRESHOLD


# ---------------------------------------------------------------------------
# Raw MusicBrainz mapping helpers (tolerant of search JSON and lookup shapes)
# ---------------------------------------------------------------------------


def _sequence(value: Any) -> list[Any]:
    """Materialise a list-like value (list/tuple/other iterable); scalars -> []."""

    if value is None or isinstance(value, (str, bytes, Mapping)):
        return []
    if isinstance(value, Sequence):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return []


def _recording_releases(recording: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The recording's own releases.

    MusicBrainz recording *search* JSON uses ``releases`` while
    ``musicbrainzngs``-style / lookup JSON uses ``release-list``; both are
    accepted.  Only lists attached to this recording are ever returned.
    """

    for key in _ALBUM_KEYS:
        raw = recording.get(key)
        entries = [item for item in _sequence(raw) if isinstance(item, Mapping)]
        if entries:
            return entries
    return []


def _artist_credit_names(recording: Mapping[str, Any]) -> list[str]:
    """Credited artist names in credit order (join phrases ignored)."""

    names: list[str] = []
    credits = recording.get("artist-credit")
    if isinstance(credits, Mapping):
        credits = [credits]
    for entry in _sequence(credits):
        if isinstance(entry, Mapping):
            artist = entry.get("artist")
            name: Any = entry.get("name")
            if not name and isinstance(artist, Mapping):
                name = artist.get("name")
            if not name and isinstance(artist, str):
                name = artist
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        elif isinstance(entry, str):
            # A bare join phrase (" & ", " feat. ") is not an artist name.
            continue
    if not names:
        fallback_artist = recording.get("artist")
        if isinstance(fallback_artist, Mapping):
            name = fallback_artist.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        elif isinstance(fallback_artist, str) and fallback_artist.strip():
            names.append(fallback_artist.strip())
    return names


def _query_primary_artist(query: MatchQuery) -> str:
    for raw in query.artists or ():
        if raw is None:
            continue
        name = str(raw).strip()
        if name:
            return name
    return ""


def _is_real_artist(name: str) -> bool:
    return bool(name) and name.casefold() != UNKNOWN_ARTIST.casefold()


def _mb_score(recording: Mapping[str, Any]) -> float | None:
    raw = recording.get("score")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(100.0, value))


# ---------------------------------------------------------------------------
# Genre extraction (metadata.build also uses this)
# ---------------------------------------------------------------------------


def _genre_entries(value: Any) -> list[tuple[str, float]]:
    """Normalise a genre/tag list into ``(name, weight)`` pairs.

    Accepts lists of MusicBrainz ``{"name": ..., "count": ...}`` mappings,
    lists of plain strings, a single mapping, or a delimited string.  Tag
    lists are ordered by descending weight with a case-insensitive name
    tie-break so the outcome does not depend on API order.
    """

    entries: list[tuple[str, float]] = []

    def add_name(raw_name: Any, raw_count: Any = 0) -> None:
        if raw_name is None:
            return
        name = str(raw_name).strip()
        if not name:
            return
        try:
            count = float(raw_count) if raw_count is not None and not isinstance(raw_count, bool) else 0.0
        except (TypeError, ValueError):
            count = 0.0
        if not math.isfinite(count):
            count = 0.0
        entries.append((name, count))

    def add_mapping(item: Mapping[str, Any]) -> None:
        name = item.get("name")
        if name is None:
            nested = item.get("genre") or item.get("tag")
            if isinstance(nested, Mapping):
                name = nested.get("name")
        add_name(name, item.get("count", 0))

    if isinstance(value, Mapping):
        add_mapping(value)
    elif isinstance(value, str):
        for part in re.split(r"[,;]", value):
            add_name(part, 0)
    else:
        for item in _sequence(value):
            if isinstance(item, Mapping):
                add_mapping(item)
            elif item is not None:
                add_name(item, 0)
    return entries


def _rank_genres(pairs: Iterable[tuple[str, float]], limit: int = GENRE_LIMIT) -> tuple[str, ...]:
    best: dict[str, tuple[str, float]] = {}
    for name, count in pairs:
        key = name.casefold()
        existing = best.get(key)
        if existing is None or count > existing[1]:
            if existing is not None and count == existing[1] and existing[0].casefold() <= name.casefold():
                continue
            best[key] = (name, count)
    ordered = sorted(best.values(), key=lambda pair: (-pair[1], pair[0].casefold(), pair[0]))
    return tuple(name for name, _ in ordered[: max(0, limit)])


def extract_recording_genres(recording: Mapping[str, Any], limit: int = GENRE_LIMIT) -> tuple[str, ...]:
    """Extract the selected recording's own genres/tags, max ``limit``.

    Preference order: MusicBrainz ``genre-list`` (curated genres), then
    ``genres``, then ``tag-list`` / ``tags`` (community tags).  Entries are
    ordered by descending count with a case-insensitive name tie-break; names
    are deduplicated case-insensitively.  Never looks at any release or
    release group -- that fallback is the adapter's job via
    ``release_group_id``.
    """

    for key in ("genre-list", "genres", "tag-list", "tags"):
        raw = recording.get(key)
        if raw is None:
            continue
        pairs = _genre_entries(raw)
        if pairs:
            return _rank_genres(pairs, limit)
    return ()


# ---------------------------------------------------------------------------
# Release selection
# ---------------------------------------------------------------------------


def _release_countries(release: Mapping[str, Any]) -> set[str]:
    """ISO country codes from the top-level ``country`` and release events."""

    codes: set[str] = set()
    country = release.get("country")
    if isinstance(country, str) and country.strip():
        codes.add(country.strip().upper())
    events = release.get("release-event-list")
    if events is None:
        events = release.get("release-events")
    for event in _sequence(events):
        if not isinstance(event, Mapping):
            continue
        area = event.get("area")
        if isinstance(area, Mapping):
            iso = area.get("iso-3166-1-code-list")
            if iso is None:
                iso = area.get("iso-3166-1-codes")
            if isinstance(iso, str):
                iso = [iso]
            for code in _sequence(iso):
                if isinstance(code, str) and code.strip():
                    codes.add(code.strip().upper())
        event_country = event.get("country")
        if isinstance(event_country, str) and event_country.strip():
            codes.add(event_country.strip().upper())
    return codes


def _date_sort_key(value: Any) -> tuple[int, int, int]:
    """Sort key for MB partial dates; earliest first, missing/unparseable last."""

    text = str(value).strip() if value is not None else ""
    match = _DATE_RE.match(text)
    if match is None:
        return (9999, 99, 99)
    year = int(match.group(1))
    month = int(match.group(2) or 0)
    day = int(match.group(3) or 0)
    return (year, month, day)


def _release_title(release: Mapping[str, Any]) -> str:
    title = release.get("title")
    return title.strip() if isinstance(title, str) else ""


def select_release(
    releases: Iterable[Mapping[str, Any]] | None,
    *,
    preferred_album: str | None = None,
    preferred_countries: Sequence[str] = ("XW", "US"),
) -> Mapping[str, Any] | None:
    """Deterministically choose the preferred release for one recording.

    Sort order (see module docstring): album alignment (when
    ``preferred_album`` is non-empty after cleaning), official status,
    preferred-country priority (top-level ``country`` + release-event ISO
    codes), earliest date, ascending release id.  Returns the original
    release mapping, or ``None`` when there are no releases.  Never mutates
    its inputs and never depends on the input order except as a last resort
    for releases sharing every key (same id).
    """

    items = [item for item in _sequence(releases) if isinstance(item, Mapping)]
    if not items:
        return None

    album_norm = _normalize_text(preferred_album or "")
    countries: list[str] = []
    for raw in preferred_countries or ():
        code = str(raw).strip().upper()
        if code and code not in countries:
            countries.append(code)

    best: Mapping[str, Any] | None = None
    best_key: tuple[Any, ...] | None = None
    for index, release in enumerate(items):
        aligned_rank = 0
        if album_norm:
            release_norm = _normalize_text(_release_title(release))
            similarity = round(_ratio(album_norm, release_norm), 2)
            aligned_rank = 0 if similarity >= ALBUM_ALIGNMENT_THRESHOLD else 1
        status = release.get("status")
        official_rank = 0 if isinstance(status, str) and status.strip().casefold() == "official" else 1
        release_countries = _release_countries(release)
        country_rank = len(countries)
        for rank, code in enumerate(countries):
            if code in release_countries:
                country_rank = rank
                break
        date_key = _date_sort_key(release.get("date"))
        release_id = str(release.get("id") or "")
        key: tuple[Any, ...] = (aligned_rank, official_rank, country_rank, date_key, release_id, index)
        if best_key is None or key < best_key:
            best_key = key
            best = release
    return best


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------


def _release_group_id(recording: Mapping[str, Any], release: Mapping[str, Any] | None) -> str | None:
    """Release-group id of the chosen release (never of a different release)."""

    if release is not None:
        for key in ("release-group", "release_group"):
            group = release.get(key)
            if isinstance(group, Mapping):
                group_id = group.get("id")
                if group_id is not None and str(group_id).strip():
                    return str(group_id).strip()
    # No selected release -> no chosen release group.  A recording-level
    # release-group field is only accepted when the recording itself carries
    # it; no other release's group is ever consulted.
    group = recording.get("release-group")
    if release is not None and isinstance(group, Mapping):
        group_id = group.get("id")
        if group_id is not None and str(group_id).strip():
            return str(group_id).strip()
    return None


def choose_match(
    recordings: Iterable[Mapping[str, Any]] | None,
    query: MatchQuery,
    *,
    threshold: float = 82.0,
    preferred_countries: Sequence[str] = ("XW", "US"),
) -> MatchResult | None:
    """Score MusicBrainz recording candidates and return the best confident match.

    Returns ``None`` when no candidate passes the title/artist/album gates and
    the confidence threshold.  See the module docstring for the exact constants
    and formula.  ``threshold`` defaults to 82.0; a candidate exactly at the
    threshold passes.  Ties break by ascending recording id.
    """

    if recordings is None or query is None:
        return None
    query_title_norm = _normalize_text(query.title)
    if not query_title_norm:
        return None

    query_artist = _query_primary_artist(query)
    title_only = not _is_real_artist(query_artist)
    query_artist_norm = "" if title_only else _normalize_text(query_artist)
    title_gate = TITLE_ONLY_GATE if title_only else TITLE_GATE

    query_album_clean = _clean_album(query.album)
    query_album_norm = _normalize_text(query_album_clean) if query_album_clean else ""

    best_result: MatchResult | None = None
    best_confidence = -1.0
    best_id = ""

    try:
        candidates = iter(recordings)
    except TypeError:
        return None

    for recording in candidates:
        if not isinstance(recording, Mapping):
            continue
        recording_id = str(recording.get("id") or "")

        recording_title = recording.get("title")
        recording_title_norm = _normalize_text(recording_title if isinstance(recording_title, str) else "")
        title_similarity = round(_ratio(query_title_norm, recording_title_norm), 2)
        if title_similarity < title_gate:
            continue

        artist_similarity: float | None = None
        if not title_only:
            credit_names = _artist_credit_names(recording)
            candidate_artist_norm = _normalize_text(credit_names[0]) if credit_names else ""
            artist_similarity = round(_ratio(query_artist_norm, candidate_artist_norm), 2)
            if artist_similarity < ARTIST_GATE:
                continue

        releases = _recording_releases(recording)
        album_similarity_value: float | None = None
        if query_album_norm and releases:
            scores: list[float] = []
            for release in releases:
                title = _release_title(release)
                if not title:
                    continue
                scores.append(round(_ratio(query_album_norm, _normalize_text(title)), 2))
            if scores:
                album_similarity_value = max(scores)
                if album_similarity_value < ALBUM_GATE:
                    continue

        relevance = _mb_score(recording)
        components: dict[str, float] = {"title": title_similarity}
        if relevance is not None:
            components["relevance"] = relevance
        if artist_similarity is not None:
            components["artist"] = artist_similarity
        if album_similarity_value is not None:
            components["album"] = album_similarity_value
        total_weight = sum(WEIGHTS[name] for name in components)
        if total_weight <= 0:
            continue
        confidence = round(sum(WEIGHTS[name] * value for name, value in components.items()) / total_weight, 2)
        if confidence < threshold:
            continue

        if confidence < best_confidence:
            continue
        if confidence == best_confidence and best_result is not None:
            # Deterministic tie-break: ascending recording id.
            if recording_id >= best_id:
                continue

        release = select_release(
            releases,
            preferred_album=query_album_clean or None,
            preferred_countries=preferred_countries,
        )
        if query_album_clean:
            release_aligned = release is not None and albums_align(
                query_album_clean, _release_title(release)
            )
        else:
            # No query album: nothing to misalign; a selected release may be
            # applied (a missing release is still gated in enrichment).
            release_aligned = True

        best_result = MatchResult(
            recording=recording,
            release=release,
            release_aligned=release_aligned,
            confidence=confidence,
            title_similarity=title_similarity,
            artist_similarity=artist_similarity,
            album_similarity=album_similarity_value,
            recording_genres=extract_recording_genres(recording),
            release_group_id=_release_group_id(recording, release),
        )
        best_confidence = confidence
        best_id = recording_id

    return best_result
