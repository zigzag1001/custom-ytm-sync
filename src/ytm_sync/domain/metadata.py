"""Source metadata extraction and the enrichment -> resolved precedence policy.

Three pure steps:

1. :func:`build_source_metadata` turns a yt-dlp info mapping into an immutable
   :class:`~ytm_sync.models.SourceMetadata`.  YouTube-sourced title and
   credited artists are authoritative; missing title/artist get their safe
   fallbacks (``Unknown Title`` / ``Unknown Artist``).  The album is cleaned
   but may stay empty so a confident MusicBrainz release can fill it.
2. :func:`enrichment_from_match` turns a :class:`MatchResult` into a
   :class:`~ytm_sync.models.MusicBrainzEnrichment`.  Recording-level fields
   (recording id, ISRC, artist ids, genres) always come from the selected
   recording.  Release-derived fields (release id, label, catalog number,
   album, date) are emitted only when a release was selected **and**
   ``match.release_aligned`` is true.  Genres are the recording's own genres,
   else the supplied release-group tags of the chosen release group, at most
   five and deterministically ordered.
3. :func:`resolve_metadata` applies the field-level precedence policy and
   records provenance.  Title and artists are always YouTube/fallback and are
   never overwritten.  Non-empty source album/date are preserved; MusicBrainz
   only fills missing album/date/genres.  ``album_artist`` is the explicit
   source album artist or the primary artist.  Description and comment
   (source URL) are YouTube-sourced.  MB identifiers / ISRC / label / catalog
   number / release id come from the (already release-policy-filtered)
   enrichment.  Provenance values are ``"youtube"``, ``"musicbrainz"``,
   ``"fallback"`` or ``"missing"``, one per resolved field.

The enrichment object is assumed to have been produced by
:func:`enrichment_from_match` (or to follow the same gating rules): the
resolver applies whatever non-empty values it carries to fields the source
left empty, and never lets it overwrite a non-empty source value.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from ..models import (
    UNKNOWN_ALBUM,
    UNKNOWN_ARTIST,
    UNKNOWN_TITLE,
    MusicBrainzEnrichment,
    ResolvedMetadata,
    SourceMetadata,
)
from .naming import clean_title, strip_artist_prefix
from .release_policy import (
    GENRE_LIMIT,
    MatchQuery,
    MatchResult,
    extract_recording_genres,
)

__all__ = [
    "MatchQuery",
    "MatchResult",
    "build_match_query",
    "build_source_metadata",
    "enrichment_from_match",
    "match_query_for_source",
    "resolve_metadata",
]

CANONICAL_WATCH_URL = "https://www.youtube.com/watch?v={video_id}"

_ARTIST_SPLIT_RE = re.compile(r"\s*[,;&]\s*")
_TOPIC_SUFFIX_RE = re.compile(r"\s*-\s*Topic\s*$", re.IGNORECASE)
_GENRE_SPLIT_RE = re.compile(r"\s*[,;]\s*")


# ---------------------------------------------------------------------------
# Small extraction helpers
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    """Best-effort scalar -> str (None -> "", strings unchanged)."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _dedupe(values: Sequence[str], *, casefold: bool = False) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        name = raw.strip()
        if not name:
            continue
        key = name.casefold() if casefold else name
        if key in seen:
            continue
        seen.add(key)
        result.append(name)
    return tuple(result)


def _split_artists_string(text: str) -> list[str]:
    return [part.strip() for part in _ARTIST_SPLIT_RE.split(text) if part.strip()]


def _extract_artists(info: Mapping[str, Any]) -> tuple[str, ...]:
    """``info.artists`` -> split ``info.artist`` -> uploader minus ``- Topic`` -> fallback."""

    names: list[str] = []

    raw_artists = info.get("artists")
    if isinstance(raw_artists, str):
        names.extend(_split_artists_string(raw_artists))
    elif isinstance(raw_artists, Mapping):
        raw_artists = [raw_artists]
    if isinstance(raw_artists, (list, tuple)):
        for item in raw_artists:
            if item is None:
                continue
            if isinstance(item, Mapping):
                candidate: Any = item.get("name")
                if not candidate:
                    nested = item.get("artist")
                    if isinstance(nested, Mapping):
                        candidate = nested.get("name")
                    elif isinstance(nested, str):
                        candidate = nested
                name = _text(candidate).strip()
                if name:
                    names.append(name)
            else:
                name = _text(item).strip()
                if name:
                    names.append(name)

    if not names:
        raw_artist = info.get("artist")
        if isinstance(raw_artist, str):
            names.extend(_split_artists_string(raw_artist))
        elif isinstance(raw_artist, (list, tuple)):
            for item in raw_artist:
                if item is None:
                    continue
                if isinstance(item, Mapping):
                    name = _text(item.get("name")).strip()
                else:
                    name = _text(item).strip()
                if name:
                    names.append(name)

    if not names:
        uploader = _text(info.get("uploader")).strip()
        if uploader:
            uploader = _TOPIC_SUFFIX_RE.sub("", uploader).strip()
            if uploader:
                names.append(uploader)

    deduped = _dedupe(names)
    return deduped if deduped else (UNKNOWN_ARTIST,)


def _extract_genres(info: Mapping[str, Any]) -> tuple[str, ...]:
    values: list[str] = []

    def add(raw: Any) -> None:
        if raw is None:
            return
        if isinstance(raw, Mapping):
            name = _text(raw.get("name")).strip()
            if name:
                values.append(name)
            return
        text = _text(raw).strip()
        if not text:
            return
        parts = _GENRE_SPLIT_RE.split(text) if ("," in text or ";" in text) else [text]
        for part in parts:
            part = part.strip()
            if part:
                values.append(part)

    raw_genres = info.get("genres")
    if isinstance(raw_genres, (list, tuple)):
        for item in raw_genres:
            add(item)
    else:
        add(raw_genres)

    if not values:
        raw_genre = info.get("genre")
        if isinstance(raw_genre, (list, tuple)):
            for item in raw_genre:
                add(item)
        else:
            add(raw_genre)

    return _dedupe(values, casefold=True)


def _normalize_date(value: Any) -> str:
    """Normalise yt-dlp/MB date values to ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``."""

    text = _text(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"\d{8}", text):
        return f"{text[0:4]}-{text[4:6]}-{text[6:8]}"
    if re.fullmatch(r"\d{6}", text):
        return f"{text[0:4]}-{text[4:6]}"
    return text


def _extract_date(info: Mapping[str, Any]) -> str:
    """Prefer an explicit release date, then release year, then upload date."""

    release_date = _normalize_date(info.get("release_date"))
    if release_date:
        return release_date
    release_year = info.get("release_year")
    if release_year is not None and not isinstance(release_year, bool):
        year_text = _normalize_date(release_year)
        if year_text:
            return year_text
    upload_date = _normalize_date(info.get("upload_date"))
    if upload_date:
        return upload_date
    return ""


def _number_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)) and value == 0:
        return ""
    text = _text(value).strip()
    if text.casefold() in {"none", "0", "0.0"}:
        return ""
    return text


def _extract_optional_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return _text(value).strip()


# ---------------------------------------------------------------------------
# 1. Source metadata from the downloaded YouTube entry
# ---------------------------------------------------------------------------


def build_source_metadata(
    info: Mapping[str, Any],
    *,
    playlist_id: str = "",
    source_url: str = "",
) -> SourceMetadata:
    """Extract authoritative YouTube metadata from a yt-dlp info mapping.

    * artists: ``info.artists``; else ``info.artist`` split on comma/semicolon/
      ampersand; else ``uploader`` minus a `` - Topic`` suffix; else
      ``Unknown Artist``.
    * title: ``clean_title(info.title)`` then ``strip_artist_prefix``; empty
      results become ``Unknown Title``.
    * album: ``clean_title(info.album)``; when that is empty, the cleaned
      ``info.playlist_title`` (legacy compatibility: playlist/album items may
      carry their album only as the playlist title); otherwise stays empty so
      that a confident MusicBrainz release can fill it.
    * album_artist: explicit ``info.album_artist`` else the primary artist.
    * date: ``release_date``, else ``release_year``, else ``upload_date``
      (``YYYYMMDD`` normalised to ``YYYY-MM-DD``).
    * genres: ``info.genres`` else ``info.genre``; deduplicated.
    * source URL: explicit ``source_url`` argument, else ``info.webpage_url``,
      else the canonical ``https://www.youtube.com/watch?v=<id>`` URL.
    * ``playlist_id`` argument overrides ``info.playlist_id`` when non-empty.
    * YouTube fields: id, channel id, playlist id, view count, like count.
    """

    mapping: Mapping[str, Any] = info if isinstance(info, Mapping) else {}

    artists = _extract_artists(mapping)

    raw_title = _text(mapping.get("title")).strip()
    title = clean_title(raw_title)
    if title:
        title = strip_artist_prefix(title, artists).strip()
    if not title:
        title = UNKNOWN_TITLE

    # Legacy-compatible album precedence: ``info.album``, else the cleaned
    # ``info.playlist_title``, else empty (so a confident MB release can fill).
    album = clean_title(_text(mapping.get("album"))).strip()
    if not album:
        album = clean_title(_text(mapping.get("playlist_title"))).strip()

    raw_album_artist = _text(mapping.get("album_artist")).strip()
    album_artist = raw_album_artist or artists[0]

    video_id = _text(mapping.get("id")).strip()

    url_override = _text(source_url).strip()
    if url_override:
        effective_url = url_override
    else:
        effective_url = _text(mapping.get("webpage_url")).strip()
        if not effective_url and video_id:
            effective_url = CANONICAL_WATCH_URL.format(video_id=video_id)

    playlist_override = _text(playlist_id).strip()
    effective_playlist_id = playlist_override or _text(mapping.get("playlist_id")).strip()

    return SourceMetadata(
        title=title,
        artists=artists,
        album=album,
        album_artist=album_artist,
        date=_extract_date(mapping),
        track_number=_number_text(mapping.get("track_number")),
        disc_number=_number_text(mapping.get("disc_number")),
        genres=_extract_genres(mapping),
        description=_text(mapping.get("description")).strip(),
        source_url=effective_url,
        youtube_id=video_id,
        youtube_channel_id=_text(mapping.get("channel_id")).strip(),
        youtube_playlist_id=effective_playlist_id,
        youtube_view_count=_extract_optional_text(mapping.get("view_count")),
        youtube_like_count=_extract_optional_text(mapping.get("like_count")),
    )


def build_match_query(source: SourceMetadata) -> MatchQuery:
    """Build the MusicBrainz :class:`MatchQuery` for a source track.

    Title and credited artists are passed through; the album is included only
    when non-empty.  (The adapter may construct ``MatchQuery`` directly with
    the same rule; ``match_query_for_source`` is an alias for convenience.)
    """

    artists = tuple(
        name for name in (_text(raw).strip() for raw in (source.artists or ())) if name
    )
    album = _text(source.album).strip()
    return MatchQuery(title=_text(source.title).strip(), artists=artists, album=album)


#: Alias kept for adapters that prefer a source-oriented name.
match_query_for_source = build_match_query


# ---------------------------------------------------------------------------
# 2. Enrichment from a confident match (release-policy gated)
# ---------------------------------------------------------------------------


def _extract_isrc(recording: Mapping[str, Any]) -> str:
    raw = recording.get("isrc-list")
    if raw is None:
        raw = recording.get("isrcs")
    if raw is None:
        raw = recording.get("isrc")
    if isinstance(raw, str):
        raw = [raw]
    for item in raw if isinstance(raw, (list, tuple)) else ():
        if isinstance(item, Mapping):
            candidate = item.get("isrc") or item.get("value") or item.get("id")
        else:
            candidate = item
        text = _text(candidate).strip()
        if text:
            return text
    return ""


def _extract_artist_ids(recording: Mapping[str, Any]) -> tuple[str, ...]:
    credits = recording.get("artist-credit")
    if isinstance(credits, Mapping):
        credits = [credits]
    ids: list[str] = []
    if isinstance(credits, (list, tuple)):
        for entry in credits:
            if not isinstance(entry, Mapping):
                continue
            artist = entry.get("artist")
            artist_id: Any = None
            if isinstance(artist, Mapping):
                artist_id = artist.get("id")
            elif isinstance(artist, str):
                continue
            if artist_id is None:
                artist_id = entry.get("artist-id") or entry.get("artist_id")
            text = _text(artist_id).strip()
            if text and text not in ids:
                ids.append(text)
    return tuple(ids)


def _release_label_info(release: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(label, catalog_number)`` from a release's label-info list."""

    infos = release.get("label-info-list")
    if infos is None:
        infos = release.get("label-info")
    if isinstance(infos, Mapping):
        infos = [infos]
    label = ""
    catalog = ""
    if isinstance(infos, (list, tuple)):
        for item in infos:
            if not isinstance(item, Mapping):
                continue
            label_value = item.get("label")
            name = ""
            if isinstance(label_value, Mapping):
                name = _text(label_value.get("name")).strip()
            elif isinstance(label_value, str):
                name = label_value.strip()
            if not name:
                name = _text(item.get("label-name") or item.get("label_name")).strip()
            if not label and name:
                label = name
            cat = _text(item.get("catalog-number") or item.get("catalog_number")).strip()
            if not catalog and cat:
                catalog = cat
            if label and catalog:
                break
    return label, catalog


def enrichment_from_match(
    match: MatchResult,
    *,
    release_group_tags: Sequence[str] = (),
) -> MusicBrainzEnrichment:
    """Convert a confident :class:`MatchResult` into a filtered enrichment.

    * recording id / ISRC / artist ids / genres always come from the selected
      recording (``match.recording`` / ``match.recording_genres``);
    * release id / label / catalog number / album / date are emitted only when
      ``match.release`` exists and ``match.release_aligned`` is true;
    * genres = recording genres, else ``release_group_tags`` (tags of the
      selected recording's chosen release group), at most five, deduplicated
      and deterministic;
    * ``release_aligned`` is true only when a release was actually selected
      and aligned (so no release-derived field is ever attributed to an
      unaligned match).
    """

    recording: Mapping[str, Any] = match.recording if isinstance(match.recording, Mapping) else {}

    recording_id = _text(recording.get("id")).strip()
    isrc = _extract_isrc(recording)
    artist_ids = _extract_artist_ids(recording)

    recorded_genres = _dedupe([_text(name) for name in (match.recording_genres or ())], casefold=True)
    if not recorded_genres:
        recorded_genres = extract_recording_genres(recording)
    if recorded_genres:
        genres = recorded_genres[:GENRE_LIMIT]
    else:
        fallback = _dedupe([_text(name) for name in (release_group_tags or ())], casefold=True)
        genres = fallback[:GENRE_LIMIT]

    release = match.release
    aligned = bool(match.release_aligned)
    use_release = release is not None and aligned
    release_id = ""
    label = ""
    catalog_number = ""
    album = ""
    date = ""
    if use_release and isinstance(release, Mapping):
        release_id = _text(release.get("id")).strip()
        label, catalog_number = _release_label_info(release)
        album = _text(release.get("title")).strip()
        date = _normalize_date(release.get("date"))

    try:
        confidence = float(match.confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return MusicBrainzEnrichment(
        recording_id=recording_id,
        release_id=release_id,
        artist_ids=artist_ids,
        isrc=isrc,
        label=label,
        catalog_number=catalog_number,
        album=album,
        date=date,
        genres=genres,
        confidence=confidence,
        release_aligned=use_release,
    )


# ---------------------------------------------------------------------------
# 3. Precedence policy: source + optional enrichment -> resolved metadata
# ---------------------------------------------------------------------------


def resolve_metadata(
    source: SourceMetadata,
    enrichment: MusicBrainzEnrichment | None = None,
) -> ResolvedMetadata:
    """Resolve final metadata with explicit field precedence and provenance.

    Precedence (see module docstring): title/artists always source/fallback;
    album/date = non-empty source, else non-empty enrichment, else empty;
    album_artist = non-empty source album artist, else primary artist;
    genres = non-empty source genres, else enrichment genres (max 5), else
    empty; track/disc numbers and description/comment = source only;
    YouTube fields = source; MB recording id / release id / artist ids /
    ISRC / label / catalog = enrichment.  Provenance values are ``youtube``,
    ``musicbrainz``, ``fallback`` or ``missing``.  Never mutates its inputs.
    """

    enr: MusicBrainzEnrichment | None = enrichment if isinstance(enrichment, MusicBrainzEnrichment) else None

    # --- title / artists: authoritative YouTube values, never overwritten ---
    raw_title = _text(source.title).strip()
    if raw_title:
        title = raw_title
        title_provenance = "fallback" if raw_title == UNKNOWN_TITLE else "youtube"
    else:
        title = UNKNOWN_TITLE
        title_provenance = "fallback"

    raw_artists = tuple(
        name for name in (_text(raw).strip() for raw in (source.artists or ())) if name
    )
    if raw_artists:
        artists = raw_artists
        artists_provenance = (
            "fallback" if raw_artists == (UNKNOWN_ARTIST,) else "youtube"
        )
    else:
        artists = (UNKNOWN_ARTIST,)
        artists_provenance = "fallback"
    primary_artist = artists[0]

    # --- album: source preserved, MB fills only when missing ---
    source_album = _text(source.album).strip()
    mb_album = _text(enr.album).strip() if enr is not None else ""
    if source_album:
        album, album_provenance = source_album, "youtube"
    elif mb_album:
        album, album_provenance = mb_album, "musicbrainz"
    else:
        album, album_provenance = "", "missing"

    # --- album artist: explicit source value, else primary artist ---
    source_album_artist = _text(source.album_artist).strip()
    if source_album_artist:
        album_artist = source_album_artist
        if source_album_artist == UNKNOWN_ARTIST and artists_provenance == "fallback":
            album_artist_provenance = "fallback"
        else:
            album_artist_provenance = "youtube"
    else:
        album_artist = primary_artist
        album_artist_provenance = "fallback" if artists_provenance == "fallback" else "youtube"

    # --- date: source preserved, MB fills only when missing ---
    source_date = _text(source.date).strip()
    mb_date = _text(enr.date).strip() if enr is not None else ""
    if source_date:
        date, date_provenance = source_date, "youtube"
    elif mb_date:
        date, date_provenance = mb_date, "musicbrainz"
    else:
        date, date_provenance = "", "missing"

    # --- track / disc: source only ---
    track_number = _text(source.track_number).strip()
    disc_number = _text(source.disc_number).strip()

    # --- genres: source preserved, else MB, max GENRE_LIMIT from MB ---
    source_genres = _dedupe([_text(name) for name in (source.genres or ())], casefold=True)
    mb_genres = (
        _dedupe([_text(name) for name in (enr.genres or ())], casefold=True)[:GENRE_LIMIT]
        if enr is not None
        else ()
    )
    if source_genres:
        genres, genres_provenance = source_genres, "youtube"
    elif mb_genres:
        genres, genres_provenance = mb_genres, "musicbrainz"
    else:
        genres, genres_provenance = (), "missing"

    # --- description / comment: YouTube only ---
    description = _text(source.description).strip()
    comment = _text(source.source_url).strip()

    # --- YouTube provenance fields ---
    youtube_fields = {
        "youtube_id": _text(source.youtube_id).strip(),
        "youtube_channel_id": _text(source.youtube_channel_id).strip(),
        "youtube_playlist_id": _text(source.youtube_playlist_id).strip(),
        "youtube_view_count": _text(source.youtube_view_count).strip(),
        "youtube_like_count": _text(source.youtube_like_count).strip(),
    }

    # --- MusicBrainz identifiers / enrichment fields ---
    if enr is not None:
        mb_recording_id = _text(enr.recording_id).strip()
        mb_release_id = _text(enr.release_id).strip()
        mb_artist_ids = _dedupe([_text(name) for name in (enr.artist_ids or ())])
        isrc = _text(enr.isrc).strip()
        label = _text(enr.label).strip()
        catalog_number = _text(enr.catalog_number).strip()
    else:
        mb_recording_id = ""
        mb_release_id = ""
        mb_artist_ids = ()
        isrc = ""
        label = ""
        catalog_number = ""

    provenance: dict[str, str] = {
        "title": title_provenance,
        "artists": artists_provenance,
        "album": album_provenance,
        "album_artist": album_artist_provenance,
        "date": date_provenance,
        "track_number": "youtube" if track_number else "missing",
        "disc_number": "youtube" if disc_number else "missing",
        "genres": genres_provenance,
        "description": "youtube" if description else "missing",
        "comment": "youtube" if comment else "missing",
    }
    for key, value in youtube_fields.items():
        provenance[key] = "youtube" if value else "missing"
    for key, value in (
        ("mb_recording_id", mb_recording_id),
        ("mb_release_id", mb_release_id),
        ("mb_artist_ids", mb_artist_ids),
        ("isrc", isrc),
        ("label", label),
        ("catalog_number", catalog_number),
    ):
        provenance[key] = "musicbrainz" if value else "missing"

    return ResolvedMetadata(
        title=title,
        artists=artists,
        album=album,
        album_artist=album_artist,
        date=date,
        track_number=track_number,
        disc_number=disc_number,
        genres=genres,
        description=description,
        comment=comment,
        youtube_id=youtube_fields["youtube_id"],
        youtube_channel_id=youtube_fields["youtube_channel_id"],
        youtube_playlist_id=youtube_fields["youtube_playlist_id"],
        youtube_view_count=youtube_fields["youtube_view_count"],
        youtube_like_count=youtube_fields["youtube_like_count"],
        mb_recording_id=mb_recording_id,
        mb_release_id=mb_release_id,
        mb_artist_ids=mb_artist_ids,
        isrc=isrc,
        label=label,
        catalog_number=catalog_number,
        provenance=provenance,
    )
