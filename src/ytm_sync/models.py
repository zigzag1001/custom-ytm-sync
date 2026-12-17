"""Shared, dependency-free data types used by the domain, services and adapters.

Keeping these in one place lets the pure domain and every adapter agree on
shapes without importing yt-dlp, requests, mutagen or sqlite3 into the domain.
Timestamps are timezone-aware UTC datetimes.  Relative library paths are
POSIX-style strings (``Artist/Album/Artist - Title.opus``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

DEFAULT_LIBRARY_ID = "default"

UNKNOWN_ARTIST = "Unknown Artist"
UNKNOWN_ALBUM = "Unknown"
UNKNOWN_TITLE = "Unknown Title"

UNAVAILABLE_SENTINEL = "UNAVAILABLE"

# Audio suffixes that can appear in a library.  The sync owns Opus output, but
# legacy backfill / playlist tagging also understands the other common formats.
AUDIO_EXTENSIONS = frozenset({".opus", ".flac", ".mp3", ".m4a", ".ogg", ".wav"})

# Suffixes that yt-dlp may leave in staging before we transcode to Opus.
DOWNLOAD_AUDIO_EXTENSIONS = frozenset(
    {".opus", ".webm", ".m4a", ".mp3", ".ogg", ".flac", ".wav", ".aac", ".mp4"}
)

ARTWORK_SOURCE_COVER_ART_ARCHIVE = "cover_art_archive"
ARTWORK_SOURCE_YOUTUBE = "youtube_thumbnail"
ARTWORK_SOURCE_NONE = "none"


class ItemState(StrEnum):
    """State of a YouTube video in one library (one root)."""

    READY = "ready"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"
    RETRYABLE_FAILURE = "retryable_failure"
    LOCAL_FAILURE = "local_failure"
    TOMBSTONED = "tombstoned"
    LEGACY = "legacy"


class SourceKind(StrEnum):
    PLAYLIST = "playlist"
    ALBUM = "album"
    TRACK = "track"


class FailureCategory(StrEnum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    LOCAL = "local"


class OutcomeKind(StrEnum):
    SAVED = "saved"
    RECOVERED = "recovered"
    WOULD_DOWNLOAD = "would_download"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    RETRYABLE_FAILURE = "retryable_failure"
    LOCAL_FAILURE = "local_failure"
    TOMBSTONED = "tombstoned"
    FAILED = "failed"


class WorkKind(StrEnum):
    SYNC_REQUEST = "sync_request"
    DELETE = "delete"


class WorkStatus(StrEnum):
    PENDING = "pending"
    SERVER_REMOVED = "server_removed"
    DONE = "done"


class ReplaygainStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class LibraryItem:
    """Latest known state of one (library, video) identity."""

    video_id: str
    state: ItemState
    library_id: str = DEFAULT_LIBRARY_ID
    unavailable_reason: str | None = None
    retry_category: str | None = None
    last_error: str | None = None
    attempt_count: int = 0
    next_retry_at: datetime | None = None
    unavailable_at: datetime | None = None
    unavailable_checked_at: datetime | None = None
    state_changed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class LocalFile:
    """The authoritative local path (and facts) for a video in a library.

    A row can outlive the physical file while an item is ``missing`` or being
    repaired; that keeps the published path frozen.  Tombstoned items do not
    have a local-file row.
    """

    video_id: str
    relative_path: str
    library_id: str = DEFAULT_LIBRARY_ID
    format: str = "opus"
    size_bytes: int | None = None
    mtime_ns: int | None = None
    tagged_at: datetime | None = None
    artwork_embedded: bool = False
    artwork_source: str | None = None
    published_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Tombstone:
    """Durable, explicit user intent that a video stays out of a library."""

    video_id: str
    tombstoned_at: datetime
    reason: str = "navidrome_delete"
    relative_path: str | None = None
    library_id: str = DEFAULT_LIBRARY_ID


@dataclass(frozen=True, slots=True)
class SourceRecord:
    id: int
    kind: SourceKind
    youtube_id: str
    url: str
    title: str
    active: bool = True
    origin: str = "urls_txt"
    config: Mapping[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_refreshed_at: datetime | None = None
    last_error: str | None = None
    library_id: str = DEFAULT_LIBRARY_ID


@dataclass(frozen=True, slots=True)
class SourceMember:
    source_id: int
    position: int
    video_id: str


@dataclass(frozen=True, slots=True)
class PendingWork:
    """Durable control work: a coalesced sync request or a delete intent/cleanup."""

    id: int
    kind: WorkKind
    dedupe_key: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    status: WorkStatus = WorkStatus.PENDING
    attempts: int = 0
    run_id: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_error: str | None = None
    library_id: str = DEFAULT_LIBRARY_ID


@dataclass(frozen=True, slots=True)
class PublishJournalEntry:
    """Write-ahead record for the narrow window between publish and DB commit."""

    video_id: str
    relative_path: str
    run_id: str
    created_at: datetime | None = None
    library_id: str = DEFAULT_LIBRARY_ID


@dataclass(frozen=True, slots=True)
class ReplaygainRecord:
    """Per-root ReplayGain ledger row (tracks files, including external ones).

    ``size_bytes``/``mtime_ns`` are the file facts after the last ReplayGain
    pass; a matching ``ok`` row means the file does not need scanning again.
    """

    relative_path: str
    size_bytes: int
    mtime_ns: int
    status: str = ReplaygainStatus.OK.value
    library_id: str = DEFAULT_LIBRARY_ID
    scanned_at: datetime | None = None
    last_error: str | None = None


# ---------------------------------------------------------------------------
# Source / download / media value objects shared with adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ListedEntry:
    """One flat playlist entry (or the single entry of a track source)."""

    video_id: str
    url: str = ""
    title: str = ""
    availability: str | None = None


@dataclass(frozen=True, slots=True)
class SourceListing:
    """Result of inspecting a URL in flat mode."""

    kind: SourceKind
    youtube_id: str
    title: str
    url: str
    entries: tuple[ListedEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class DownloadedTrack:
    """Raw artifacts yt-dlp placed in a staging directory."""

    video_id: str
    info: Mapping[str, Any] = field(repr=False)
    audio_path: Path
    thumbnail_path: Path | None = None
    info_json_path: Path | None = None


@dataclass(frozen=True, slots=True)
class AudioInfo:
    """Best-effort facts read from an audio file; never raises in the adapter."""

    youtube_id: str = ""
    title: str = ""
    artists: tuple[str, ...] = ()
    duration_seconds: int = -1
    has_artwork: bool = False
    readable: bool = False


@dataclass(frozen=True, slots=True)
class Artwork:
    data: bytes = field(repr=False)
    mime_type: str
    source: str


# ---------------------------------------------------------------------------
# Metadata value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    """Cleaned metadata derived from the downloaded YouTube entry.

    These values are the authoritative YouTube-sourced fields.  ``album`` may
    be empty so that a confident MusicBrainz release can fill it.  Missing
    artist/title already carry their safe fallbacks.
    """

    title: str
    artists: tuple[str, ...]
    album: str = ""
    album_artist: str = ""
    date: str = ""
    track_number: str = ""
    disc_number: str = ""
    genres: tuple[str, ...] = ()
    description: str = ""
    source_url: str = ""
    youtube_id: str = ""
    youtube_channel_id: str = ""
    youtube_playlist_id: str = ""
    youtube_view_count: str = ""
    youtube_like_count: str = ""


@dataclass(frozen=True, slots=True)
class MusicBrainzEnrichment:
    """A confident MusicBrainz match, already filtered by release policy.

    Unknown/empty values mean "not provided"; the metadata resolver never
    lets an enrichment overwrite a non-empty source field, and only uses
    release-derived fields when the release policy allowed it.
    """

    recording_id: str = ""
    release_id: str = ""
    artist_ids: tuple[str, ...] = ()
    isrc: str = ""
    label: str = ""
    catalog_number: str = ""
    album: str = ""
    date: str = ""
    genres: tuple[str, ...] = ()
    confidence: float = 0.0
    release_aligned: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedMetadata:
    """Final metadata used for naming and tagging, with field provenance."""

    title: str
    artists: tuple[str, ...]
    album: str
    album_artist: str
    date: str
    track_number: str
    disc_number: str
    genres: tuple[str, ...]
    description: str
    comment: str
    youtube_id: str
    youtube_channel_id: str
    youtube_playlist_id: str
    youtube_view_count: str
    youtube_like_count: str
    mb_recording_id: str = ""
    mb_release_id: str = ""
    mb_artist_ids: tuple[str, ...] = ()
    isrc: str = ""
    label: str = ""
    catalog_number: str = ""
    provenance: Mapping[str, str] = field(default_factory=dict)

    @property
    def primary_artist(self) -> str:
        return self.artists[0] if self.artists else UNKNOWN_ARTIST

    @property
    def artists_display(self) -> str:
        return ", ".join(self.artists) if self.artists else UNKNOWN_ARTIST


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Structured record emitted for one root pass (persisted outside read-only)."""

    run_id: str
    root: str
    command: str
    started_at: datetime
    finished_at: datetime | None = None
    read_only: bool = False
    exit_code: int = 0
    outcomes: tuple[Mapping[str, Any], ...] = ()
    maintenance: Mapping[str, Any] = field(default_factory=dict)
    sources: tuple[Mapping[str, Any], ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    planned_writes: tuple[Mapping[str, Any], ...] = ()
