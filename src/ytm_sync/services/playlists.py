"""Extended M3U8 playlist export derived from source snapshots + local files.

Playlist content is a pure function of the stored source snapshot and the
committed state: only ``READY`` items with a ``local_files`` row whose physical
file still exists (as a regular, non-symlink file inside the root) are
included, in snapshot order (duplicate snapshot entries are preserved).  Every
other snapshot entry is omitted and reported with a reason.  Tags are read
through the injected ``audio_info`` callable (``audio.read_audio_info`` by
default) and drive ``#EXTINF`` duration/display text; files whose tags carry no
title fall back to the filename stem.

Output is byte-compatible with the legacy downloader::

    #EXTM3U
    #PLAYLIST:<title>

    #EXTINF:<int seconds>,<artists joined ", "> - <title>
    ../<relative POSIX path>

    ...

The file always ends with exactly one trailing newline.  A playlist with no
includable tracks still produces the header::

    #EXTM3U
    #PLAYLIST:<title>

(which is ``"#EXTM3U\\n#PLAYLIST:<title>\\n"`` -- the legacy ``"\\n".join``
result for its three header lines).

``render_playlist`` is strictly read-only.  ``regenerate_playlists`` /
``regenerate_for_sources`` compute every active playlist/album source and
either only report (``read_only=True``: ``would_write`` / ``would_update`` /
``unchanged`` plus a unified diff; never creates the ``playlists`` directory,
never opens anything for writing, never calls a mutator on the gate) or write
through ``WriteGate`` (``written`` / ``updated`` / ``unchanged``; identical
content is never rewritten, the directory is created lazily only when a write
is actually needed).  A per-playlist write ``OSError`` is captured as a
``failed`` result and reported in ``report.errors``; other playlists still
continue.  A ``ReadOnlyViolation`` from a read-only gate while
``read_only=False`` is a programming error and is re-raised.

The module never imports ``services.sync`` or the CLI.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from ..adapters.fs import WriteGate
from ..adapters.legacy import is_regular_file, normalize_relative_path, resolve_under_root
from ..domain.naming import sanitize_component
from ..errors import ReadOnlyViolation
from ..models import AudioInfo, ItemState, SourceKind, SourceRecord
from ..timeutil import utc_now

PLAYLISTS_DIRNAME = "playlists"
PLAYLIST_SUFFIX = ".m3u8"
EXTM3U_HEADER = "#EXTM3U"
DURATION_UNKNOWN = -1

PLAYLIST_SOURCE_KINDS = frozenset({SourceKind.PLAYLIST, SourceKind.ALBUM})
PLAYLIST_KIND_VALUES = frozenset({"playlist", "album"})

STATUS_WRITTEN = "written"
STATUS_UPDATED = "updated"
STATUS_UNCHANGED = "unchanged"
STATUS_WOULD_WRITE = "would_write"
STATUS_WOULD_UPDATE = "would_update"
STATUS_FAILED = "failed"
PLAYLIST_STATUSES: tuple[str, ...] = (
    STATUS_WRITTEN,
    STATUS_UPDATED,
    STATUS_UNCHANGED,
    STATUS_WOULD_WRITE,
    STATUS_WOULD_UPDATE,
    STATUS_FAILED,
)

#: Omission reasons used in :class:`OmittedEntry`.
OMIT_NOT_DOWNLOADED = "not_downloaded"
OMIT_UNAVAILABLE = "unavailable"
OMIT_MISSING = "missing"
OMIT_TOMBSTONED = "tombstoned"
OMIT_LEGACY = "legacy"
OMIT_RETRYABLE_FAILURE = "retryable_failure"
OMIT_LOCAL_FAILURE = "local_failure"
OMIT_NO_LOCAL_FILE = "no_local_file"
OMIT_FILE_MISSING = "file_missing"
OMIT_UNSAFE_PATH = "unsafe_path"

_OMIT_REASON_BY_STATE: dict[ItemState, str] = {
    ItemState.MISSING: OMIT_MISSING,
    ItemState.UNAVAILABLE: OMIT_UNAVAILABLE,
    ItemState.TOMBSTONED: OMIT_TOMBSTONED,
    ItemState.LEGACY: OMIT_LEGACY,
    ItemState.RETRYABLE_FAILURE: OMIT_RETRYABLE_FAILURE,
    ItemState.LOCAL_FAILURE: OMIT_LOCAL_FAILURE,
}


# ---------------------------------------------------------------------------
# Public value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlaylistTrack:
    """One included playlist entry, in snapshot order."""

    video_id: str
    relative_path: str          # library-relative POSIX path (from local_files)
    playlist_path: str          # "../<relative_path>" as written to the M3U8
    duration_seconds: int       # integer seconds; -1 when unknown
    display: str                # EXTINF display text ("Artist - Title" or fallback)
    title: str = ""             # tag title actually used ("" when falling back)
    artists: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "relative_path": self.relative_path,
            "playlist_path": self.playlist_path,
            "duration_seconds": self.duration_seconds,
            "display": self.display,
            "title": self.title,
            "artists": list(self.artists),
        }


@dataclass(frozen=True, slots=True)
class OmittedEntry:
    """One snapshot entry that was not written to the playlist."""

    video_id: str
    reason: str
    detail: str = ""
    position: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "reason": self.reason,
            "detail": self.detail,
            "position": self.position,
        }


@dataclass(frozen=True, slots=True)
class PlaylistRender:
    """Pure in-memory render of one playlist source (nothing is written)."""

    source_id: int
    youtube_id: str
    kind: str                   # "playlist" | "album"
    title: str                  # display title used in "#PLAYLIST:<title>"
    filename: str               # "<sanitized title>.m3u8" under playlists/
    relative_path: str          # root-relative POSIX path: "playlists/<filename>"
    path: Path                  # absolute target: <root>/playlists/<filename>
    content: str                # exact M3U8 text
    tracks: tuple[PlaylistTrack, ...] = ()
    included_video_ids: tuple[str, ...] = ()
    durations: tuple[int, ...] = ()
    omitted: tuple[OmittedEntry, ...] = ()

    @property
    def included(self) -> int:
        return len(self.tracks)

    @property
    def omitted_count(self) -> int:
        return len(self.omitted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "youtube_id": self.youtube_id,
            "kind": self.kind,
            "title": self.title,
            "filename": self.filename,
            "relative_path": self.relative_path,
            "path": str(self.path),
            "included": self.included,
            "omitted": self.omitted_count,
            "included_video_ids": list(self.included_video_ids),
            "durations": list(self.durations),
            "tracks": [track.to_dict() for track in self.tracks],
            "omitted_entries": [entry.to_dict() for entry in self.omitted],
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class PlaylistWriteResult:
    """Outcome for one playlist source (read-only plan or actual write)."""

    source_id: int
    youtube_id: str
    kind: str
    title: str
    filename: str
    relative_path: str
    path: Path
    status: str                 # one of PLAYLIST_STATUSES
    changed: bool               # content differs from what was on disk (or did)
    existed: bool               # a playlist file already existed on disk
    read_only: bool
    render: PlaylistRender
    diff: str = ""              # full unified diff; "" when unchanged/failed
    diff_summary: str = ""      # compact one-line diff for human summaries
    error: str = ""

    @property
    def included(self) -> int:
        return self.render.included

    @property
    def omitted(self) -> int:
        return self.render.omitted_count

    @property
    def track_count(self) -> int:
        return self.render.included

    @property
    def included_video_ids(self) -> tuple[str, ...]:
        return self.render.included_video_ids

    @property
    def durations(self) -> tuple[int, ...]:
        return self.render.durations

    @property
    def tracks(self) -> tuple[PlaylistTrack, ...]:
        return self.render.tracks

    @property
    def omitted_entries(self) -> tuple[OmittedEntry, ...]:
        return self.render.omitted

    @property
    def content(self) -> str:
        return self.render.content

    @property
    def failed(self) -> bool:
        return self.status == STATUS_FAILED

    @property
    def unchanged(self) -> bool:
        return self.status == STATUS_UNCHANGED

    @property
    def would_write(self) -> bool:
        """True when read-only planning found a write/update is needed."""

        return self.status in (STATUS_WOULD_WRITE, STATUS_WOULD_UPDATE)

    @property
    def written(self) -> bool:
        """True when this run actually wrote or replaced the file."""

        return self.status in (STATUS_WRITTEN, STATUS_UPDATED)

    def to_dict(self) -> dict[str, Any]:
        """Run-record friendly dict.

        ``included``/``omitted`` are counts and ``diff`` is the compact
        summary (``reporting.render_root_summary`` prints it inline);
        ``included_video_ids``/``omitted_entries``/``unified_diff`` carry the
        detail for structured records.
        """

        return {
            "source_id": self.source_id,
            "youtube_id": self.youtube_id,
            "kind": self.kind,
            "title": self.title,
            "filename": self.filename,
            "relative_path": self.relative_path,
            "status": self.status,
            "changed": self.changed,
            "existed": self.existed,
            "read_only": self.read_only,
            "included": self.included,
            "omitted": self.omitted,
            "included_video_ids": list(self.render.included_video_ids),
            "durations": list(self.render.durations),
            "omitted_entries": [entry.to_dict() for entry in self.render.omitted],
            "diff": self.diff_summary,
            "unified_diff": self.diff,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class PlaylistRegenerationReport:
    """Result of regenerating every active playlist/album source of one root."""

    root: Path
    read_only: bool
    playlists_dir: Path
    results: tuple[PlaylistWriteResult, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def entries(self) -> tuple[PlaylistWriteResult, ...]:
        """Alias for :attr:`results` (the sync iterates ``report.entries``)."""

        return self.results

    @property
    def playlists(self) -> tuple[PlaylistWriteResult, ...]:
        return self.results

    @property
    def failed(self) -> bool:
        return bool(self.errors)

    @property
    def changed(self) -> bool:
        return any(result.changed for result in self.results)

    @property
    def written_count(self) -> int:
        return sum(1 for r in self.results if r.status in (STATUS_WRITTEN, STATUS_UPDATED))

    @property
    def unchanged_count(self) -> int:
        return sum(1 for r in self.results if r.status == STATUS_UNCHANGED)

    @property
    def would_write_count(self) -> int:
        return sum(1 for r in self.results if r.would_write)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if r.failed)

    @property
    def counts(self) -> dict[str, int]:
        counts = {status: 0 for status in PLAYLIST_STATUSES}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "read_only": self.read_only,
            "playlists_dir": str(self.playlists_dir),
            "counts": self.counts,
            "errors": list(self.errors),
            "results": [result.to_dict() for result in self.results],
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _fallback_audio_info(path: Path) -> AudioInfo:
    """Used only if the media adapter is unavailable; forces filename fallback."""

    return AudioInfo(readable=False)


def _resolve_audio_info(
    audio_info: Callable[[Path], AudioInfo] | None,
) -> Callable[[Path], AudioInfo]:
    if audio_info is not None:
        return audio_info
    try:
        from ..adapters.audio import read_audio_info
    except ModuleNotFoundError as exc:  # pragma: no cover - partial installs only
        if exc.name in ("ytm_sync.adapters.audio", "ytm_sync.adapters"):
            return _fallback_audio_info
        raise
    return read_audio_info


def _safe_audio_info(audio_info: Callable[[Path], AudioInfo], path: Path) -> AudioInfo:
    try:
        info = audio_info(path)
    except Exception:
        return AudioInfo(readable=False)
    if info is None:
        return AudioInfo(readable=False)
    return info


def _one_line(text: Any) -> str:
    """Collapse CR/LF/control characters so one tag cannot inject M3U lines."""

    if text is None:
        return ""
    raw = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "".join(" " if (ord(ch) < 0x20 or ord(ch) == 0x7F) else ch for ch in raw)
    return cleaned.strip()


def _kind_value(kind: Any) -> str:
    return str(getattr(kind, "value", kind) or "").lower()


def _coerce_artists(info: AudioInfo) -> tuple[str, ...]:
    raw = getattr(info, "artists", ()) or ()
    if isinstance(raw, str):
        raw = (raw,)
    artists: list[str] = []
    for artist in raw:
        cleaned = _one_line(artist)
        if cleaned:
            artists.append(cleaned)
    return tuple(artists)


def _coerce_duration(info: AudioInfo) -> int:
    value = getattr(info, "duration_seconds", DURATION_UNKNOWN)
    if value is None or isinstance(value, bool):
        return DURATION_UNKNOWN
    try:
        duration = int(value)
    except (TypeError, ValueError, OverflowError):
        return DURATION_UNKNOWN
    return duration if duration >= 0 else DURATION_UNKNOWN


def _track_display(
    *, info: AudioInfo, fallback_stem: str
) -> tuple[str, str, tuple[str, ...], int]:
    """Return ``(display, tag_title, tag_artists, duration)`` for one track.

    Legacy behaviour: a tagged title is required to use tags; the display is
    ``"<artists joined ', '> - <title>"`` when artists are present and just
    ``<title>`` otherwise.  Without a title the filename stem is used (even if
    artist tags exist).  Duration is integer seconds or ``-1``.
    """

    title = _one_line(getattr(info, "title", "") or "")
    artists = _coerce_artists(info)
    duration = _coerce_duration(info)
    if title:
        if artists:
            return f"{', '.join(artists)} - {title}", title, artists, duration
        return title, title, artists, duration
    return fallback_stem, "", (), duration


def _source_title(source: SourceRecord) -> str:
    """Display title: source title (single-line, trimmed) else youtube id."""

    return _one_line(getattr(source, "title", "")) or _one_line(
        getattr(source, "youtube_id", "")
    ) or "playlist"


def _playlist_filename(title: str, *, fallback: str) -> str:
    base = sanitize_component(title, fallback=fallback or "playlist")
    return f"{base}{PLAYLIST_SUFFIX}"


def _entry_state_value(state: Any) -> str:
    return str(getattr(state, "value", state))


# ---------------------------------------------------------------------------
# Pure render
# ---------------------------------------------------------------------------


def render_playlist(
    store: Any,
    root: Path | str,
    source: SourceRecord,
    *,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> PlaylistRender:
    """Render the M3U8 for *source* in memory; never writes or creates anything.

    Reads the stored snapshot (``store.get_source_members(source.id)``), each
    entry's item state and local-file row.  Only ``READY`` items with a safe
    ``local_files`` path pointing at an existing regular (non-symlink) file
    inside *root* are included; everything else is omitted with a reason.
    Snapshot order and duplicate entries are preserved.
    """

    root_path = Path(root)
    ai = _resolve_audio_info(audio_info)
    title = _source_title(source)
    kind = _kind_value(source.kind)
    youtube_id = _one_line(getattr(source, "youtube_id", ""))
    fallback = youtube_id or "playlist"
    filename = _playlist_filename(title, fallback=fallback)
    relative_path = f"{PLAYLISTS_DIRNAME}/{filename}"
    target = root_path / PLAYLISTS_DIRNAME / filename

    members = list(store.get_source_members(source.id))
    tracks: list[PlaylistTrack] = []
    omitted: list[OmittedEntry] = []

    for position, member in enumerate(members):
        video_id = member.video_id
        item = store.get_item(video_id)
        if item is None:
            omitted.append(
                OmittedEntry(
                    video_id=video_id,
                    reason=OMIT_NOT_DOWNLOADED,
                    detail="video is not tracked in state yet",
                    position=position,
                )
            )
            continue
        state = item.state
        if state != ItemState.READY:
            reason = _OMIT_REASON_BY_STATE.get(state, _entry_state_value(state))
            detail = ""
            if state == ItemState.UNAVAILABLE and getattr(item, "unavailable_reason", None):
                detail = str(item.unavailable_reason)
            omitted.append(
                OmittedEntry(
                    video_id=video_id, reason=reason, detail=detail, position=position
                )
            )
            continue

        local = store.get_local_file(video_id)
        if local is None:
            omitted.append(
                OmittedEntry(
                    video_id=video_id,
                    reason=OMIT_NO_LOCAL_FILE,
                    detail="READY item has no local_files row",
                    position=position,
                )
            )
            continue
        rel = normalize_relative_path(local.relative_path)
        if rel is None:
            omitted.append(
                OmittedEntry(
                    video_id=video_id,
                    reason=OMIT_UNSAFE_PATH,
                    detail=f"unsafe local path {local.relative_path!r}",
                    position=position,
                )
            )
            continue
        candidate = resolve_under_root(root_path, rel)
        if candidate is None:
            omitted.append(
                OmittedEntry(
                    video_id=video_id,
                    reason=OMIT_UNSAFE_PATH,
                    detail="local path escapes the library root",
                    position=position,
                )
            )
            continue
        try:
            present = is_regular_file(candidate)
        except OSError:
            present = False
        if not present:
            omitted.append(
                OmittedEntry(
                    video_id=video_id,
                    reason=OMIT_FILE_MISSING,
                    detail="local file does not exist on disk",
                    position=position,
                )
            )
            continue

        info = _safe_audio_info(ai, candidate)
        stem = PurePosixPath(rel).stem or rel
        display, tag_title, artists, duration = _track_display(info=info, fallback_stem=stem)
        tracks.append(
            PlaylistTrack(
                video_id=video_id,
                relative_path=rel,
                playlist_path=f"../{rel}",
                duration_seconds=duration,
                display=display,
                title=tag_title,
                artists=artists,
            )
        )

    lines: list[str] = [EXTM3U_HEADER, f"#PLAYLIST:{title}", ""]
    for track in tracks:
        lines.append(f"#EXTINF:{track.duration_seconds},{track.display}")
        lines.append(track.playlist_path)
        lines.append("")
    content = "\n".join(lines)

    return PlaylistRender(
        source_id=source.id,
        youtube_id=youtube_id,
        kind=kind,
        title=title,
        filename=filename,
        relative_path=relative_path,
        path=target,
        content=content,
        tracks=tuple(tracks),
        included_video_ids=tuple(track.video_id for track in tracks),
        durations=tuple(track.duration_seconds for track in tracks),
        omitted=tuple(omitted),
    )


# ---------------------------------------------------------------------------
# Disk comparison / diff
# ---------------------------------------------------------------------------


def _read_existing_playlist(target: Path) -> tuple[bool, bytes | None, str | None]:
    """Read an existing playlist file for comparison (read-only).

    Returns ``(existed, raw_bytes, decoded_text)``.  A missing path is
    ``(False, None, None)``.  Unreadable/odd existing content is treated as
    existing-but-different with ``old_text=None`` so a write is planned; a
    directory at the target is not treated as an existing playlist file.
    """

    try:
        if not target.is_file():
            return False, None, None
        data = target.read_bytes()
    except FileNotFoundError:
        return False, None, None
    except OSError:
        try:
            existed = target.exists()
        except OSError:
            existed = False
        return existed, None, None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    return True, data, text


def _unified_diff(old_text: str | None, new_text: str, relative_path: str) -> str:
    old_lines = (old_text or "").splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    fromfile = f"a/{relative_path}" if old_text is not None else "/dev/null"
    tofile = f"b/{relative_path}"
    pieces: list[str] = []
    for line in difflib.unified_diff(
        old_lines, new_lines, fromfile=fromfile, tofile=tofile, lineterm="\n"
    ):
        pieces.append(line if line.endswith("\n") else line + "\n")
    return "".join(pieces)


def _diff_stats(old_text: str | None, new_text: str) -> tuple[int, int, int, int]:
    """Return ``(added_lines, removed_lines, old_track_count, new_track_count)``."""

    old_text = old_text or ""
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    added = 0
    removed = 0
    for line in difflib.unified_diff(old_lines, new_lines, lineterm=""):
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    # Track counts from the number of EXTINF lines (header-only => 0).
    old_tracks = sum(1 for line in old_lines if line.startswith("#EXTINF:"))
    new_tracks = sum(1 for line in new_lines if line.startswith("#EXTINF:"))
    return added, removed, old_tracks, new_tracks


# ---------------------------------------------------------------------------
# Regeneration (read-only report or gated writes)
# ---------------------------------------------------------------------------


def _regenerate_one(
    store: Any,
    root_path: Path,
    source: SourceRecord,
    *,
    read_only: bool,
    gate: WriteGate | None,
    audio_info: Callable[[Path], AudioInfo] | None,
) -> tuple[PlaylistWriteResult, str]:
    """Render + compare + (maybe) write one playlist.  Returns (result, error)."""

    render = render_playlist(store, root_path, source, audio_info=audio_info)
    target = render.path
    existed, old_bytes, old_text = _read_existing_playlist(target)
    new_bytes = render.content.encode("utf-8")
    unchanged = existed and old_bytes is not None and old_bytes == new_bytes

    if unchanged:
        return (
            PlaylistWriteResult(
                source_id=render.source_id,
                youtube_id=render.youtube_id,
                kind=render.kind,
                title=render.title,
                filename=render.filename,
                relative_path=render.relative_path,
                path=target,
                status=STATUS_UNCHANGED,
                changed=False,
                existed=True,
                read_only=read_only,
                render=render,
            ),
            "",
        )

    diff = _unified_diff(old_text, render.content, render.relative_path)
    added, removed, old_tracks, new_tracks = _diff_stats(old_text, render.content)
    if existed:
        diff_summary = f"+{added} -{removed} lines ({old_tracks} -> {new_tracks} tracks)"
    else:
        diff_summary = f"new file ({len(render.tracks)} track{'s' if len(render.tracks) != 1 else ''})"

    if read_only:
        return (
            PlaylistWriteResult(
                source_id=render.source_id,
                youtube_id=render.youtube_id,
                kind=render.kind,
                title=render.title,
                filename=render.filename,
                relative_path=render.relative_path,
                path=target,
                status=STATUS_WOULD_UPDATE if existed else STATUS_WOULD_WRITE,
                changed=True,
                existed=existed,
                read_only=True,
                render=render,
                diff=diff,
                diff_summary=diff_summary,
            ),
            "",
        )

    writer = gate
    if writer is None:  # pragma: no cover - caller always supplies/creates one
        writer = WriteGate(read_only=False, root=root_path)
    try:
        # Create playlists/ lazily: only when there is actually something to write.
        writer.mkdir(target.parent, parents=True, exist_ok=True)
        writer.atomic_write_text(target, render.content)
    except ReadOnlyViolation:
        # read_only=False with a read-only gate is an invariant violation, not
        # a per-playlist failure; never swallow it.
        raise
    except OSError as exc:
        error = f"{render.relative_path}: {exc}"
        return (
            PlaylistWriteResult(
                source_id=render.source_id,
                youtube_id=render.youtube_id,
                kind=render.kind,
                title=render.title,
                filename=render.filename,
                relative_path=render.relative_path,
                path=target,
                status=STATUS_FAILED,
                changed=False,
                existed=existed,
                read_only=False,
                render=render,
                diff=diff,
                diff_summary=diff_summary,
                error=error,
            ),
            error,
        )

    return (
        PlaylistWriteResult(
            source_id=render.source_id,
            youtube_id=render.youtube_id,
            kind=render.kind,
            title=render.title,
            filename=render.filename,
            relative_path=render.relative_path,
            path=target,
            status=STATUS_UPDATED if existed else STATUS_WRITTEN,
            changed=True,
            existed=existed,
            read_only=False,
            render=render,
            diff=diff,
            diff_summary=diff_summary,
        ),
        "",
    )


def _is_playlist_source(source: SourceRecord) -> bool:
    if not getattr(source, "active", True):
        return False
    kind = getattr(source, "kind", "")
    if kind in PLAYLIST_SOURCE_KINDS:
        return True
    return _kind_value(kind) in PLAYLIST_KIND_VALUES


def regenerate_for_sources(
    store: Any,
    root: Path | str,
    sources: Iterable[SourceRecord],
    *,
    read_only: bool,
    gate: WriteGate | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> PlaylistRegenerationReport:
    """Regenerate the given active playlist/album sources, in the given order.

    Inactive sources, track sources and duplicates of the same source id are
    skipped (first occurrence wins).  See :func:`regenerate_playlists` for the
    read-only/write semantics.
    """

    root_path = Path(root)
    playlists_dir = root_path / PLAYLISTS_DIRNAME
    writer = None if read_only else (gate if gate is not None else WriteGate(read_only=False, root=root_path))

    results: list[PlaylistWriteResult] = []
    errors: list[str] = []
    seen_ids: set[int] = set()
    for source in sources:
        if not _is_playlist_source(source):
            continue
        source_id = int(getattr(source, "id", 0) or 0)
        if source_id in seen_ids:
            continue
        seen_ids.add(source_id)
        result, error = _regenerate_one(
            store,
            root_path,
            source,
            read_only=read_only,
            gate=writer,
            audio_info=audio_info,
        )
        results.append(result)
        if error:
            errors.append(error)

    return PlaylistRegenerationReport(
        root=root_path,
        read_only=read_only,
        playlists_dir=playlists_dir,
        results=tuple(results),
        errors=tuple(errors),
    )


def regenerate_playlists(
    store: Any,
    root: Path | str,
    *,
    read_only: bool,
    gate: WriteGate | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> PlaylistRegenerationReport:
    """Regenerate every active playlist/album source of *root* from snapshots.

    ``store.list_sources(active_only=True)`` supplies the sources (state
    insertion order, deterministic); single-track sources and inactive
    sources are skipped.  Active playlists with an empty snapshot still
    produce the header-only M3U8.

    Read-only (``read_only=True``): never creates ``playlists/``, never writes
    or touches the gate; existing files are compared and each result reports
    ``would_write`` / ``would_update`` / ``unchanged`` with a unified diff.

    Read-write: writes via ``gate.atomic_write_text`` (a default
    ``WriteGate(read_only=False, root=root)`` is created when ``gate`` is
    None); identical files are skipped without replacing them; the
    ``playlists`` directory is created lazily only when the first write needs
    it.
    """

    # ``read_only`` (not the store's own flag) decides filesystem writes: a
    # read-only store is an in-memory snapshot and writing playlists from it is
    # not a state mutation, so callers can reconcile against a snapshot without
    # ever touching state on disk.
    sources = store.list_sources(active_only=True)
    return regenerate_for_sources(
        store,
        root,
        sources,
        read_only=read_only,
        gate=gate,
        audio_info=audio_info,
    )


__all__ = [
    "DURATION_UNKNOWN",
    "EXTM3U_HEADER",
    "OMIT_FILE_MISSING",
    "OMIT_LEGACY",
    "OMIT_LOCAL_FAILURE",
    "OMIT_MISSING",
    "OMIT_NOT_DOWNLOADED",
    "OMIT_NO_LOCAL_FILE",
    "OMIT_RETRYABLE_FAILURE",
    "OMIT_TOMBSTONED",
    "OMIT_UNAVAILABLE",
    "OMIT_UNSAFE_PATH",
    "PLAYLISTS_DIRNAME",
    "PLAYLIST_STATUSES",
    "PLAYLIST_SUFFIX",
    "PlaylistRegenerationReport",
    "PlaylistRender",
    "PlaylistTrack",
    "PlaylistWriteResult",
    "OmittedEntry",
    "STATUS_FAILED",
    "STATUS_UNCHANGED",
    "STATUS_UPDATED",
    "STATUS_WOULD_UPDATE",
    "STATUS_WOULD_WRITE",
    "STATUS_WRITTEN",
    "regenerate_for_sources",
    "regenerate_playlists",
    "render_playlist",
]
