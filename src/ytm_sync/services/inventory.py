"""Read-only library inventory: old-vs-new planner audit and reconciliation.

``inventory`` is always read-only, regardless of ``settings.read_only``.  It
never creates, modifies or deletes any file: the state store is opened with
``StateStore.open(root, read_only=True)`` which snapshots an existing database
into an in-memory working copy (and uses a fresh ``:memory:`` database when no
database exists).  All migration and reconciliation transitions performed for
the audit therefore happen in memory and are discarded when the root finishes.
No network, MusicBrainz, rsgain or yt-dlp call is made and the state database
is never created.

What the audit does per configured root
---------------------------------------
1. Validate the root (missing / not a directory -> root entry with
   ``status="error"``; later roots still run).
2. Open the state snapshot, read the legacy ``downloaded.txt`` archive (never
   written) and build the **legacy planner view**: the old downloader skipped
   every video id present in ``downloaded.txt`` regardless of its value,
   unavailable/bare ids included; ids not in the archive were treated as new
   and would be downloaded.  ``check_archive`` pruned only path records whose
   recorded file was absent (``UNAVAILABLE``/bare records were always kept).
3. Build the **new planner view** in the in-memory snapshot: if the store has
   not imported the legacy archive yet, run the real
   :func:`~ytm_sync.adapters.legacy.migrate_legacy` on the snapshot; then run
   :func:`reconcile_library` (the same reconciliation/adoption logic the sync
   uses) and plan each video with ``domain.state_machine.plan_track``.
4. Compare both views per video id and report counts, per-video rows with
   flags, missing legacy paths, adopted/moved/restored files, tombstones,
   unavailable/bare/invalid-path preservation, duplicate ids and duplicate
   paths, untracked/foreign/unreadable files and embedded-id mismatches.

Exported helpers reusable by the sync
-------------------------------------
``scan_library_audio(root, *, known_paths=(), audio_info=None) -> LibraryScan``
    Read-only walk of the audio files under a root with facts read through
    ``audio_info`` (defaults to ``adapters.audio.read_audio_info``).  Skips
    ``.ytm-sync``, ``.tmp_ytdl``, ``playlists`` and hidden directories, does
    not follow directory symlinks and skips symlinked audio files (matching
    the sync walker).  Useful for audits and tooling; the sync itself only
    needs :func:`reconcile_library`, which reads tags solely for untracked
    audio files and for tracked items that need restoring.

``reconcile_library(store, root, *, now=None, audio_info=None) -> LibraryReconciliation``
    Applies reconciliation/adoption/move/missing transitions to ``store`` via
    its public StateStore methods (no direct file writes).  Identical policy to
    the sync reconciliation:

    * tracked ``local_files`` path exists as a regular non-symlink file ->
      ``READY`` stays ``READY``; any other non-tombstoned state with a local
      row is restored to ``READY`` with refreshed file facts (never re-tagged
      or re-read when already ``READY``); a ``READY`` item whose file vanished
      is marked ``MISSING`` (local row retained, planner repairs it);
    * untracked audio files (not referenced by any ``local_files`` row) that
      carry a valid embedded ``youtube_id`` are adopted: tombstoned ids are
      never adopted (left untouched, reported as ``skipped_tombstones``); if
      the video already owns a regular local file the extra file is a
      duplicate; if its old local path is gone the item is relocated to the
      new path; otherwise (no local row: new video, legacy, unavailable or
      failure item) the file is adopted as ``READY``;
    * files with no readable/valid embedded id are reported as
      ``untracked_foreign`` (split into ``foreign_files`` for readable files
      and ``unreadable_untracked_files`` for unreadable ones).

    Tombstones are never touched, no file is created/modified/deleted, and
    ``downloaded.txt`` is never written.  Against a read-only store the
    transitions modify only its in-memory working copy.
"""

from __future__ import annotations

import json
import logging
import os
import stat as stat_module
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..adapters.legacy import (
    ARCHIVE_FILENAME,
    LEGACY_IMPORTED_META_KEY,
    OUTCOME_DUPLICATE_PATH,
    OUTCOME_INVALID_PATH,
    OUTCOME_LEGACY,
    OUTCOME_MISSING,
    OUTCOME_READY,
    OUTCOME_SKIPPED_EXISTING,
    OUTCOME_UNAVAILABLE,
    LegacyArchiveEntry,
    LegacyArchiveResult,
    LegacyMalformedLine,
    MigrationReport,
    is_regular_file,
    is_valid_video_id,
    migrate_legacy,
    normalize_relative_path,
    parse_downloaded_txt,
    resolve_under_root,
)
from ..adapters.state import StateStore
from ..config import Settings
from ..domain.state_machine import PlannedAction, plan_track
from ..errors import LegacyArchiveError, StateError
from ..exit_codes import EXIT_OK, EXIT_ROOT_FAILURE
from ..state_copies import existing_state_db_path
from ..state_paths import state_db_path
from ..models import (
    ARTWORK_SOURCE_NONE,
    AUDIO_EXTENSIONS,
    AudioInfo,
    ItemState,
    LocalFile,
)
from ..timeutil import UTC, ensure_utc, to_iso, utc_now

logger = logging.getLogger("ytm_sync.inventory")

INVENTORY_SCHEMA_VERSION = 1

#: Directories never scanned for library audio (control/staging/export dirs).
EXCLUDED_SCAN_DIRS = frozenset({".ytm-sync", "playlists", ".tmp_ytdl"})

#: PlannedAction values that mean "the new planner would download (or repair)".
DOWNLOAD_ACTION_VALUES = frozenset(
    {"download_new", "download_repair", "download_retry", "download_recheck"}
)

#: Artwork provenance for embedded-but-unknown legacy/existing artwork; matches
#: the sync reconciliation helper.
ARTWORK_SOURCE_EMBEDDED_EXISTING = "embedded_existing"

#: Per-video highlight flags, in stable output order.
FLAG_ORDER: tuple[str, ...] = (
    "unavailable_preserved",
    "bare_legacy_preserved",
    "invalid_path_preserved",
    "tombstoned_omitted",
    "tombstoned_legacy_would_download",
    "legacy_missing_path",
    "legacy_would_prune_new_repairs",
    "legacy_would_prune_new_present",
    "adopted_untracked",
    "adopted_archived",
    "moved_file",
    "restored_file",
    "marked_missing",
    "duplicate_id",
    "duplicate_legacy_path",
    "duplicate_path_alias",
    "legacy_skip_new_download",
)
_FLAG_INDEX = {name: index for index, name in enumerate(FLAG_ORDER)}


# ---------------------------------------------------------------------------
# Audio scan primitives (exported for sync/audit reuse)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScannedAudioFile:
    """One audio file found on disk with facts read through ``audio_info``."""

    relative_path: str
    path: Path
    format: str
    size_bytes: int
    mtime_ns: int
    video_id: str = ""              # valid embedded YouTube id, "" otherwise
    title: str = ""
    artists: tuple[str, ...] = ()
    duration_seconds: int = -1
    has_artwork: bool = False
    readable: bool = False
    known: bool = False             # path was listed in known_paths

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "video_id": self.video_id,
            "title": self.title,
            "artists": list(self.artists),
            "duration_seconds": self.duration_seconds,
            "has_artwork": self.has_artwork,
            "readable": self.readable,
            "known": self.known,
        }


@dataclass(frozen=True, slots=True)
class LibraryScan:
    """Result of :func:`scan_library_audio` (sorted, read-only)."""

    root: Path
    files: tuple[ScannedAudioFile, ...] = ()
    known_paths: frozenset[str] = frozenset()
    skipped_symlinks: tuple[str, ...] = ()

    @property
    def by_path(self) -> dict[str, ScannedAudioFile]:
        return {item.relative_path: item for item in self.files}

    @property
    def untracked_files(self) -> tuple[ScannedAudioFile, ...]:
        """Audio files whose path is not a known/tracked local-file path."""

        return tuple(item for item in self.files if not item.known)

    @property
    def tagged_files(self) -> tuple[ScannedAudioFile, ...]:
        """Readable files carrying a valid embedded YouTube id."""

        return tuple(item for item in self.files if item.readable and item.video_id)

    @property
    def adoptable_files(self) -> tuple[ScannedAudioFile, ...]:
        """Untracked readable files carrying a valid embedded YouTube id."""

        return tuple(item for item in self.untracked_files if item.readable and item.video_id)

    @property
    def unreadable_files(self) -> tuple[ScannedAudioFile, ...]:
        return tuple(item for item in self.files if not item.readable)

    @property
    def foreign_files(self) -> tuple[ScannedAudioFile, ...]:
        """Untracked readable audio with no discoverable YouTube id."""

        return tuple(
            item
            for item in self.untracked_files
            if item.readable and not item.video_id
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "files": [item.to_dict() for item in self.files],
            "known_paths": sorted(self.known_paths),
            "skipped_symlinks": list(self.skipped_symlinks),
            "untracked_files": [item.relative_path for item in self.untracked_files],
            "unreadable_files": [item.relative_path for item in self.unreadable_files],
            "foreign_files": [item.relative_path for item in self.foreign_files],
        }


def _fallback_audio_info(path: Path) -> AudioInfo:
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
    """Read facts defensively; a raising/failed reader means "unreadable"."""

    try:
        info = audio_info(path)
    except Exception:
        return AudioInfo(readable=False)
    if info is None:
        return AudioInfo(readable=False)
    return info


def _coerce_artists(info: AudioInfo) -> tuple[str, ...]:
    raw = getattr(info, "artists", ()) or ()
    if isinstance(raw, str):
        raw = (raw,)
    return tuple(str(a).strip() for a in raw if str(a).strip())


def _coerce_duration(info: AudioInfo) -> int:
    value = getattr(info, "duration_seconds", -1)
    if value is None or isinstance(value, bool):
        return -1
    try:
        duration = int(value)
    except (TypeError, ValueError, OverflowError):
        return -1
    return duration if duration >= 0 else -1


def scan_library_audio(
    root: Path | str,
    *,
    known_paths: Iterable[str] = (),
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> LibraryScan:
    """Walk the library *root* read-only and read facts for every audio file.

    Audio files are regular (non-symlink) files with a suffix in
    ``models.AUDIO_EXTENSIONS``.  ``.ytm-sync``, ``.tmp_ytdl``, ``playlists``
    and hidden directories are skipped; directory symlinks are not followed;
    symlinked audio files are skipped and listed in ``skipped_symlinks``.
    ``video_id`` is populated only for readable files whose embedded id
    matches ``[A-Za-z0-9_-]{1,64}``.  Never writes anything.
    """

    root_path = Path(root)
    known: set[str] = set()
    for raw in known_paths or ():
        rel = normalize_relative_path(raw)
        known.add(rel if rel is not None else str(raw))
    ai = _resolve_audio_info(audio_info)

    files: list[ScannedAudioFile] = []
    skipped_symlinks: list[str] = []
    if not root_path.is_dir():
        return LibraryScan(root=root_path, files=(), known_paths=frozenset(known), skipped_symlinks=())

    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_SCAN_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            try:
                rel = path.relative_to(root_path).as_posix()
            except ValueError:
                continue
            try:
                if path.is_symlink():
                    skipped_symlinks.append(rel)
                    continue
                st = path.stat()
            except OSError:
                continue
            if not stat_module.S_ISREG(st.st_mode):
                continue
            info = _safe_audio_info(ai, path)
            readable = bool(getattr(info, "readable", False))
            raw_id = str(getattr(info, "youtube_id", "") or "").strip()
            video_id = raw_id if (readable and is_valid_video_id(raw_id)) else ""
            files.append(
                ScannedAudioFile(
                    relative_path=rel,
                    path=path,
                    format=path.suffix.lower().lstrip(".") or "opus",
                    size_bytes=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    video_id=video_id,
                    title=str(getattr(info, "title", "") or ""),
                    artists=_coerce_artists(info),
                    duration_seconds=_coerce_duration(info),
                    has_artwork=bool(getattr(info, "has_artwork", False)),
                    readable=readable,
                    known=rel in known,
                )
            )
    files.sort(key=lambda item: item.relative_path)
    skipped_symlinks.sort()
    return LibraryScan(
        root=root_path,
        files=tuple(files),
        known_paths=frozenset(known),
        skipped_symlinks=tuple(skipped_symlinks),
    )


# ---------------------------------------------------------------------------
# Reconciliation / adoption (mirrors services.sync.reconcile_library policy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LibraryReconciliation:
    """Events produced by :func:`reconcile_library`.

    The first seven fields mirror the sync's ``ReconciliationReport`` shapes
    (``adopted``/``relocated``/``restored_ready``/``marked_missing`` echo
    ``(video_id, relative_path)`` tuples; ``relocated`` also carries the old
    path).  The remaining fields are read-only audit classifications computed
    from the same walk without reading tags for already-tracked READY files.
    """

    root: Path
    now: datetime
    adopted: tuple[tuple[str, str], ...] = ()              # (video_id, relative_path)
    relocated: tuple[tuple[str, str, str], ...] = ()       # (video_id, old_path, new_path)
    restored_ready: tuple[tuple[str, str], ...] = ()       # (video_id, frozen_path)
    marked_missing: tuple[tuple[str, str], ...] = ()       # (video_id, frozen_path)
    duplicates: tuple[tuple[str, str], ...] = ()           # (video_id, extra_untracked_path)
    untracked_foreign: tuple[str, ...] = ()                # sync-compatible: unreadable or no valid id
    skipped_tombstones: tuple[str, ...] = ()               # untracked files carrying a tombstoned id
    foreign_files: tuple[str, ...] = ()                    # readable untracked audio without valid embedded id
    unreadable_untracked_files: tuple[str, ...] = ()       # unreadable untracked audio files
    untracked_files: tuple[str, ...] = ()                  # all untracked audio remaining on disk after reconcile

    @property
    def changed(self) -> bool:
        return bool(self.adopted or self.relocated or self.restored_ready or self.marked_missing)

    @property
    def duplicate_id_files(self) -> tuple[str, ...]:
        return tuple(rel for _video_id, rel in self.duplicates)

    @property
    def tombstoned_files(self) -> tuple[str, ...]:
        return self.skipped_tombstones

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "now": to_iso(self.now),
            "changed": self.changed,
            "adopted": [
                {"video_id": video_id, "relative_path": rel}
                for video_id, rel in self.adopted
            ],
            "relocated": [
                {"video_id": video_id, "previous_path": old, "relative_path": new}
                for video_id, old, new in self.relocated
            ],
            "restored_ready": [
                {"video_id": video_id, "relative_path": rel}
                for video_id, rel in self.restored_ready
            ],
            "marked_missing": [
                {"video_id": video_id, "relative_path": rel}
                for video_id, rel in self.marked_missing
            ],
            "duplicates": [
                {"video_id": video_id, "relative_path": rel}
                for video_id, rel in self.duplicates
            ],
            "untracked_foreign": list(self.untracked_foreign),
            "skipped_tombstones": list(self.skipped_tombstones),
            "foreign_files": list(self.foreign_files),
            "unreadable_untracked_files": list(self.unreadable_untracked_files),
            "untracked_files": list(self.untracked_files),
        }


def _local_file_from_existing(
    video_id: str,
    relative_path: str,
    path: Path,
    info: AudioInfo,
    *,
    previous: LocalFile | None = None,
) -> LocalFile:
    """Build local-file facts for an adopted/relocated/restored existing file.

    Mirrors the sync helper: format from the suffix, size/mtime from stat,
    ``tagged_at``/``published_at`` = file mtime UTC, artwork provenance kept
    from the previous row when known, else ``embedded_existing``/``none``.
    """

    st = path.stat()
    mtime = datetime.fromtimestamp(st.st_mtime, tz=UTC)
    artwork_embedded = bool(getattr(info, "has_artwork", False))
    if previous is not None and previous.artwork_source:
        artwork_source = previous.artwork_source
    elif artwork_embedded:
        artwork_source = ARTWORK_SOURCE_EMBEDDED_EXISTING
    else:
        artwork_source = ARTWORK_SOURCE_NONE
    return LocalFile(
        video_id=video_id,
        relative_path=relative_path,
        format=path.suffix.lower().lstrip(".") or "opus",
        size_bytes=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        tagged_at=mtime,
        artwork_embedded=artwork_embedded,
        artwork_source=artwork_source,
        published_at=mtime,
    )


def _walk_untracked_audio(root: Path, excluded: set[str]) -> list[tuple[str, Path]]:
    """Sorted ``(relative POSIX path, absolute path)`` untracked audio files.

    Mirrors the sync walker: skips ``.ytm-sync``, ``playlists``, ``.tmp_ytdl``
    and hidden directories, does not follow directory symlinks, skips
    symlinked audio files, and excludes paths already present in *excluded*
    (the tracked ``local_files`` paths, including missing ones).
    """

    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_SCAN_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            if path.is_symlink():
                continue
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                continue
            if rel in excluded:
                continue
            found.append((rel, path))
    found.sort(key=lambda item: item[0])
    return found


def _regular_at(root: Path, relative_path: str) -> Path | None:
    """Return ``root/relative_path`` when it is a regular non-symlink file."""

    parts = relative_path.split("/")
    if ".." in parts or relative_path.startswith("/"):
        return None
    dest = root.joinpath(*parts)
    try:
        if is_regular_file(dest):
            return dest
    except OSError:
        return None
    return None


def reconcile_library(
    store: Any,
    root: Path | str,
    *,
    now: datetime | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> LibraryReconciliation:
    """Reconcile state with the filesystem, adopting/moving tagged files.

    Applies transitions through ``store``'s public methods (so a read-only
    snapshot only changes in memory).  Never writes files, never touches
    tombstones and never modifies ``downloaded.txt``.  Tag facts
    (``audio_info``) are read only for untracked candidate files and for
    tracked non-READY items that are being restored; already-READY tracked
    files are only stat-checked, so an absent/empty embedded id on a legacy
    file is never treated as a mismatch or an error.

    Returns a :class:`LibraryReconciliation` with the same event shapes as
    the sync's reconciliation report plus audit classifications.
    """

    now = ensure_utc(now) if now is not None else utc_now()
    root_path = Path(root)
    ai = _resolve_audio_info(audio_info)

    adopted: list[tuple[str, str]] = []
    relocated: list[tuple[str, str, str]] = []
    restored_ready: list[tuple[str, str]] = []
    marked_missing: list[tuple[str, str]] = []
    duplicates: list[tuple[str, str]] = []
    untracked_foreign: list[str] = []
    skipped_tombstones: list[str] = []
    foreign_files: list[str] = []
    unreadable_untracked: list[str] = []

    local_files = store.list_local_files()
    known_paths: set[str] = {lf.relative_path for lf in local_files}

    # 1. Validate tracked local files (stat only for READY items).
    for lf in local_files:
        item = store.get_item(lf.video_id)
        if item is None:
            continue
        if item.state == ItemState.TOMBSTONED:
            continue
        dest = _regular_at(root_path, lf.relative_path)
        if dest is not None:
            if item.state != ItemState.READY:
                info = _safe_audio_info(ai, dest)
                new_lf = _local_file_from_existing(
                    lf.video_id, lf.relative_path, dest, info, previous=lf
                )
                store.record_ready(lf.video_id, new_lf, now=now, delete_journal=False)
                restored_ready.append((lf.video_id, lf.relative_path))
        else:
            if item.state == ItemState.READY:
                store.record_missing(lf.video_id, now=now)
                marked_missing.append((lf.video_id, lf.relative_path))

    # 2. Adopt/relocate untracked audio files carrying an embedded YouTube id.
    untracked = _walk_untracked_audio(root_path, known_paths)
    walked_rels = [rel for rel, _path in untracked]
    for rel, path in untracked:
        info = _safe_audio_info(ai, path)
        raw_id = str(getattr(info, "youtube_id", "") or "").strip()
        readable = bool(getattr(info, "readable", False))
        if not readable or not raw_id or not is_valid_video_id(raw_id):
            untracked_foreign.append(rel)
            if not readable:
                unreadable_untracked.append(rel)
            else:
                foreign_files.append(rel)
            continue
        video_id = raw_id
        item = store.get_item(video_id)
        tombstone = store.get_tombstone(video_id)
        if tombstone is not None or (item is not None and item.state == ItemState.TOMBSTONED):
            skipped_tombstones.append(rel)
            continue
        existing = store.get_local_file(video_id)
        if existing is not None:
            old_dest = _regular_at(root_path, existing.relative_path)
            if old_dest is not None:
                duplicates.append((video_id, rel))
                continue
            new_lf = _local_file_from_existing(video_id, rel, path, info, previous=existing)
            store.record_ready(video_id, new_lf, now=now, delete_journal=False)
            relocated.append((video_id, existing.relative_path, rel))
        else:
            new_lf = _local_file_from_existing(video_id, rel, path, info)
            store.record_ready(video_id, new_lf, now=now, delete_journal=False)
            adopted.append((video_id, rel))
        known_paths.add(rel)

    adopted_rels = {rel for _vid, rel in adopted} | {new for _vid, _old, new in relocated}
    remaining_untracked = tuple(sorted(rel for rel in walked_rels if rel not in adopted_rels))

    return LibraryReconciliation(
        root=root_path,
        now=now,
        adopted=tuple(adopted),
        relocated=tuple(relocated),
        restored_ready=tuple(restored_ready),
        marked_missing=tuple(marked_missing),
        duplicates=tuple(duplicates),
        untracked_foreign=tuple(untracked_foreign),
        skipped_tombstones=tuple(skipped_tombstones),
        foreign_files=tuple(foreign_files),
        unreadable_untracked_files=tuple(unreadable_untracked),
        untracked_files=remaining_untracked,
    )


# ---------------------------------------------------------------------------
# Inventory report value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LegacyArchiveSummary:
    """Archived-side counts for one root's legacy ``downloaded.txt``."""

    path: str
    exists: bool
    total_records: int = 0
    unique_video_ids: int = 0
    path_entries: int = 0
    invalid_path_entries: int = 0
    unavailable: int = 0
    bare: int = 0
    missing_paths: int = 0
    duplicate_ids: tuple[str, ...] = ()
    duplicate_records: int = 0
    malformed: tuple[LegacyMalformedLine, ...] = ()
    comments_ignored: int = 0
    blank_lines: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "total_records": self.total_records,
            "unique_video_ids": self.unique_video_ids,
            "path_entries": self.path_entries,
            "invalid_path_entries": self.invalid_path_entries,
            "unavailable": self.unavailable,
            "bare": self.bare,
            "missing_paths": self.missing_paths,
            "duplicate_ids": list(self.duplicate_ids),
            "duplicate_records": self.duplicate_records,
            "malformed": [line.to_dict() for line in self.malformed],
            "comments_ignored": self.comments_ignored,
            "blank_lines": self.blank_lines,
        }


@dataclass(frozen=True, slots=True)
class LegacyMissingPath:
    """Legacy path record whose file is missing (old ``check_archive`` prunes it)."""

    video_id: str
    relative_path: str
    new_state: str | None = None
    new_plan_action: str = ""
    new_relative_path: str | None = None
    new_would_download: bool = False

    @property
    def recovered(self) -> bool:
        """True when the new system has (or finds) the file and skips downloading."""

        return self.new_plan_action == PlannedAction.SKIP_PRESENT.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "relative_path": self.relative_path,
            "new_state": self.new_state,
            "new_plan_action": self.new_plan_action,
            "new_relative_path": self.new_relative_path,
            "new_would_download": self.new_would_download,
            "recovered": self.recovered,
        }


@dataclass(frozen=True, slots=True)
class LegacyDuplicatePath:
    """Several legacy video ids recorded the same relative path.

    The DB allows a single ``local_files`` owner per path; the first id in
    archive order that can own the row is ``owner_video_id`` and the other ids
    are preserved as ``legacy`` aliases (``aliases``; not playlisted, not
    re-downloaded).
    """

    relative_path: str
    video_ids: tuple[str, ...]
    owner_video_id: str | None = None
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "video_ids": list(self.video_ids),
            "owner_video_id": self.owner_video_id,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True, slots=True)
class TrackedPathMismatch:
    """A tracked local path whose file's embedded id differs from its owner.

    Audit-only information: reconciliation never re-reads READY files, and an
    empty/missing embedded id is not a mismatch.  The state is not changed.
    """

    relative_path: str
    owner_video_id: str
    embedded_video_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "owner_video_id": self.owner_video_id,
            "embedded_video_id": self.embedded_video_id,
        }


@dataclass(frozen=True, slots=True)
class InventoryEntry:
    """Per-video comparison of the legacy planner view and the new planner view."""

    video_id: str
    # -- legacy planner view ------------------------------------------------
    legacy_in_archive: bool
    legacy_kind: str = "not_archived"  # path | unavailable | bare | invalid_path | not_archived
    legacy_raw_value: str = ""
    legacy_relative_path: str | None = None
    legacy_line_no: int | None = None
    legacy_path_exists: bool = False
    legacy_check_archive_would_prune: bool = False
    legacy_would_skip: bool = False
    legacy_plan: str = "download_new"  # skip_archived | download_new
    # -- new planner view ---------------------------------------------------
    new_state: str | None = None       # ItemState value; None => untracked
    new_relative_path: str | None = None
    new_state_origin: str = ""
    new_plan_action: str = ""
    new_plan_reason: str = ""
    new_would_download: bool = False
    new_playlist_eligible: bool = False
    tombstoned: bool = False
    # -- comparison ---------------------------------------------------------
    flags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def has_flag(self, flag: str) -> bool:
        return flag in self.flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "legacy": {
                "in_archive": self.legacy_in_archive,
                "kind": self.legacy_kind,
                "raw_value": self.legacy_raw_value,
                "relative_path": self.legacy_relative_path,
                "line_no": self.legacy_line_no,
                "path_exists": self.legacy_path_exists,
                "check_archive_would_prune": self.legacy_check_archive_would_prune,
                "would_skip": self.legacy_would_skip,
                "plan": self.legacy_plan,
            },
            "new": {
                "state": self.new_state,
                "relative_path": self.new_relative_path,
                "state_origin": self.new_state_origin,
                "plan_action": self.new_plan_action,
                "plan_reason": self.new_plan_reason,
                "would_download": self.new_would_download,
                "playlist_eligible": self.new_playlist_eligible,
                "tombstoned": self.tombstoned,
            },
            "flags": list(self.flags),
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class RootInventory:
    """Inventory result for one configured library root."""

    root: str
    status: str = "ok"                 # "ok" | "error"
    error: str = ""
    archive: LegacyArchiveSummary | None = None
    migration: MigrationReport | None = None
    reconciliation: LibraryReconciliation | None = None
    scan: LibraryScan | None = None
    archive_path: str = ""
    archive_exists: bool = False
    state_path: str = ""
    state_existed_on_disk: bool = False
    used_existing_state: bool = False
    simulated_migration: bool = False
    legacy_imported_at: str | None = None
    state_counts: Mapping[str, int] = field(default_factory=dict)
    total_items: int = 0
    entries: tuple[InventoryEntry, ...] = ()
    legacy_only_video_ids: tuple[str, ...] = ()
    new_only_video_ids: tuple[str, ...] = ()
    legacy_missing_paths: tuple[LegacyMissingPath, ...] = ()
    adopted_untracked_video_ids: tuple[str, ...] = ()
    adopted_video_ids: tuple[str, ...] = ()
    moved_video_ids: tuple[str, ...] = ()
    restored_video_ids: tuple[str, ...] = ()
    marked_missing_video_ids: tuple[str, ...] = ()
    tombstoned_video_ids: tuple[str, ...] = ()
    unavailable_video_ids: tuple[str, ...] = ()
    bare_legacy_video_ids: tuple[str, ...] = ()
    invalid_path_video_ids: tuple[str, ...] = ()
    duplicate_ids: tuple[str, ...] = ()
    duplicate_paths: tuple[LegacyDuplicatePath, ...] = ()
    untracked_files: tuple[str, ...] = ()
    foreign_files: tuple[str, ...] = ()
    unreadable_files: tuple[str, ...] = ()
    tombstoned_files: tuple[str, ...] = ()
    duplicate_id_files: tuple[str, ...] = ()
    skipped_symlinks: tuple[str, ...] = ()
    tracked_id_mismatches: tuple[TrackedPathMismatch, ...] = ()
    warnings: tuple[str, ...] = ()

    def entry_for(self, video_id: str) -> InventoryEntry | None:
        for entry in self.entries:
            if entry.video_id == video_id:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "status": self.status,
            "error": self.error,
            "archive_path": self.archive_path,
            "archive_exists": self.archive_exists,
            "state_path": self.state_path,
            "state_existed_on_disk": self.state_existed_on_disk,
            "used_existing_state": self.used_existing_state,
            "simulated_migration": self.simulated_migration,
            "legacy_imported_at": self.legacy_imported_at,
            "archive": self.archive.to_dict() if self.archive is not None else None,
            "migration": self.migration.to_dict() if self.migration is not None else None,
            "reconciliation": (
                self.reconciliation.to_dict() if self.reconciliation is not None else None
            ),
            "scan": self.scan.to_dict() if self.scan is not None else None,
            "state_counts": {str(key): int(value) for key, value in self.state_counts.items()},
            "total_items": self.total_items,
            "entries": [entry.to_dict() for entry in self.entries],
            "highlights": {
                "legacy_only_video_ids": list(self.legacy_only_video_ids),
                "new_only_video_ids": list(self.new_only_video_ids),
                "legacy_missing_paths": [item.to_dict() for item in self.legacy_missing_paths],
                "adopted_untracked_video_ids": list(self.adopted_untracked_video_ids),
                "adopted_video_ids": list(self.adopted_video_ids),
                "moved_video_ids": list(self.moved_video_ids),
                "restored_video_ids": list(self.restored_video_ids),
                "marked_missing_video_ids": list(self.marked_missing_video_ids),
                "tombstoned_video_ids": list(self.tombstoned_video_ids),
                "unavailable_video_ids": list(self.unavailable_video_ids),
                "bare_legacy_video_ids": list(self.bare_legacy_video_ids),
                "invalid_path_video_ids": list(self.invalid_path_video_ids),
                "duplicate_ids": list(self.duplicate_ids),
                "duplicate_paths": [item.to_dict() for item in self.duplicate_paths],
                "untracked_files": list(self.untracked_files),
                "foreign_files": list(self.foreign_files),
                "unreadable_files": list(self.unreadable_files),
                "tombstoned_files": list(self.tombstoned_files),
                "duplicate_id_files": list(self.duplicate_id_files),
                "skipped_symlinks": list(self.skipped_symlinks),
                "tracked_id_mismatches": [item.to_dict() for item in self.tracked_id_mismatches],
                "warnings": list(self.warnings),
            },
        }


@dataclass(frozen=True, slots=True)
class InventoryReport:
    """Top-level result of :func:`build_inventory` (read-only audit)."""

    generated_at: datetime
    roots: tuple[RootInventory, ...] = ()
    errors: tuple[str, ...] = ()
    schema_version: int = INVENTORY_SCHEMA_VERSION
    read_only: bool = True

    @property
    def ok(self) -> bool:
        return not self.errors and all(root.status == "ok" for root in self.roots)

    @property
    def failed(self) -> bool:
        return not self.ok

    def root_for(self, root: Path | str) -> RootInventory | None:
        wanted = os.path.normcase(str(root))
        for entry in self.roots:
            if os.path.normcase(entry.root) == wanted:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": to_iso(self.generated_at),
            "read_only": True,
            "ok": self.ok,
            "errors": list(self.errors),
            "roots": [root.to_dict() for root in self.roots],
        }


# ---------------------------------------------------------------------------
# View building
# ---------------------------------------------------------------------------


def _action_value(action: Any) -> str:
    return str(getattr(action, "value", action))


def _state_value(state: Any) -> str:
    return str(getattr(state, "value", state))


def _legacy_path_view(root: Path, entry: LegacyArchiveEntry) -> tuple[str, bool, bool]:
    """Return ``(kind, path_exists, check_archive_would_prune)`` for one entry.

    ``kind`` is ``path`` / ``unavailable`` / ``bare`` / ``invalid_path``.
    ``path_exists`` mirrors the old ``check_archive`` (``(root / rel).exists()``
    without following paths outside the root); ``check_archive_would_prune``
    is true only for a safely-resolved path record whose target is absent.
    """

    if entry.is_unavailable:
        return "unavailable", False, False
    if entry.is_bare:
        return "bare", False, False
    if entry.relative_path is None:
        return "invalid_path", False, False
    candidate = resolve_under_root(root, entry.relative_path)
    if candidate is None:
        # Lexically relative but escapes the root through a symlink: never
        # probe outside the library in the audit.
        return "invalid_path", False, False
    try:
        exists = candidate.exists()
    except OSError:
        exists = False
    return "path", bool(exists), not exists


_ORIGIN_BY_MIGRATION: dict[str, str] = {
    OUTCOME_READY: "migrated_ready",
    OUTCOME_MISSING: "migrated_missing",
    OUTCOME_UNAVAILABLE: "migrated_unavailable",
    OUTCOME_LEGACY: "migrated_legacy",
    OUTCOME_INVALID_PATH: "migrated_invalid_path",
    OUTCOME_DUPLICATE_PATH: "migrated_duplicate_path",
    OUTCOME_SKIPPED_EXISTING: "existing_state",
}


def _archive_summary(
    archive: LegacyArchiveResult,
    path_views: Mapping[str, tuple[str, bool, bool]],
) -> LegacyArchiveSummary:
    kinds = [view[0] for view in path_views.values()]
    return LegacyArchiveSummary(
        path=str(archive.path),
        exists=archive.exists,
        total_records=len(archive.entries),
        unique_video_ids=len(archive.unique_entries),
        path_entries=kinds.count("path"),
        invalid_path_entries=kinds.count("invalid_path"),
        unavailable=kinds.count("unavailable"),
        bare=kinds.count("bare"),
        missing_paths=sum(1 for _kind, _exists, prune in path_views.values() if prune),
        duplicate_ids=archive.duplicate_ids,
        duplicate_records=len(archive.duplicates),
        malformed=archive.malformed,
        comments_ignored=archive.comments_ignored,
        blank_lines=archive.blank_lines,
    )


def _empty_state_counts() -> dict[str, int]:
    return {state.value: 0 for state in ItemState}


def _error_root(
    root: Path,
    *,
    error: str,
    archive_path: Path,
    state_path: Path,
    archive_exists: bool = False,
    state_existed_on_disk: bool = False,
) -> RootInventory:
    return RootInventory(
        root=str(root),
        status="error",
        error=error,
        archive_path=str(archive_path),
        archive_exists=archive_exists,
        state_path=str(state_path),
        state_existed_on_disk=state_existed_on_disk,
        state_counts=_empty_state_counts(),
    )


def _build_root_inventory(
    root: Path,
    settings: Settings,
    *,
    now: datetime,
    clock: Callable[[], datetime],
    audio_info: Callable[[Path], AudioInfo],
) -> RootInventory:
    root_path = Path(root)
    archive_path = root_path / ARCHIVE_FILENAME
    # Read-only/inventory uses the active DB when present, else the cold copy
    # inside the library.  Report whichever source actually exists.
    state_path = existing_state_db_path(root_path, settings.state_dir) or state_db_path(
        root_path, settings.state_dir
    )

    if not root_path.exists():
        return _error_root(
            root_path,
            error=f"library root does not exist: {root_path}",
            archive_path=archive_path,
            state_path=state_path,
        )
    if not root_path.is_dir():
        return _error_root(
            root_path,
            error=f"library root is not a directory: {root_path}",
            archive_path=archive_path,
            state_path=state_path,
        )

    state_existed = False
    try:
        state_existed = state_path.is_file() and state_path.stat().st_size > 0
    except OSError:
        state_existed = False

    archive = parse_downloaded_txt(archive_path)
    archive_entries = archive.last_wins
    path_views: dict[str, tuple[str, bool, bool]] = {
        video_id: _legacy_path_view(root_path, entry)
        for video_id, entry in archive_entries.items()
    }
    archive_summary = _archive_summary(archive, path_views)
    duplicate_ids = archive.duplicate_ids
    duplicate_id_set = set(duplicate_ids)

    # Duplicate recorded paths among the last-wins entries (archive order).
    path_groups: dict[str, list[str]] = {}
    for video_id, entry in archive_entries.items():
        if entry.is_path and entry.relative_path is not None:
            path_groups.setdefault(entry.relative_path, []).append(video_id)
    shared_paths: dict[str, tuple[str, ...]] = {
        rel: tuple(ids) for rel, ids in path_groups.items() if len(ids) > 1
    }

    warnings: list[str] = []
    for line in archive.malformed:
        warnings.append(f"downloaded.txt line {line.line_no}: malformed record ({line.reason})")

    with StateStore.open(
        root_path,
        read_only=True,
        clock=clock,
        state_dir=settings.state_dir,
    ) as store:
        used_existing_state = not store.is_new
        existing_meta = store.get_meta(LEGACY_IMPORTED_META_KEY)
        simulated_migration = False
        migration: MigrationReport | None = None
        pre_items = {item.video_id: item for item in store.list_items()}
        if existing_meta is None:
            migration = migrate_legacy(store, root_path, now=now, audio_info=audio_info)
            simulated_migration = True
            legacy_imported_at = migration.legacy_imported_at
        else:
            legacy_imported_at = existing_meta

        reconciliation = reconcile_library(store, root_path, now=now, audio_info=audio_info)

        items = {item.video_id: item for item in store.list_items()}
        local_by_video = {lf.video_id: lf for lf in store.list_local_files()}
        tracked_paths = {
            normalize_relative_path(lf.relative_path) or lf.relative_path
            for lf in local_by_video.values()
        }
        scan = scan_library_audio(root_path, known_paths=tracked_paths, audio_info=audio_info)

    mig_by_vid = migration.by_video_id if migration is not None else {}
    if migration is not None and migration.warnings:
        warnings.extend(migration.warnings)

    # Reconciliation events override migration/existing-state origins.
    recon_origin: dict[str, str] = {}
    for video_id, _rel in reconciliation.adopted:
        recon_origin[video_id] = "adopted"
    for video_id, _old, _new in reconciliation.relocated:
        recon_origin[video_id] = "moved"
    for video_id, _rel in reconciliation.restored_ready:
        recon_origin[video_id] = "restored"
    for video_id, _rel in reconciliation.marked_missing:
        recon_origin[video_id] = "marked_missing"

    def origin_for(video_id: str) -> str:
        if video_id in recon_origin:
            return recon_origin[video_id]
        mig = mig_by_vid.get(video_id)
        if mig is not None:
            return _ORIGIN_BY_MIGRATION.get(mig.outcome, "existing_state")
        if video_id in pre_items:
            return "existing_state"
        if video_id in items:
            return "existing_state"
        return ""

    # Duplicate recorded paths: identify the owner of the single local row.
    duplicate_paths: list[LegacyDuplicatePath] = []
    for rel, ids in sorted(shared_paths.items()):
        owner: str | None = None
        for video_id in ids:
            lf = local_by_video.get(video_id)
            if lf is None:
                continue
            if (normalize_relative_path(lf.relative_path) or lf.relative_path) == rel:
                owner = video_id
                break
        duplicate_paths.append(
            LegacyDuplicatePath(
                relative_path=rel,
                video_ids=ids,
                owner_video_id=owner,
                aliases=tuple(v for v in ids if v != owner),
            )
        )

    recheck_days = int(getattr(settings.retry, "unavailable_recheck_days", 0) or 0)
    all_ids = sorted(set(archive_entries) | set(items))
    rows: list[InventoryEntry] = []

    for video_id in all_ids:
        entry = archive_entries.get(video_id)
        in_archive = entry is not None
        if entry is not None:
            kind, legacy_exists, prune = path_views[video_id]
            raw_value = entry.raw_value
            legacy_rel = entry.relative_path
            line_no: int | None = entry.line_no
        else:
            kind, legacy_exists, prune = "not_archived", False, False
            raw_value = ""
            legacy_rel = None
            line_no = None
        legacy_skip = in_archive
        legacy_plan = "skip_archived" if in_archive else "download_new"

        item = items.get(video_id)
        local = local_by_video.get(video_id)
        origin = origin_for(video_id)
        if item is not None:
            decision = plan_track(
                item.state,
                now=now,
                next_retry_at=item.next_retry_at,
                unavailable_at=item.unavailable_at,
                unavailable_checked_at=item.unavailable_checked_at,
                recheck_days=recheck_days,
            )
            state_text: str | None = _state_value(item.state)
        else:
            decision = plan_track(None, now=now, recheck_days=recheck_days)
            state_text = None
        action = _action_value(decision.action)
        reason = str(getattr(decision, "reason", "") or "")
        would_download = action in DOWNLOAD_ACTION_VALUES

        new_rel: str | None = None
        if local is not None:
            new_rel = normalize_relative_path(local.relative_path) or local.relative_path
        playlist_eligible = False
        if state_text == ItemState.READY.value and new_rel is not None:
            candidate = resolve_under_root(root_path, new_rel)
            if candidate is not None and is_regular_file(candidate):
                playlist_eligible = True

        tombstoned = state_text == ItemState.TOMBSTONED.value
        flags: set[str] = set()
        notes: list[str] = []

        mig = mig_by_vid.get(video_id)
        if mig is not None and mig.warning:
            notes.append(mig.warning)

        if video_id in duplicate_id_set:
            flags.add("duplicate_id")
        if legacy_rel is not None and legacy_rel in shared_paths:
            flags.add("duplicate_legacy_path")
        if origin == "migrated_duplicate_path":
            flags.add("duplicate_path_alias")

        if in_archive:
            if kind == "unavailable":
                if state_text == ItemState.UNAVAILABLE.value:
                    flags.add("unavailable_preserved")
            elif kind == "bare":
                if state_text == ItemState.LEGACY.value:
                    flags.add("bare_legacy_preserved")
            elif kind == "invalid_path":
                if state_text == ItemState.LEGACY.value:
                    flags.add("invalid_path_preserved")
            if prune:
                flags.add("legacy_missing_path")
                if would_download:
                    flags.add("legacy_would_prune_new_repairs")
                elif action == "skip_present":
                    flags.add("legacy_would_prune_new_present")
            if would_download and not prune:
                # Legacy would keep skipping this archived id, but the new
                # planner wants to download it (e.g. an archive entry was
                # added after it had already been migrated).
                flags.add("legacy_skip_new_download")
        if origin == "migrated_invalid_path":
            flags.add("invalid_path_preserved")

        if origin == "adopted":
            if in_archive:
                flags.add("adopted_archived")
            else:
                flags.add("adopted_untracked")
        elif origin == "moved":
            flags.add("moved_file")
        elif origin == "restored":
            flags.add("restored_file")
        elif origin == "marked_missing":
            flags.add("marked_missing")

        if tombstoned:
            flags.add("tombstoned_omitted")
            if not in_archive:
                # Legacy has no tombstone concept: it would download this id.
                flags.add("tombstoned_legacy_would_download")

        ordered_flags = tuple(sorted(flags, key=lambda name: _FLAG_INDEX.get(name, len(FLAG_ORDER))))

        rows.append(
            InventoryEntry(
                video_id=video_id,
                legacy_in_archive=in_archive,
                legacy_kind=kind,
                legacy_raw_value=raw_value,
                legacy_relative_path=legacy_rel,
                legacy_line_no=line_no,
                legacy_path_exists=legacy_exists,
                legacy_check_archive_would_prune=prune,
                legacy_would_skip=legacy_skip,
                legacy_plan=legacy_plan,
                new_state=state_text,
                new_relative_path=new_rel,
                new_state_origin=origin,
                new_plan_action=action,
                new_plan_reason=reason,
                new_would_download=would_download,
                new_playlist_eligible=playlist_eligible,
                tombstoned=tombstoned,
                flags=ordered_flags,
                notes=tuple(notes),
            )
        )

    # ---- state counts / highlights --------------------------------------
    state_counts = _empty_state_counts()
    for item in items.values():
        key = _state_value(item.state)
        state_counts[key] = state_counts.get(key, 0) + 1

    legacy_missing_paths = tuple(
        LegacyMissingPath(
            video_id=row.video_id,
            relative_path=row.legacy_relative_path or "",
            new_state=row.new_state,
            new_plan_action=row.new_plan_action,
            new_relative_path=row.new_relative_path,
            new_would_download=row.new_would_download,
        )
        for row in rows
        if row.legacy_check_archive_would_prune
    )

    # ---- filesystem audit (read-only, after reconciliation) --------------
    tracked_owner: dict[str, str] = {}
    for video_id, lf in local_by_video.items():
        rel = normalize_relative_path(lf.relative_path) or lf.relative_path
        tracked_owner[rel] = video_id

    untracked_files = tuple(f.relative_path for f in scan.files if not f.known)
    foreign_files = tuple(
        f.relative_path for f in scan.files if f.readable and not f.video_id and not f.known
    )
    unreadable_files = tuple(f.relative_path for f in scan.files if not f.readable)
    mismatches: list[TrackedPathMismatch] = []
    for f in scan.files:
        if not f.known or not f.video_id:
            # Empty embedded id on a legacy/existing file is never a mismatch.
            continue
        owner = tracked_owner.get(f.relative_path)
        if owner is not None and f.video_id != owner:
            mismatches.append(
                TrackedPathMismatch(
                    relative_path=f.relative_path,
                    owner_video_id=owner,
                    embedded_video_id=f.video_id,
                )
            )
    mismatches.sort(key=lambda item: item.relative_path)
    for mismatch in mismatches:
        warnings.append(
            f"tracked path {mismatch.relative_path!r} belongs to video "
            f"{mismatch.owner_video_id!r} but embeds youtube_id "
            f"{mismatch.embedded_video_id!r}; state left unchanged"
        )

    tombstoned_files = tuple(reconciliation.skipped_tombstones)
    duplicate_id_files = tuple(rel for _vid, rel in reconciliation.duplicates)

    tombstoned_video_ids = tuple(
        sorted(vid for vid, item in items.items() if item.state == ItemState.TOMBSTONED)
    )
    unavailable_video_ids = tuple(
        sorted(vid for vid, item in items.items() if item.state == ItemState.UNAVAILABLE)
    )
    bare_legacy_video_ids = tuple(
        vid for vid, (_kind, _exists, _prune) in path_views.items() if _kind == "bare"
    )
    invalid_path_video_ids: list[str] = []
    for video_id, (kind, _exists, _prune) in path_views.items():
        mig = mig_by_vid.get(video_id)
        if kind == "invalid_path" or (mig is not None and mig.outcome == OUTCOME_INVALID_PATH):
            invalid_path_video_ids.append(video_id)
    invalid_path_video_ids.sort()

    return RootInventory(
        root=str(root_path),
        status="ok",
        archive=archive_summary,
        migration=migration,
        reconciliation=reconciliation,
        scan=scan,
        archive_path=str(archive_path),
        archive_exists=archive.exists,
        state_path=str(state_path),
        state_existed_on_disk=state_existed,
        used_existing_state=used_existing_state,
        simulated_migration=simulated_migration,
        legacy_imported_at=legacy_imported_at,
        state_counts=state_counts,
        total_items=len(items),
        entries=tuple(rows),
        legacy_only_video_ids=tuple(row.video_id for row in rows if row.legacy_in_archive and row.new_state is None),
        new_only_video_ids=tuple(row.video_id for row in rows if not row.legacy_in_archive and row.new_state is not None),
        legacy_missing_paths=legacy_missing_paths,
        adopted_untracked_video_ids=tuple(
            row.video_id for row in rows if row.has_flag("adopted_untracked")
        ),
        adopted_video_ids=tuple(video_id for video_id, _rel in reconciliation.adopted),
        moved_video_ids=tuple(video_id for video_id, _old, _new in reconciliation.relocated),
        restored_video_ids=tuple(video_id for video_id, _rel in reconciliation.restored_ready),
        marked_missing_video_ids=tuple(video_id for video_id, _rel in reconciliation.marked_missing),
        tombstoned_video_ids=tombstoned_video_ids,
        unavailable_video_ids=unavailable_video_ids,
        bare_legacy_video_ids=bare_legacy_video_ids,
        invalid_path_video_ids=tuple(invalid_path_video_ids),
        duplicate_ids=duplicate_ids,
        duplicate_paths=tuple(duplicate_paths),
        untracked_files=untracked_files,
        foreign_files=foreign_files,
        unreadable_files=unreadable_files,
        tombstoned_files=tombstoned_files,
        duplicate_id_files=duplicate_id_files,
        skipped_symlinks=tuple(scan.skipped_symlinks),
        tracked_id_mismatches=tuple(mismatches),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Public build / serialise / render / run
# ---------------------------------------------------------------------------


def build_inventory(
    settings: Settings,
    *,
    clock: Callable[[], datetime] | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> InventoryReport:
    """Build a read-only inventory report for every configured root.

    ``inventory`` is always read-only: no file is created, modified or
    deleted, no state database is created, and no network/external tool is
    used.  A root that is missing, unreadable or whose state cannot be opened
    becomes an ``error`` root entry (reported in ``report.errors``); later
    roots are still processed.  ``clock`` supplies the audit timestamp and
    state clock (defaults to ``timeutil.utc_now``); ``audio_info`` overrides
    tag reading for tests (defaults to ``audio.read_audio_info``).
    """

    clock_fn = clock or utc_now
    now_value = clock_fn()
    if not isinstance(now_value, datetime):
        raise TypeError("injected clock must return a datetime")
    now = ensure_utc(now_value)
    ai = _resolve_audio_info(audio_info)

    logger.info(
        "Inventory audit (always read-only): %d root(s): %s",
        len(settings.roots),
        ", ".join(str(r) for r in settings.roots),
    )
    roots: list[RootInventory] = []
    errors: list[str] = []
    for raw_root in settings.roots:
        root_path = Path(raw_root)
        try:
            root_report = _build_root_inventory(
                root_path,
                settings,
                now=now,
                clock=clock_fn,
                audio_info=ai,
            )
        except Exception as exc:
            archive_path = root_path / ARCHIVE_FILENAME
            state_path = existing_state_db_path(
                root_path, settings.state_dir
            ) or state_db_path(root_path, settings.state_dir)
            if isinstance(exc, (StateError, LegacyArchiveError, OSError)):
                message = str(exc) or type(exc).__name__
            else:
                message = f"{type(exc).__name__}: {exc}"
            root_report = _error_root(
                root_path,
                error=message,
                archive_path=archive_path,
                state_path=state_path,
                archive_exists=archive_path.is_file(),
                state_existed_on_disk=state_path.is_file(),
            )
            errors.append(f"{root_path}: {message}")
        else:
            if root_report.status != "ok":
                errors.append(f"{root_path}: {root_report.error}")
        roots.append(root_report)
        logger.debug(
            "Inventory root %s: status=%s entries=%d state_path=%s",
            root_report.root,
            root_report.status,
            len(root_report.entries),
            root_report.state_path,
        )

    report = InventoryReport(
        generated_at=now,
        roots=tuple(roots),
        errors=tuple(errors),
        schema_version=INVENTORY_SCHEMA_VERSION,
        read_only=True,
    )
    logger.info(
        "Inventory audit complete: roots=%d, errors=%d",
        len(report.roots),
        len(report.errors),
    )
    return report


def inventory_to_dict(report: InventoryReport) -> dict[str, Any]:
    """Return a JSON-serialisable dict for *report*."""

    return report.to_dict()


def _append_section(lines: list[str], title: str, items: Sequence[str]) -> None:
    if not items:
        return
    lines.append(f"  {title} ({len(items)}):")
    for item in items:
        lines.append(f"    - {item}")


def render_inventory_text(report: InventoryReport) -> str:
    """Human-readable audit text (deterministic; safe to print in read-only)."""

    lines: list[str] = [
        "ytm-sync inventory — read-only audit (no files changed)",
        f"generated: {to_iso(report.generated_at)}  schema: {report.schema_version}  "
        f"roots: {len(report.roots)}  ok: {str(report.ok).lower()}",
    ]
    for root in report.roots:
        lines.append("")
        lines.append(f"Root: {root.root}")
        if root.status != "ok":
            lines.append(f"  status: error")
            lines.append(f"  error: {root.error}")
            continue
        lines.append("  status: ok")
        archive = root.archive
        if archive is not None:
            state_text = "found" if archive.exists else "not found"
            lines.append(
                f"  legacy archive: {archive.path} ({state_text}; records={archive.total_records}, "
                f"unique_ids={archive.unique_video_ids}, path={archive.path_entries}, "
                f"missing_paths={archive.missing_paths}, unavailable={archive.unavailable}, "
                f"bare={archive.bare}, invalid_path={archive.invalid_path_entries}, "
                f"duplicate_ids={len(archive.duplicate_ids)}, malformed={len(archive.malformed)})"
            )
        if root.used_existing_state:
            mode = "existing state database (in-memory snapshot)"
        else:
            mode = "no existing state database"
        if root.simulated_migration:
            mode += "; legacy migration simulated in memory"
        lines.append(f"  state: {mode}; legacy_imported_at={root.legacy_imported_at or 'never'}")
        counts_text = ", ".join(f"{key}={value}" for key, value in root.state_counts.items())
        lines.append(f"  state counts: {counts_text} (total={root.total_items})")
        recon = root.reconciliation
        if recon is not None:
            lines.append(
                "  reconciliation: "
                f"adopted={len(recon.adopted)}, moved={len(recon.relocated)}, "
                f"restored={len(recon.restored_ready)}, marked_missing={len(recon.marked_missing)}, "
                f"duplicate_id_files={len(recon.duplicates)}, "
                f"untracked_foreign={len(recon.untracked_foreign)}, "
                f"skipped_tombstoned_files={len(recon.skipped_tombstones)}"
            )
        lines.append(
            f"  entries: total={len(root.entries)}, legacy_only={len(root.legacy_only_video_ids)}, "
            f"new_only={len(root.new_only_video_ids)}, duplicate_paths={len(root.duplicate_paths)}"
        )

        _append_section(
            lines,
            "legacy path records with missing files (old check_archive would prune; new plan shown per row)",
            [
                f"{item.video_id}  {item.relative_path}  -> new state={item.new_state or 'untracked'}, "
                f"plan={item.new_plan_action}"
                + (f", file at {item.new_relative_path}" if item.recovered and item.new_relative_path else "")
                + (" [recovered/kept: legacy would prune then re-download]" if item.recovered else "")
                for item in root.legacy_missing_paths
            ],
        )
        _append_section(
            lines,
            "untracked tagged files adopted by embedded YouTube id (legacy would not know them)",
            [
                f"{row.video_id}  -> {row.new_relative_path}  (new state={row.new_state}, plan={row.new_plan_action}; "
                f"legacy plan={row.legacy_plan})"
                for row in root.entries
                if row.has_flag("adopted_untracked")
            ],
        )
        _append_section(
            lines,
            "tracked files relocated to a new path (legacy would prune the recorded path and re-download)",
            [
                f"{row.video_id}  {row.legacy_relative_path or '-'} -> {row.new_relative_path}  "
                f"(new state={row.new_state}, plan={row.new_plan_action})"
                for row in root.entries
                if row.has_flag("moved_file")
            ],
        )
        _append_section(
            lines,
            "tombstoned videos omitted by new planner (never adopted/re-downloaded)",
            [
                f"{row.video_id}"
                + ("  [legacy would download: no tombstone concept]" if row.has_flag("tombstoned_legacy_would_download") else "  [legacy archive also skips]")
                for row in root.entries
                if row.has_flag("tombstoned_omitted")
            ],
        )
        _append_section(
            lines,
            "unavailable entries preserved",
            [
                f"{row.video_id}  (legacy UNAVAILABLE -> new {row.new_state}, plan={row.new_plan_action})"
                for row in root.entries
                if row.has_flag("unavailable_preserved")
            ],
        )
        _append_section(
            lines,
            "bare legacy ids preserved (no local file; skipped, never downloaded)",
            [
                f"{row.video_id}  (legacy bare -> new {row.new_state}, plan={row.new_plan_action})"
                for row in root.entries
                if row.has_flag("bare_legacy_preserved")
            ],
        )
        _append_section(
            lines,
            "invalid/unsafe legacy paths preserved as legacy entries (not re-downloaded)",
            [
                f"{row.video_id}  raw={row.legacy_raw_value!r}  -> new {row.new_state}, plan={row.new_plan_action}"
                for row in root.entries
                if row.has_flag("invalid_path_preserved")
            ],
        )
        _append_section(
            lines,
            "duplicate video ids in archive (last value wins)",
            list(root.duplicate_ids),
        )
        _append_section(
            lines,
            "duplicate recorded paths (one local_files owner; other ids kept as legacy aliases)",
            [
                f"{group.relative_path}  ids={', '.join(group.video_ids)}  owner={group.owner_video_id or 'none'}  "
                f"aliases={', '.join(group.aliases) or 'none'}"
                for group in root.duplicate_paths
            ],
        )
        _append_section(
            lines,
            "untracked audio files on disk (not referenced by state)",
            list(root.untracked_files),
        )
        _append_section(lines, "foreign/untagged audio files (no embedded YouTube id)", list(root.foreign_files))
        _append_section(lines, "unreadable audio files", list(root.unreadable_files))
        _append_section(
            lines,
            "files carrying a tombstoned video id (left in place, never adopted)",
            list(root.tombstoned_files),
        )
        _append_section(
            lines,
            "extra files sharing an already-owned embedded YouTube id (duplicates, not adopted)",
            list(root.duplicate_id_files),
        )
        _append_section(
            lines,
            "tracked paths whose embedded YouTube id differs from their owner (audit only; state unchanged)",
            [
                f"{item.relative_path}  owner={item.owner_video_id}  embedded={item.embedded_video_id}"
                for item in root.tracked_id_mismatches
            ],
        )
        _append_section(lines, "skipped symlinked audio files", list(root.skipped_symlinks))
        _append_section(lines, "warnings", list(root.warnings))

    lines.append("")
    if report.ok:
        lines.append(f"summary: {len(report.roots)} root(s) audited, no root errors")
    else:
        lines.append(
            f"summary: {len(report.roots)} root(s) audited, {len(report.errors)} error(s)"
        )
        for error in report.errors:
            lines.append(f"  error: {error}")
    return "\n".join(lines)


def run_inventory(
    settings: Settings,
    *,
    json_output: bool = False,
    out: Callable[[str], Any] = print,
    clock: Callable[[], datetime] | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> int:
    """Build the inventory, print it (text or JSON) and return an exit code.

    Returns ``EXIT_OK`` when every configured root was audited and no root
    error occurred, otherwise ``EXIT_ROOT_FAILURE``.  Inventory is always
    read-only; ``settings.read_only`` is deliberately ignored.
    """

    report = build_inventory(settings, clock=clock, audio_info=audio_info)
    if json_output:
        out(json.dumps(inventory_to_dict(report), indent=2, ensure_ascii=False, sort_keys=False))
    else:
        out(render_inventory_text(report))
    return EXIT_OK if report.ok else EXIT_ROOT_FAILURE


__all__ = [
    "ARTWORK_SOURCE_EMBEDDED_EXISTING",
    "DOWNLOAD_ACTION_VALUES",
    "EXCLUDED_SCAN_DIRS",
    "FLAG_ORDER",
    "INVENTORY_SCHEMA_VERSION",
    "InventoryEntry",
    "InventoryReport",
    "LegacyArchiveSummary",
    "LegacyDuplicatePath",
    "LegacyMissingPath",
    "LibraryReconciliation",
    "LibraryScan",
    "RootInventory",
    "ScannedAudioFile",
    "TrackedPathMismatch",
    "build_inventory",
    "inventory_to_dict",
    "reconcile_library",
    "render_inventory_text",
    "run_inventory",
    "scan_library_audio",
]
