"""Navidrome / Subsonic control job: sync triggers and identity-correct deletion.

Two playlists are controlled:

``spoticheck``
    Non-empty triggers one downloader pass.  The trigger is durably queued in
    every root before any playlist mutation; entries are cleared, by identity
    from fresh snapshots, only after the triggered sync pass completes
    successfully.  A failed pass leaves the entries in place for the next
    control run; ``--forcesync`` coalesces with the trigger into one pass.

``del``
    Each entry is validated (configuration path mapping + confined regular
    audio file inside a configured root).  A durable pending-delete intent is
    recorded before the Navidrome entry is removed by identity from a fresh
    snapshot.  Only after the API acknowledges removal is the local file
    quarantined (atomically moved to ``.ytm-sync/trash``) and the video
    tombstoned.  Missing/unsafe local files and failed API removals leave the
    corresponding file and playlist entry untouched.

Read-only mode performs GETs only and never mutates Navidrome or any file.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..adapters.fs import WriteGate
from ..adapters.legacy import migrate_legacy
from ..adapters.locking import RootJobLock
from ..adapters.path_mapping import (
    AudioTargetCheck,
    PathMapper,
    PathMappingError,
    check_audio_target,
)
from ..adapters.state import StateStore
from ..adapters.subsonic import SubsonicClient, SubsonicEntry, SubsonicError, SubsonicPlaylist
from ..config import Settings
from ..errors import ConfigError, LockError, ReadOnlyViolation
from ..exit_codes import (
    EXIT_CONFIG_ERROR,
    EXIT_CONTROL_FAILURE,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_MAINTENANCE_FAILURE,
    EXIT_ROOT_FAILURE,
)
from ..models import (
    AUDIO_EXTENSIONS,
    ItemState,
    OutcomeKind,
    WorkKind,
    WorkStatus,
)
from ..state_copies import mirror_cold_state, state_db_exists
from ..timeutil import to_iso, utc_now
from . import playlists as playlists_service
from .reporting import (
    PlannedWrite,
    combine_exit_codes,
    render_root_summary,
)
from .sync import (
    SyncAdapters,
    SyncRunResult,
    default_adapters,
    make_run_id,
    run_sync,
)

logger = logging.getLogger("ytm_sync.controls")

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DeletionOutcome:
    playlist_id: str
    playlist_name: str
    reported_path: str
    status: str = "failed"  # deleted | already_missing | failed | would_delete
    title: str = ""
    artist: str = ""
    video_id: str = ""
    relative_path: str = ""
    root: str = ""
    error: str = ""
    quarantine_path: str = ""
    already_missing: bool = False

    @property
    def display_path(self) -> str:
        return self.relative_path or self.reported_path

    def to_dict(self) -> dict[str, Any]:
        return {
            "playlist_id": self.playlist_id,
            "playlist_name": self.playlist_name,
            "reported_path": self.reported_path,
            "status": self.status,
            "title": self.title,
            "artist": self.artist,
            "video_id": self.video_id,
            "relative_path": self.relative_path,
            "root": self.root,
            "error": self.error,
            "quarantine_path": self.quarantine_path,
            "already_missing": self.already_missing,
        }


@dataclass(slots=True)
class RemovalOutcome:
    playlist_id: str
    playlist_name: str
    reported_path: str = ""
    title: str = ""
    artist: str = ""
    status: str = "failed"  # removed | already_absent | failed | would_clear
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "playlist_id": self.playlist_id,
            "playlist_name": self.playlist_name,
            "reported_path": self.reported_path,
            "title": self.title,
            "artist": self.artist,
            "status": self.status,
            "error": self.error,
        }


@dataclass(slots=True)
class ControlResult:
    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    read_only: bool = False
    exit_code: int = EXIT_OK
    skipped_reason: str = ""
    deletion_outcomes: list[DeletionOutcome] = field(default_factory=list)
    removal_outcomes: list[RemovalOutcome] = field(default_factory=list)
    sync_result: SyncRunResult | None = None
    playlist_results: list[dict[str, Any]] = field(default_factory=list)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors_notified: bool = False

    @property
    def deleted_count(self) -> int:
        return sum(1 for o in self.deletion_outcomes if o.status == "deleted")

    @property
    def failed_deletion_count(self) -> int:
        return sum(1 for o in self.deletion_outcomes if o.status == "failed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": to_iso(self.started_at),
            "finished_at": to_iso(self.finished_at) if self.finished_at else None,
            "read_only": self.read_only,
            "exit_code": self.exit_code,
            "skipped_reason": self.skipped_reason,
            "deleted_count": self.deleted_count,
            "failed_deletion_count": self.failed_deletion_count,
            "deletion_outcomes": [o.to_dict() for o in self.deletion_outcomes],
            "removal_outcomes": [o.to_dict() for o in self.removal_outcomes],
            "playlists": list(self.playlist_results),
            "notifications": list(self.notifications),
            "errors": list(self.errors),
            "notes": list(self.notes),
            "sync": self.sync_result.to_dict() if self.sync_result is not None else None,
        }


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _redact(settings: Settings, value: object) -> str:
    return settings.redact(value)


@dataclass(frozen=True, slots=True)
class _EntryIdentity:
    playlist_entry_id: str
    song_id: str
    path: str
    occurrence: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "_EntryIdentity":
        entry = payload.get("entry") if isinstance(payload.get("entry"), Mapping) else {}
        return cls(
            playlist_entry_id=str(entry.get("playlist_entry_id") or ""),
            song_id=str(entry.get("song_id") or ""),
            path=str(entry.get("path") or ""),
            occurrence=int(payload.get("occurrence") or 0),
        )

    @classmethod
    def from_entry(cls, entry: SubsonicEntry, occurrence: int) -> "_EntryIdentity":
        return cls(
            playlist_entry_id=entry.playlist_entry_id or "",
            song_id=entry.song_id or "",
            path=entry.path or "",
            occurrence=occurrence,
        )


def _entry_matches(candidate: SubsonicEntry, identity: _EntryIdentity) -> bool:
    if identity.playlist_entry_id:
        return bool(candidate.playlist_entry_id) and candidate.playlist_entry_id == identity.playlist_entry_id
    if identity.song_id:
        return bool(candidate.song_id) and candidate.song_id == identity.song_id
    return bool(identity.path) and candidate.path == identity.path


def _locate_entry_index(
    entries: Sequence[SubsonicEntry], identity: _EntryIdentity
) -> int | None:
    """Find the index in a FRESH snapshot matching a target entry identity.

    If the server only exposes song ids (real Navidrome: no playlistEntryId),
    duplicate occurrences of the same song are distinguished by occurrence
    ordinal.  When a prior duplicate was already removed the ordinal may be
    out of range; falling back to the last remaining identical occurrence is
    still the same song/path identity.
    """

    candidates = [pos for pos, entry in enumerate(entries) if _entry_matches(entry, identity)]
    if not candidates:
        return None
    if identity.playlist_entry_id:
        return candidates[0]
    ordinal = max(0, identity.occurrence)
    return candidates[min(ordinal, len(candidates) - 1)]


def _occurrences_for_entries(entries: Sequence[SubsonicEntry]) -> list[int]:
    counts: dict[tuple[str, str, str], int] = {}
    occurrences: list[int] = []
    for entry in entries:
        if entry.playlist_entry_id:
            key = ("entry", entry.playlist_entry_id, "")
        elif entry.song_id:
            key = ("song", entry.song_id, "")
        else:
            key = ("path", entry.path, "")
        count = counts.get(key, 0)
        occurrences.append(count)
        counts[key] = count + 1
    return occurrences


def _dedupe_fragment(entry: SubsonicEntry) -> str:
    if entry.playlist_entry_id:
        return f"entry:{entry.playlist_entry_id}"
    if entry.song_id:
        return f"song:{entry.song_id}"
    import hashlib

    return "path:" + hashlib.sha1((entry.path or "").encode("utf-8", "replace")).hexdigest()


def _pending_delete_key(playlist_id: str, entry: SubsonicEntry, occurrence: int) -> str:
    return f"del:{playlist_id}:{_dedupe_fragment(entry)}:{occurrence}"


def _valid_video_id(value: str | None) -> str:
    text = (value or "").strip()
    return text if _VIDEO_ID_RE.match(text) else ""


def format_deleted_songs_notification(
    deleted_paths: Sequence[str], failed: Sequence[tuple[str, str]]
) -> tuple[str, str]:
    count = len(deleted_paths)
    title = "Deleted Songs"
    lines = [f"Deleted {count} song{'s' if count != 1 else ''}"]
    for path in deleted_paths:
        lines.append(f" - {path}")
    if failed:
        lines.append(f"Failed to delete {len(failed)} song{'s' if len(failed) != 1 else ''}:")
        for path, reason in failed:
            lines.append(f" - {path}: {reason}")
    return title, "\n".join(lines)


def _mapper(settings: Settings) -> PathMapper:
    return PathMapper(settings.roots, settings.navidrome.path_mappings)


def render_control_summary(result: ControlResult) -> str:
    lines: list[str] = []
    mode = " (read-only: no files or playlists were changed)" if result.read_only else ""
    lines.append(f"Navidrome control run {result.run_id}{mode}")
    if result.skipped_reason:
        lines.append(f"  skipped: {result.skipped_reason}")
    if result.deletion_outcomes:
        lines.append("  deletions:")
        for outcome in result.deletion_outcomes:
            label = f"{outcome.reported_path or outcome.relative_path}"
            if outcome.status == "deleted":
                extra = f" -> {outcome.quarantine_path or '.ytm-sync/trash'}"
                lines.append(f"    - deleted: {label}{extra}")
            elif outcome.status == "already_missing":
                lines.append(f"    - already missing (playlist entry removed): {label}")
            elif outcome.status == "would_delete":
                lines.append(f"    - would delete: {label} ({outcome.root}/{outcome.relative_path}; video={outcome.video_id or '?'})")
            else:
                lines.append(f"    - FAILED: {label}: {outcome.error}")
    if result.removal_outcomes:
        lines.append("  spoticheck:")
        for outcome in result.removal_outcomes:
            label = outcome.reported_path or outcome.title
            if outcome.status == "would_clear":
                lines.append(f"    - would clear: {label}")
            elif outcome.status in {"removed", "already_absent"}:
                lines.append(f"    - {outcome.status}: {label}")
            else:
                lines.append(f"    - FAILED to clear: {label}: {outcome.error}")
    if result.playlist_results:
        lines.append("  playlists:")
        for playlist in result.playlist_results:
            lines.append(
                f"    - {playlist.get('status', '')}: playlists/{playlist.get('filename', '')} "
                f"included={playlist.get('included', 0)} omitted={playlist.get('omitted', 0)}"
            )
    if result.sync_result is not None:
        lines.append("  sync:")
        for root_result in result.sync_result.roots:
            for line in render_root_summary(root_result).splitlines():
                lines.append("    " + line)
    for notification in result.notifications:
        lines.append(
            f"  notification: {notification.get('status', '')} {notification.get('title', '')!r}"
        )
    for note in result.notes:
        lines.append(f"  note: {note}")
    for error in result.errors:
        lines.append(f"  error: {error}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Read-only validation plan
# ---------------------------------------------------------------------------


def _plan_deletions_read_only(
    settings: Settings,
    del_playlists: Sequence[SubsonicPlaylist],
    *,
    audio_info: Callable[[Path], Any],
) -> list[DeletionOutcome]:
    mapper = _mapper(settings)
    outcomes: list[DeletionOutcome] = []
    for playlist in del_playlists:
        for entry in playlist.entries:
            base = DeletionOutcome(
                playlist_id=playlist.id,
                playlist_name=playlist.name or "del",
                reported_path=entry.path,
                title=entry.title,
                artist=entry.artist,
            )
            try:
                mapped = mapper.resolve(entry.path)
            except PathMappingError as exc:
                base.status = "failed"
                base.error = f"path mapping rejected: {exc}"
                outcomes.append(base)
                continue
            base.root = str(mapped.root)
            base.relative_path = mapped.relative_path
            check = check_audio_target(mapped.root, mapped.relative_path)
            if not check.ok:
                base.status = "failed"
                base.error = check.error
                outcomes.append(base)
                continue
            info = audio_info(check.path) if check.path is not None else None
            base.video_id = _valid_video_id(getattr(info, "youtube_id", ""))
            base.status = "would_delete"
            outcomes.append(base)
    return outcomes


# ---------------------------------------------------------------------------
# Writable deletion processing for one root
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _DeleteCandidate:
    playlist_id: str
    playlist_name: str
    entry: SubsonicEntry
    occurrence: int
    initial_index: int
    mapped_root: Path
    relative_path: str


def _process_root_deletions(
    root: Path,
    candidates: Sequence[_DeleteCandidate],
    *,
    settings: Settings,
    subsonic: SubsonicClient,
    adapters: SyncAdapters,
    audio_info: Callable[[Path], Any],
    clock: Callable[[], datetime],
    run_id: str,
    result: ControlResult,
) -> None:
    """Process deletion intents/pending cleanup for one root under its job lock."""

    root = Path(root)
    lock: RootJobLock | None = None
    store: StateStore | None = None
    control_failed = False
    try:
        lock = RootJobLock(root, state_dir=settings.state_dir)
        if not lock.acquire():
            message = "root job lock is busy (sync or another control job is running); deletion deferred"
            logger.warning(
                "Root %s: job lock busy; deletion/cleanup deferred (candidates=%d)",
                root,
                len(candidates),
            )
            for cand in candidates:
                result.deletion_outcomes.append(
                    DeletionOutcome(
                        playlist_id=cand.playlist_id,
                        playlist_name=cand.playlist_name,
                        reported_path=cand.entry.path,
                        title=cand.entry.title,
                        artist=cand.entry.artist,
                        relative_path=cand.relative_path,
                        root=str(root),
                        status="failed",
                        error=message,
                    )
                )
            if candidates:
                result.errors.append(f"{root}: {message}")
                result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
            else:
                result.notes.append(
                    f"{root}: pending deletion cleanup was not checked because the root is busy; it will be retried next control run"
                )
            return
        store = StateStore.open(
            root,
            read_only=False,
            clock=clock,
            state_dir=settings.state_dir,
        )
        gate = WriteGate(read_only=False, root=root)
        logger.info(
            "Root %s: processing deletion candidates=%d (state=%s)",
            root,
            len(candidates),
            store.db_path or "in-memory",
        )
        # A control job may be the first command run against a legacy library.
        # Import downloaded.txt into state (never modifying the text archive)
        # so local path -> YouTube id mappings are available to deletion.
        if not store.legacy_imported:
            migrate_legacy(store, root, now=clock(), audio_info=audio_info)
            store.set_meta("legacy_archive_imported_at", to_iso(clock()))
        for cand in candidates:
            outcome = _record_delete_intent(
                root,
                cand,
                store=store,
                audio_info=audio_info,
                clock=clock,
            )
            if outcome is not None:
                result.deletion_outcomes.append(outcome)
                if outcome.status == "failed":
                    control_failed = True

        pending = store.list_pending_work(kind=WorkKind.DELETE)
        logger.info(
            "Root %s: pending deletion cleanup rows=%d, new candidates=%d",
            root,
            len(pending),
            len(candidates),
        )
        if pending or candidates:
            local_failures = _process_pending_deletions(
                root,
                pending,
                store=store,
                gate=gate,
                settings=settings,
                subsonic=subsonic,
                audio_info=audio_info,
                clock=clock,
                run_id=run_id,
                result=result,
            )
            if local_failures:
                control_failed = True

        # Playlist export must reflect tombstones / quarantined files.
        try:
            report = playlists_service.regenerate_playlists(
                store,
                root,
                read_only=False,
                gate=gate,
                audio_info=audio_info,
            )
            result.playlist_results.extend(
                [entry.to_dict() for entry in report.results]
            )
            logger.info(
                "Root %s: regenerated %d playlist(s) after deletion phase",
                root,
                len(report.results),
            )
            if getattr(report, "errors", ()):
                for err in report.errors:
                    logger.warning("Root %s: playlist update after deletion failed: %s", root, _redact(settings, err))
                    result.errors.append(_redact(settings, f"{root}: playlist update failed: {err}"))
                control_failed = True
        except Exception as exc:
            logger.warning("Root %s: playlist update after deletion failed: %s", root, _redact(settings, exc))
            result.errors.append(_redact(settings, f"{root}: playlist update failed: {exc}"))
            control_failed = True
        if control_failed:
            result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
    except Exception as exc:
        message = _redact(settings, f"{root}: deletion processing failed: {type(exc).__name__}: {exc}")
        logger.error("Root %s: deletion processing failed: %s", root, message)
        result.errors.append(message)
        if not candidates:
            result.notes.append(message)
        for cand in candidates:
            if not any(
                o.playlist_id == cand.playlist_id
                and o.reported_path == cand.entry.path
                and o.status == "failed"
                for o in result.deletion_outcomes
            ):
                result.deletion_outcomes.append(
                    DeletionOutcome(
                        playlist_id=cand.playlist_id,
                        playlist_name=cand.playlist_name,
                        reported_path=cand.entry.path,
                        title=cand.entry.title,
                        artist=cand.entry.artist,
                        relative_path=cand.relative_path,
                        root=str(root),
                        status="failed",
                        error="deletion processing failed before completion",
                    )
                )
        result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        if lock is not None and lock.held:
            lock.release()


def _resolve_video_id(
    store: StateStore,
    check: AudioTargetCheck,
    *,
    audio_info: Callable[[Path], Any],
) -> tuple[str, str, str]:
    """Return (video_id, note, error) using embedded id then state path lookup."""

    state_id = ""
    if check.relative_path:
        lf = store.get_local_file_by_path(check.relative_path)
        if lf is not None:
            state_id = _valid_video_id(lf.video_id)
    embedded = ""
    if check.path is not None:
        info = audio_info(check.path)
        embedded = _valid_video_id(getattr(info, "youtube_id", ""))
    if embedded and state_id and embedded != state_id:
        return embedded, f"embedded youtube_id {embedded} differs from state mapping {state_id}; using embedded id", ""
    video_id = embedded or state_id
    if not video_id:
        return "", "", "cannot determine the YouTube video id (no embedded youtube_id tag and no state mapping for this path)"
    return video_id, "", ""


def _record_delete_intent(
    root: Path,
    cand: _DeleteCandidate,
    *,
    store: StateStore,
    audio_info: Callable[[Path], Any],
    clock: Callable[[], datetime],
) -> DeletionOutcome | None:
    """Validate a del candidate and durably record a pending delete intent.

    Returns None when the intent was recorded (new or already existing); returns
    a failed outcome (and records nothing) when local validation fails.
    """

    entry = cand.entry
    base = DeletionOutcome(
        playlist_id=cand.playlist_id,
        playlist_name=cand.playlist_name,
        reported_path=entry.path,
        title=entry.title,
        artist=entry.artist,
        relative_path=cand.relative_path,
        root=str(root),
    )
    # Re-validate local target under the root lock; files may have changed
    # since the pre-lock scan.
    check = check_audio_target(root, cand.relative_path)
    if not check.ok:
        base.status = "failed"
        base.error = check.error or f"local target is not deletable ({check.status})"
        return base
    video_id, note, error = _resolve_video_id(store, check, audio_info=audio_info)
    if error:
        base.status = "failed"
        base.error = error
        return base
    base.video_id = video_id
    if note:
        # Keep the note visible without failing the deletion.
        # (recorded as an informational error entry by caller via result.notes)
        pass

    payload: dict[str, Any] = {
        "playlist_id": cand.playlist_id,
        "playlist_name": cand.playlist_name,
        "entry": {
            "playlist_entry_id": entry.playlist_entry_id or "",
            "song_id": entry.song_id or "",
            "path": entry.path or "",
            "title": entry.title or "",
            "artist": entry.artist or "",
        },
        "occurrence": cand.occurrence,
        "initial_index": cand.initial_index,
        "reported_path": entry.path or "",
        "root": str(root),
        "relative_path": cand.relative_path,
        "video_id": video_id,
    }
    key = _pending_delete_key(cand.playlist_id, entry, cand.occurrence)
    try:
        store.create_pending_work(
            WorkKind.DELETE,
            key,
            payload,
            status=WorkStatus.PENDING,
            now=clock(),
        )
    except Exception as exc:
        base.status = "failed"
        base.error = f"could not record pending deletion intent: {exc}"
        return base
    return None


def _process_pending_deletions(
    root: Path,
    pending: Sequence[Any],
    *,
    store: StateStore,
    gate: WriteGate,
    settings: Settings,
    subsonic: SubsonicClient,
    audio_info: Callable[[Path], Any],
    clock: Callable[[], datetime],
    run_id: str,
    result: ControlResult,
) -> bool:
    """Process pending deletion intents for one root; return True on any failure."""

    had_failure = False

    def _sort_key(work: Any) -> tuple[int, int, int]:
        payload = work.payload if isinstance(work.payload, Mapping) else {}
        return (
            -int(payload.get("initial_index") or 0),
            -int(payload.get("occurrence") or 0),
            -int(work.id),
        )

    for work in sorted(pending, key=_sort_key):
        payload = dict(work.payload) if isinstance(work.payload, Mapping) else {}
        playlist_id = str(payload.get("playlist_id") or "")
        playlist_name = str(payload.get("playlist_name") or "del")
        entry_payload = payload.get("entry") if isinstance(payload.get("entry"), Mapping) else {}
        reported_path = str(payload.get("reported_path") or entry_payload.get("path") or "")
        title = str(entry_payload.get("title") or "")
        artist = str(entry_payload.get("artist") or "")
        video_id = _valid_video_id(str(payload.get("video_id") or ""))
        relative_path = str(payload.get("relative_path") or "")
        identity = _EntryIdentity.from_payload(payload)
        logger.info(
            "Deleting track %r [%s] from playlist %r: %s -> %s (video=%s)",
            title or reported_path,
            playlist_name,
            playlist_id,
            reported_path,
            relative_path,
            video_id or "?",
        )

        def fail(message: str, *, bump: bool = True) -> DeletionOutcome:
            nonlocal had_failure
            had_failure = True
            safe = _redact(settings, message)
            logger.warning(
                "Deletion issue for %s [%s] (will retry=%s): %s",
                title or relative_path or reported_path,
                video_id or "?",
                bump,
                safe,
            )
            try:
                store.update_pending_work(
                    work.id,
                    now=clock(),
                    last_error=safe,
                    bump_attempts=bump,
                )
            except Exception:
                pass
            return DeletionOutcome(
                playlist_id=playlist_id,
                playlist_name=playlist_name,
                reported_path=reported_path,
                title=title,
                artist=artist,
                video_id=video_id,
                relative_path=relative_path,
                root=str(root),
                status="failed",
                error=safe,
            )

        if not playlist_id or not video_id or not relative_path or not isinstance(work.payload, Mapping):
            result.deletion_outcomes.append(fail("pending deletion record is malformed"))
            continue

        server_removed = work.status == WorkStatus.SERVER_REMOVED

        # ---- Step 1: remove the corresponding playlist entry by identity ----
        if not server_removed:
            try:
                fresh = subsonic.get_playlist(playlist_id)
            except Exception as exc:
                result.deletion_outcomes.append(
                    fail(f"could not fetch fresh playlist snapshot for identity check: {exc}")
                )
                continue
            target_index = _locate_entry_index(fresh.entries, identity)
            if target_index is not None:
                try:
                    subsonic.remove_entry(playlist_id, target_index)
                    logger.info(
                        "Navidrome playlist entry removed: %s [%s] from %r (index %d)",
                        title or reported_path,
                        video_id,
                        playlist_name,
                        target_index,
                    )
                except Exception as exc:
                    result.deletion_outcomes.append(
                        fail(f"Navidrome playlist removal failed: {exc}")
                    )
                    continue
            # Either the API acknowledged removal or the entry is already gone;
            # in both cases the server side no longer contains the target entry.
            try:
                store.update_pending_work(
                    work.id,
                    now=clock(),
                    status=WorkStatus.SERVER_REMOVED,
                    last_error=None,
                    bump_attempts=True,
                    run_id=run_id,
                )
            except Exception as exc:
                result.deletion_outcomes.append(
                    fail(f"playlist entry was removed but the stage could not be persisted: {exc}", bump=False)
                )
                continue
            server_removed = True

        # ---- Step 2: durable tombstone (after server acknowledgement) --------
        # Tombstone first so a crash/quarantine failure can never resurrect the
        # track; the file is then moved atomically to quarantine.
        try:
            store.record_tombstone(
                video_id,
                relative_path=relative_path,
                reason="navidrome_delete",
                now=clock(),
            )
            try:
                store.delete_publish_journal(video_id)
            except Exception:
                pass
        except Exception as exc:
            result.deletion_outcomes.append(
                fail(f"playlist entry removed but tombstone could not be recorded: {exc}")
            )
            continue
        logger.info("Tombstoned %s [%s] at %s", title or video_id, video_id, relative_path)

        # ---- Step 3: quarantine the local file -------------------------------
        target = check_audio_target(root, relative_path)
        if target.status == "missing":
            logger.info(
                "Deletion cleanup: local file already missing for %s [%s] (%s)",
                title or video_id,
                video_id,
                relative_path,
            )
            try:
                store.delete_pending_work(work.id)
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"{root}: could not clear pending deletion {work.id}: {exc}")
                )
                had_failure = True
            result.deletion_outcomes.append(
                DeletionOutcome(
                    playlist_id=playlist_id,
                    playlist_name=playlist_name,
                    reported_path=reported_path,
                    title=title,
                    artist=artist,
                    video_id=video_id,
                    relative_path=relative_path,
                    root=str(root),
                    status="already_missing",
                    already_missing=True,
                )
            )
            continue
        if target.status != "ok":
            result.deletion_outcomes.append(
                fail(f"local file was tombstoned but not quarantined: {target.error}")
            )
            continue

        try:
            trash_path = gate.quarantine(root, relative_path, now=clock())
            logger.info(
                "Quarantined %s [%s]: %s -> %s",
                title or video_id,
                video_id,
                relative_path,
                trash_path,
            )
        except FileNotFoundError:
            try:
                store.delete_pending_work(work.id)
            except Exception:
                pass
            result.deletion_outcomes.append(
                DeletionOutcome(
                    playlist_id=playlist_id,
                    playlist_name=playlist_name,
                    reported_path=reported_path,
                    title=title,
                    artist=artist,
                    video_id=video_id,
                    relative_path=relative_path,
                    root=str(root),
                    status="already_missing",
                    already_missing=True,
                )
            )
            continue
        except Exception as exc:
            result.deletion_outcomes.append(
                fail(f"playlist entry removed and tombstone recorded, but quarantine failed (will retry): {exc}")
            )
            continue

        try:
            store.delete_pending_work(work.id)
        except Exception as exc:
            # File is quarantined and tombstone exists; pending row will be
            # cleaned up on the next control run (target missing).
            result.errors.append(
                _redact(settings, f"{root}: deleted {relative_path} but could not clear pending deletion: {exc}")
            )
            had_failure = True
        result.deletion_outcomes.append(
            DeletionOutcome(
                playlist_id=playlist_id,
                playlist_name=playlist_name,
                reported_path=reported_path,
                title=title,
                artist=artist,
                video_id=video_id,
                relative_path=relative_path,
                root=str(root),
                status="deleted",
                quarantine_path=str(trash_path),
            )
        )
    return had_failure


# ---------------------------------------------------------------------------
# spoticheck clearing
# ---------------------------------------------------------------------------


def _clear_playlist_entries_by_identity(
    subsonic: SubsonicClient,
    playlist: SubsonicPlaylist,
    *,
    read_only: bool = False,
    settings: Settings | None = None,
) -> list[RemovalOutcome]:
    """Clear a playlist's entries by identity using fresh snapshots (descending)."""

    initial = list(playlist.entries)
    occurrences = _occurrences_for_entries(initial)
    targets = sorted(
        zip(initial, occurrences),
        key=lambda pair: -pair[0].index,
    )
    outcomes: list[RemovalOutcome] = []
    for entry, occurrence in targets:
        base = RemovalOutcome(
            playlist_id=playlist.id,
            playlist_name=playlist.name or "spoticheck",
            reported_path=entry.path,
            title=entry.title,
            artist=entry.artist,
        )
        if read_only:
            base.status = "would_clear"
            outcomes.append(base)
            continue
        identity = _EntryIdentity.from_entry(entry, occurrence)
        try:
            fresh = subsonic.get_playlist(playlist.id)
        except Exception as exc:
            base.status = "failed"
            message = f"could not fetch fresh playlist snapshot: {exc}"
            base.error = _redact(settings, message) if settings is not None else message
            outcomes.append(base)
            continue
        target_index = _locate_entry_index(fresh.entries, identity)
        if target_index is None:
            base.status = "already_absent"
            outcomes.append(base)
            continue
        try:
            subsonic.remove_entry(playlist.id, target_index)
        except Exception as exc:
            base.status = "failed"
            message = f"Navidrome playlist removal failed: {exc}"
            base.error = _redact(settings, message) if settings is not None else message
            outcomes.append(base)
            continue
        base.status = "removed"
        outcomes.append(base)
    return outcomes


# ---------------------------------------------------------------------------
# Sync request queueing
# ---------------------------------------------------------------------------


def _queue_sync_requests(
    settings: Settings,
    *,
    requested_by: str,
    clock: Callable[[], datetime],
) -> tuple[list[Path], list[tuple[Path, str]]]:
    queued: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for root in settings.roots:
        if not root.exists() or not root.is_dir():
            failures.append((root, "root directory does not exist or is not a directory"))
            continue
        store: StateStore | None = None
        try:
            store = StateStore.open(
                root,
                read_only=False,
                clock=clock,
                state_dir=settings.state_dir,
            )
            store.request_sync(requested_by=requested_by, now=clock())
            queued.append(root)
        except Exception as exc:
            failures.append((root, _redact(settings, f"{type(exc).__name__}: {exc}")))
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
    return queued, failures


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_control(
    settings: Settings,
    *,
    subsonic: SubsonicClient | None = None,
    adapters: SyncAdapters | None = None,
    clock: Callable[[], datetime] = utc_now,
    force_sync: bool = False,
    progress: Callable[[str], None] | None = None,
) -> ControlResult:
    """Run one Navidrome control pass (sync trigger and/or deletion)."""

    # Raises ConfigError (fatal, handled by CLI) before any API call.
    settings.navidrome.require_ready()
    started = clock()
    run_id = make_run_id(started)
    result = ControlResult(run_id=run_id, started_at=started, read_only=settings.read_only)
    actual_adapters = adapters if adapters is not None else default_adapters(settings)
    client = subsonic or SubsonicClient(
        settings.navidrome,
        read_only=settings.read_only,
    )
    from ..adapters.audio import read_audio_info

    audio_info = actual_adapters.audio_info or read_audio_info
    logger.info(
        "Control job %s: %s; roots: %s",
        run_id,
        "read-only plan (Navidrome GET only)" if settings.read_only else "writable",
        ", ".join(str(r) for r in settings.roots),
    )
    try:
        result = _run_control_inner(
            settings,
            result,
            client=client,
            adapters=actual_adapters,
            audio_info=audio_info,
            clock=clock,
            force_sync=force_sync,
            run_id=run_id,
            progress=progress,
        )
    except ConfigError:
        raise
    except Exception as exc:
        message = _redact(settings, f"unhandled control error: {type(exc).__name__}: {exc}")
        logger.error("Control job %s failed unexpectedly: %s", run_id, message)
        result.errors.append(message)
        result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
        _notify_control_error(settings, actual_adapters, result, message)
        result.finished_at = clock()
    # A completed (or partially completed) mutating command mirrors each
    # root's active DB into the in-library cold copy, including when a
    # deletion/worker error was reported above.
    if not settings.read_only and settings.state_dir is not None and not result.skipped_reason:
        for root in settings.roots:
            if not root.exists() or not root.is_dir():
                continue
            try:
                cold_path = mirror_cold_state(
                    root,
                    settings.state_dir,
                    library_timeout=settings.tools.cold_mirror_timeout_seconds,
                )
                if cold_path is not None:
                    logger.info(
                        "Root %s: cold state copy updated -> %s", root, cold_path
                    )
            except Exception as exc:
                logger.error("Root %s: cold state mirror failed: %s", root, exc)
                message = _redact(
                    settings,
                    f"{root}: cold state backup failed: {type(exc).__name__}: {exc}",
                )
                result.errors.append(message)
                result.exit_code = combine_exit_codes(
                    [result.exit_code, EXIT_ROOT_FAILURE]
                )
    logger.info(
        "Control job %s finished: exit=%d (deleted=%d, failed_deletions=%d, spoticheck_removed=%d, spoticheck_outcomes=%d)",
        result.run_id,
        result.exit_code,
        result.deleted_count,
        result.failed_deletion_count,
        sum(1 for o in result.removal_outcomes if o.status == "removed"),
        len(result.removal_outcomes),
    )
    return result


def _notify_control_error(
    settings: Settings,
    adapters: SyncAdapters | None,
    result: ControlResult,
    message: str,
) -> None:
    if settings.read_only or adapters is None or adapters.notifier is None:
        return
    if getattr(adapters.notifier, "enabled", True) is False:
        return
    title = "EXCEPTION in ytm-sync control"
    try:
        delivered = bool(adapters.notifier.send(title, message))
    except Exception:
        delivered = False
    result.notifications.append(
        {"title": title, "body": message, "status": "sent" if delivered else "failed"}
    )
    result.errors_notified = True


def _send_deletion_notification(
    settings: Settings,
    adapters: SyncAdapters | None,
    result: ControlResult,
) -> None:
    if not result.deletion_outcomes:
        return
    deleted_paths = [
        o.display_path for o in result.deletion_outcomes if o.status == "deleted"
    ]
    failed = [
        (o.display_path, o.error) for o in result.deletion_outcomes if o.status == "failed"
    ]
    if not deleted_paths and not failed:
        # Read-only "would_delete" outcomes: no notification is sent.
        if result.read_only:
            result.notifications.append(
                {
                    "title": "Deleted Songs",
                    "body": f"Would delete {sum(1 for o in result.deletion_outcomes if o.status == 'would_delete')} songs (read-only)",
                    "status": "suppressed_read_only",
                }
            )
        return
    title, body = format_deleted_songs_notification(deleted_paths, failed)
    if settings.read_only:
        result.notifications.append(
            {"title": title, "body": body, "status": "suppressed_read_only"}
        )
        return
    if adapters is None or adapters.notifier is None or getattr(adapters.notifier, "enabled", True) is False:
        result.notifications.append({"title": title, "body": body, "status": "disabled"})
        return
    try:
        delivered = bool(adapters.notifier.send(title, body))
    except Exception:
        delivered = False
    result.notifications.append(
        {"title": title, "body": body, "status": "sent" if delivered else "failed"}
    )
    if not delivered:
        result.notes.append("ntfy deletion report failed (deletion unaffected)")


def _run_control_inner(
    settings: Settings,
    result: ControlResult,
    *,
    client: SubsonicClient,
    adapters: SyncAdapters,
    audio_info: Callable[[Path], Any],
    clock: Callable[[], datetime],
    force_sync: bool,
    run_id: str,
    progress: Callable[[str], None] | None,
) -> ControlResult:
    read_only = settings.read_only
    mapper = _mapper(settings)

    # ---- fetch playlist headers --------------------------------------------
    logger.info("Fetching Navidrome playlist headers ...")
    try:
        headers = client.get_playlists()
    except Exception as exc:
        message = _redact(settings, f"could not list Navidrome playlists: {exc}")
        result.errors.append(message)
        result.exit_code = EXIT_CONTROL_FAILURE
        _notify_control_error(settings, adapters, result, message)
        result.finished_at = clock()
        return result
    del_headers = [p for p in headers if p.name == "del"]
    spoticheck_headers = [p for p in headers if p.name == "spoticheck"]
    logger.info(
        "Navidrome playlists: total=%d del=%d spoticheck=%d",
        len(headers),
        len(del_headers),
        len(spoticheck_headers),
    )
    logger.debug(
        "Navidrome playlist names: %s",
        ", ".join(f"{p.name}[{p.id}]" for p in headers) or "(none)",
    )

    # ---- read-only mode ----------------------------------------------------
    if read_only:
        del_playlists: list[SubsonicPlaylist] = []
        for header in del_headers:
            try:
                del_playlists.append(client.get_playlist(header.id))
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"could not read Navidrome playlist 'del' ({header.id}): {exc}")
                )
                result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
        result.deletion_outcomes.extend(
            _plan_deletions_read_only(settings, del_playlists, audio_info=audio_info)
        )
        logger.info(
            "Read-only deletion plan: %d outcome(s) (%d would_delete, %d failed)",
            len(result.deletion_outcomes),
            sum(1 for o in result.deletion_outcomes if o.status == "would_delete"),
            sum(1 for o in result.deletion_outcomes if o.status == "failed"),
        )
        if any(o.status == "failed" for o in result.deletion_outcomes):
            result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])

        spoticheck_playlists: list[SubsonicPlaylist] = []
        for header in spoticheck_headers:
            try:
                spoticheck_playlists.append(client.get_playlist(header.id))
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"could not read Navidrome playlist 'spoticheck' ({header.id}): {exc}")
                )
                result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
        for playlist in spoticheck_playlists:
            if playlist.entries:
                result.removal_outcomes.extend(
                    _clear_playlist_entries_by_identity(client, playlist, read_only=True)
                )
                result.notes.append(
                    f"read-only: would clear {len(playlist.entries)} entries from spoticheck playlist {playlist.id!r} and run sync"
                )
        spoticheck_has_entries = any(bool(p.entries) for p in spoticheck_playlists)
        if spoticheck_has_entries or force_sync:
            if progress is not None:
                progress("Planning read-only sync pass ...")
            result.sync_result = run_sync(
                settings,
                adapters=adapters,
                clock=clock,
                run_id=run_id,
                trigger_only=False,
                progress=progress,
            )
            result.exit_code = combine_exit_codes(
                [result.exit_code, result.sync_result.exit_code]
            )
        _send_deletion_notification(settings, adapters, result)
        result.finished_at = clock()
        return result

    # ---- writable mode: global control lock --------------------------------
    existing_roots = [r for r in settings.roots if r.exists() and r.is_dir()]
    control_lock: RootJobLock | None = None
    if existing_roots:
        try:
            control_lock = RootJobLock(
                existing_roots[0],
                name="control",
                state_dir=settings.state_dir,
            )
            if not control_lock.acquire():
                result.skipped_reason = "another control job is already running"
                result.notes.append(result.skipped_reason)
                result.exit_code = EXIT_OK
                result.finished_at = clock()
                return result
        except LockError as exc:
            message = _redact(settings, f"could not acquire control lock: {exc}")
            result.errors.append(message)
            result.exit_code = EXIT_CONTROL_FAILURE
            _notify_control_error(settings, adapters, result, message)
            result.finished_at = clock()
            return result

    try:
        # ---- gather full del and spoticheck snapshots ----------------------
        del_playlists = []
        for header in del_headers:
            try:
                del_playlists.append(client.get_playlist(header.id))
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"could not read Navidrome playlist 'del' ({header.id}): {exc}")
                )
                result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
        spoticheck_playlists = []
        for header in spoticheck_headers:
            try:
                spoticheck_playlists.append(client.get_playlist(header.id))
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"could not read Navidrome playlist 'spoticheck' ({header.id}): {exc}")
                )
                result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])

        logger.info(
            "Control snapshots: del playlists=%d entries=%d; spoticheck playlists=%d entries=%d",
            len(del_playlists),
            sum(len(p.entries) for p in del_playlists),
            len(spoticheck_playlists),
            sum(len(p.entries) for p in spoticheck_playlists),
        )

        # ---- deletion phase -------------------------------------------------
        candidates_by_root: dict[str, list[_DeleteCandidate]] = {}
        candidate_roots_order: list[Path] = []
        for playlist in del_playlists:
            occurrences = _occurrences_for_entries(playlist.entries)
            for entry, occurrence in zip(playlist.entries, occurrences):
                try:
                    mapped = mapper.resolve(entry.path)
                except PathMappingError as exc:
                    result.deletion_outcomes.append(
                        DeletionOutcome(
                            playlist_id=playlist.id,
                            playlist_name=playlist.name or "del",
                            reported_path=entry.path,
                            title=entry.title,
                            artist=entry.artist,
                            status="failed",
                            error=f"path mapping rejected: {exc}",
                        )
                    )
                    result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
                    continue
                check = check_audio_target(mapped.root, mapped.relative_path)
                if not check.ok:
                    result.deletion_outcomes.append(
                        DeletionOutcome(
                            playlist_id=playlist.id,
                            playlist_name=playlist.name or "del",
                            reported_path=entry.path,
                            title=entry.title,
                            artist=entry.artist,
                            relative_path=mapped.relative_path,
                            root=str(mapped.root),
                            status="failed",
                            error=check.error,
                        )
                    )
                    result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
                    continue
                key = os.path.normcase(str(mapped.root))
                if key not in candidates_by_root:
                    candidates_by_root[key] = []
                    candidate_roots_order.append(mapped.root)
                candidates_by_root[key].append(
                    _DeleteCandidate(
                        playlist_id=playlist.id,
                        playlist_name=playlist.name or "del",
                        entry=entry,
                        occurrence=occurrence,
                        initial_index=entry.index,
                        mapped_root=mapped.root,
                        relative_path=mapped.relative_path,
                    )
                )
        logger.info(
            "Deletion candidates: %d valid across %d root(s); %d pre-validation failure(s)",
            sum(len(items) for items in candidates_by_root.values()),
            len(candidates_by_root),
            sum(1 for o in result.deletion_outcomes if o.status == "failed"),
        )

        # Roots to inspect: roots with valid candidates, plus roots with an
        # existing state DB which may contain pending deletion cleanup.
        roots_to_process: list[Path] = []
        seen_root_keys: set[str] = set()
        for root in settings.roots:
            key = os.path.normcase(str(root))
            has_candidates = key in candidates_by_root
            has_pending_db = (
                root.exists()
                and root.is_dir()
                and state_db_exists(root, settings.state_dir)
            )
            if (has_candidates or has_pending_db) and key not in seen_root_keys:
                seen_root_keys.add(key)
                roots_to_process.append(root)
        logger.debug(
            "Control roots to inspect for deletion/cleanup: %s",
            ", ".join(str(r) for r in roots_to_process) or "(none)",
        )
        for root in candidate_roots_order:
            key = os.path.normcase(str(root))
            if key not in seen_root_keys:
                seen_root_keys.add(key)
                roots_to_process.append(root)

        for root in roots_to_process:
            key = os.path.normcase(str(root))
            if progress is not None:
                progress(f"Processing deletions for root {root} ...")
            _process_root_deletions(
                root,
                candidates_by_root.get(key, []),
                settings=settings,
                subsonic=client,
                adapters=adapters,
                audio_info=audio_info,
                clock=clock,
                run_id=run_id,
                result=result,
            )

        # ---- spoticheck trigger + --forcesync --------------------------------
        spoticheck_has_entries = any(bool(p.entries) for p in spoticheck_playlists)
        trigger_requested = spoticheck_has_entries or force_sync
        logger.info(
            "Sync trigger check: spoticheck entries=%d, force_sync=%s, trigger=%s",
            sum(len(p.entries) for p in spoticheck_playlists),
            force_sync,
            trigger_requested,
        )
        if trigger_requested:
            all_roots_valid = all(r.exists() and r.is_dir() for r in settings.roots)
            queue_errors: list[str] = []
            queued_roots: list[Path] = []
            if spoticheck_has_entries and not all_roots_valid:
                missing = [str(r) for r in settings.roots if not (r.exists() and r.is_dir())]
                queue_errors.append(
                    "cannot handle spoticheck safely because configured root(s) are unavailable: "
                    + ", ".join(missing)
                )
                if not force_sync:
                    for msg in queue_errors:
                        result.errors.append(_redact(settings, msg))
                    result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
                    result.notes.append("spoticheck entries left in place; no sync was started")
            queue_targets: list[Path] = []
            if spoticheck_has_entries:
                if all_roots_valid:
                    queue_targets = list(settings.roots)
                elif force_sync:
                    queue_targets = [r for r in settings.roots if r.exists() and r.is_dir()]
            else:
                # --forcesync only: queue valid roots; invalid roots are reported
                # by the sync worker as root failures.
                queue_targets = [r for r in settings.roots if r.exists() and r.is_dir()]

            if queue_targets:
                queued_roots, queue_failures = _queue_sync_requests(
                    replace_roots(settings, queue_targets),
                    requested_by="spoticheck" if spoticheck_has_entries else "forcesync",
                    clock=clock,
                )
                for root, err in queue_failures:
                    message = _redact(settings, f"{root}: could not queue sync request: {err}")
                    queue_errors.append(message)
                    result.errors.append(message)
                    result.exit_code = combine_exit_codes([result.exit_code, EXIT_CONTROL_FAILURE])
            if queued_roots:
                logger.info(
                    "Queued sync request for %d root(s): %s",
                    len(queued_roots),
                    ", ".join(str(r) for r in queued_roots),
                )

            should_run = bool(queued_roots) and (
                force_sync or (spoticheck_has_entries and not queue_errors)
            )
            # With --forcesync, still invoke the worker when no root could be
            # queued (e.g. all roots missing/unwritable) so its root failure is
            # reported instead of silently succeeding with no sync attempt.
            run_worker = should_run or (force_sync and not queued_roots)
            if run_worker:
                if progress is not None:
                    progress("Running triggered sync pass ...")
                result.sync_result = run_sync(
                    settings,
                    adapters=adapters,
                    clock=clock,
                    run_id=run_id,
                    trigger_only=bool(queued_roots),
                    progress=progress,
                )
                result.exit_code = combine_exit_codes(
                    [result.exit_code, result.sync_result.exit_code]
                )

            if spoticheck_has_entries:
                handled_ok = (
                    result.sync_result is not None
                    and len(result.sync_result.roots) == len(settings.roots)
                    and all(
                        not r.skipped_reason and r.exit_code == EXIT_OK
                        for r in result.sync_result.roots
                    )
                    and not queue_errors
                )
                logger.info(
                    "spoticheck: sync handled_ok=%s%s",
                    handled_ok,
                    "; clearing entries by identity" if handled_ok else "; entries remain for retry",
                )
                if handled_ok:
                    for playlist in spoticheck_playlists:
                        if not playlist.entries:
                            continue
                        logger.info(
                            "Clearing %d spoticheck entr%s from playlist %s [%s] ...",
                            len(playlist.entries),
                            "y" if len(playlist.entries) == 1 else "ies",
                            playlist.name or "spoticheck",
                            playlist.id,
                        )
                        outcomes = _clear_playlist_entries_by_identity(
                            client, playlist, settings=settings
                        )
                        result.removal_outcomes.extend(outcomes)
                        logger.info(
                            "spoticheck clear result for playlist %s [%s]: %s",
                            playlist.name or "spoticheck",
                            playlist.id,
                            ", ".join(
                                f"{status}={sum(1 for o in outcomes if o.status == status)}"
                                for status in sorted({o.status for o in outcomes})
                            )
                            or "no entries",
                        )
                        failed = [o for o in outcomes if o.status == "failed"]
                        if failed:
                            for outcome in failed:
                                result.errors.append(
                                    _redact(
                                        settings,
                                        f"spoticheck entry {outcome.reported_path or outcome.title!r} was not cleared: {outcome.error}",
                                    )
                                )
                            result.exit_code = combine_exit_codes(
                                [result.exit_code, EXIT_CONTROL_FAILURE]
                            )
                            result.notes.append(
                                "spoticheck was only partially cleared; remaining entries will trigger a new sync on the next control run"
                            )
                        else:
                            result.notes.append(
                                f"cleared {len(outcomes)} entries from spoticheck playlist {playlist.id!r} after sync completed"
                            )
                else:
                    result.notes.append(
                        "spoticheck entries left in place because the triggered sync did not complete successfully"
                    )
                    # A skipped worker (another sync already running) is not a
                    # duplicate; it still means this trigger was not confirmed handled.
                    if result.exit_code == EXIT_OK:
                        result.exit_code = EXIT_CONTROL_FAILURE

        # ---- deletion digest (best effort) -----------------------------------
        _send_deletion_notification(settings, adapters, result)
        result.finished_at = clock()
        return result
    finally:
        if control_lock is not None and control_lock.held:
            control_lock.release()


def replace_roots(settings: Settings, roots: Sequence[Path]) -> Settings:
    """Return a shallow copy of settings with a restricted root list."""

    from dataclasses import replace

    return replace(settings, roots=tuple(roots))


__all__ = [
    "ControlResult",
    "DeletionOutcome",
    "RemovalOutcome",
    "format_deleted_songs_notification",
    "render_control_summary",
    "run_control",
]
