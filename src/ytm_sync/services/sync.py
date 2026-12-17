"""Per-root synchronization orchestrator.

The orchestration is intentionally explicit:

    lock -> state -> legacy import -> session log -> publish recovery ->
    reconcile/adopt -> refresh sources -> plan -> download/publish ->
    playlists -> ReplayGain/integrity -> notification -> run record

Read-only mode runs the same planning path with an in-memory state snapshot
and never invokes any filesystem or external mutation.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random as _random
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Sequence

from ..adapters.fs import WriteGate
from ..adapters.legacy import migrate_legacy
from ..adapters.locking import RootJobLock
from ..adapters.state import StateStore
from ..config import Settings
from ..domain import naming
from ..domain.failures import (
    classify_download_error,
    is_permanent_availability,
)
from ..domain.metadata import build_source_metadata, resolve_metadata
from ..domain.state_machine import (
    PlannedAction,
    compute_next_retry,
    plan_track,
)
from ..errors import EssentiaTaggingError, LockError, ReadOnlyViolation, StateError
from ..exit_codes import EXIT_ROOT_FAILURE
from ..models import (
    AUDIO_EXTENSIONS,
    DEFAULT_LIBRARY_ID,
    UNKNOWN_ARTIST,
    FailureCategory,
    ItemState,
    ListedEntry,
    LocalFile,
    OutcomeKind,
    SourceKind,
    SourceListing,
    SourceRecord,
)
from ..state_paths import state_db_path
from ..state_copies import mirror_cold_state
from ..timeutil import format_local_timestamp, to_iso, utc_now
from . import maintenance as maintenance_service
from . import playlists as playlists_service
from .publish import PublishService, RecoveryResult
from .reporting import (
    MaintenanceResult,
    PlannedWrite,
    RootRunResult,
    SourceResult,
    TrackOutcome,
    combine_exit_codes,
    display_track,
    exit_code_for_root,
    format_download_notification,
    format_saved_log_line,
)

logger = logging.getLogger("ytm_sync.sync")

DOWNLOAD_ACTIONS = frozenset(
    {
        PlannedAction.DOWNLOAD_NEW,
        PlannedAction.DOWNLOAD_REPAIR,
        PlannedAction.DOWNLOAD_RETRY,
        PlannedAction.DOWNLOAD_RECHECK,
    }
)

EXCLUDED_SCAN_DIRS = frozenset({".ytm-sync", "playlists", ".tmp_ytdl"})
_VIDEO_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_STAGE_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


# ---------------------------------------------------------------------------
# Adapter bundle / result container
# ---------------------------------------------------------------------------


@dataclass
class SyncAdapters:
    """Injected external adapters.  Tests replace these with fakes."""

    ytmusic: Any
    musicbrainz: Any | None = None
    rsgain: Any | None = None
    notifier: Any | None = None
    artwork_resolver: Any | None = None
    encoder: Callable[..., None] | None = None
    tagger: Callable[..., None] | None = None
    audio_info: Callable[[Path], Any] | None = None
    #: Optional content tagger invoked on the staged Opus before publish.
    #: ``EssentiaTagger`` in production; tests inject a fake.  ``None`` (or
    #: YTM_SYNC_ESSENTIA_ENABLED=0) leaves the pipeline unchanged.
    essentia: Any | None = None
    sleep: Callable[[float], None] = time.sleep
    random: Callable[[], float] = _random.random


def default_adapters(settings: Settings) -> SyncAdapters:
    """Build the concrete external adapters for a CLI run (lazy imports)."""

    from .. import __version__
    from ..adapters.artwork import ArtworkResolver
    from ..adapters.essentia import EssentiaTagger
    from ..adapters.musicbrainz import MusicBrainzClient
    from ..adapters.notifier import NtfyNotifier
    from ..adapters.rsgain import RsgainAdapter
    from ..adapters.ytmusic import YtMusicAdapter

    user_agent = f"ytm-sync/{__version__} ( {settings.musicbrainz.contact} )"
    return SyncAdapters(
        ytmusic=YtMusicAdapter(settings.youtube, read_only=settings.read_only),
        musicbrainz=(
            MusicBrainzClient(settings.musicbrainz)
            if settings.musicbrainz.enabled
            else None
        ),
        rsgain=RsgainAdapter(
            settings.tools.rsgain,
            timeout=settings.tools.rsgain_timeout,
        ),
        notifier=NtfyNotifier(settings.ntfy),
        artwork_resolver=ArtworkResolver(
            timeout=settings.http_timeout,
            user_agent=user_agent,
        ),
        essentia=(
            EssentiaTagger(settings.essentia)
            if settings.essentia.enabled
            else None
        ),
    )


@dataclass
class SyncRunResult:
    run_id: str
    started_at: datetime
    finished_at: datetime | None
    read_only: bool
    roots: list[RootRunResult] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return combine_exit_codes([r.exit_code for r in self.roots])

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": to_iso(self.started_at),
            "finished_at": to_iso(self.finished_at) if self.finished_at else None,
            "read_only": self.read_only,
            "exit_code": self.exit_code,
            "roots": [r.to_dict() for r in self.roots],
        }


@dataclass
class ReconciliationReport:
    adopted: list[tuple[str, str]] = field(default_factory=list)
    relocated: list[tuple[str, str, str]] = field(default_factory=list)
    restored_ready: list[tuple[str, str]] = field(default_factory=list)
    marked_missing: list[tuple[str, str]] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)
    untracked_foreign: list[str] = field(default_factory=list)
    skipped_tombstones: list[str] = field(default_factory=list)


@dataclass
class PlannedDownload:
    video_id: str
    source_id: int
    source_kind: SourceKind
    source_youtube_id: str
    url: str
    title: str
    action: PlannedAction
    playlist_id: str = ""
    previous_attempt_count: int = 0
    previous_state: ItemState | None = None
    source_ids: tuple[int, ...] = ()


def make_run_id(now: datetime | None = None) -> str:
    stamp = (now or utc_now()).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _redact(settings: Settings, value: object) -> str:
    return settings.redact(value)


def _safe_video_dir(video_id: str) -> str:
    safe = _STAGE_ID_SAFE_RE.sub("_", video_id).strip("_")[:64]
    if not safe or safe != video_id:
        digest = hashlib.sha1(video_id.encode("utf-8", "replace")).hexdigest()[:10]
        return f"{safe or 'track'}-{digest}"
    return safe


def _is_regular_file(path: Path) -> bool:
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def _existing_local_path(root: Path, relative_path: str | None) -> bool:
    if not relative_path or relative_path.startswith("/") or ".." in relative_path.split("/"):
        return False
    return _is_regular_file(root.joinpath(*relative_path.split("/")))


def _audio_info_fn(adapters: SyncAdapters) -> Callable[[Path], Any]:
    if adapters.audio_info is not None:
        return adapters.audio_info
    from ..adapters.audio import read_audio_info

    return read_audio_info


def _walk_untracked_audio(root: Path, excluded: set[str]) -> list[tuple[str, Path]]:
    """Return sorted (relative POSIX path, absolute path) untracked audio files.

    Only directory entries are enumerated; tags are read later solely for
    untracked candidates.  The control directory, playlists and hidden/temp
    directories are excluded, as are symlinks.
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


def _local_file_from_existing(
    video_id: str,
    relative_path: str,
    path: Path,
    info: Any,
    *,
    previous: LocalFile | None = None,
) -> LocalFile:
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
    artwork_embedded = bool(getattr(info, "has_artwork", False))
    if previous is not None and previous.artwork_source:
        artwork_source = previous.artwork_source
    elif artwork_embedded:
        artwork_source = "embedded_existing"
    else:
        artwork_source = "none"
    return LocalFile(
        video_id=video_id,
        relative_path=relative_path,
        format=path.suffix.lower().lstrip(".") or "opus",
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        tagged_at=mtime,
        artwork_embedded=artwork_embedded,
        artwork_source=artwork_source,
        published_at=mtime,
    )


# ---------------------------------------------------------------------------
# Reconciliation / adoption
# ---------------------------------------------------------------------------


def _reconcile_library_legacy_impl(
    root: Path,
    store: StateStore,
    *,
    now: datetime | None = None,
    audio_info: Callable[[Path], Any] | None = None,
) -> ReconciliationReport:
    """Validate tracked files, mark missing, adopt/move embedded-ID files.

    Tombstoned items are never adopted.  Missing tracked files keep their
    frozen local_files row and are planned for repair; a tagged file that
    moved is relocated to its new path.  All state changes here are in-memory
    when the store is a read-only snapshot.
    """

    now = now or utc_now()
    audio_info = audio_info or _audio_info_for_default()
    report = ReconciliationReport()

    local_files = store.list_local_files()
    known_paths = {lf.relative_path for lf in local_files}

    # 1. Validate tracked local files.
    for lf in local_files:
        item = store.get_item(lf.video_id)
        if item is None:
            continue
        if item.state == ItemState.TOMBSTONED:
            continue
        dest = root.joinpath(*lf.relative_path.split("/")) if ".." not in lf.relative_path.split("/") else None
        if dest is not None and _is_regular_file(dest):
            if item.state != ItemState.READY:
                info = audio_info(dest)
                new_lf = _local_file_from_existing(
                    lf.video_id, lf.relative_path, dest, info, previous=lf
                )
                store.record_ready(lf.video_id, new_lf, now=now, delete_journal=False)
                report.restored_ready.append((lf.video_id, lf.relative_path))
        else:
            if item.state == ItemState.READY:
                store.record_missing(lf.video_id, now=now)
                report.marked_missing.append((lf.video_id, lf.relative_path))

    # 2. Adopt/relocate untracked audio files carrying an embedded YouTube id.
    untracked = _walk_untracked_audio(root, known_paths)
    for rel, path in untracked:
        info = audio_info(path)
        raw_id = (getattr(info, "youtube_id", "") or "").strip()
        if not getattr(info, "readable", False) or not raw_id or not _VIDEO_ID_SAFE_RE.match(raw_id):
            report.untracked_foreign.append(rel)
            continue
        video_id = raw_id
        item = store.get_item(video_id)
        tombstone = store.get_tombstone(video_id)
        if tombstone is not None or (item is not None and item.state == ItemState.TOMBSTONED):
            report.skipped_tombstones.append(rel)
            continue
        existing = store.get_local_file(video_id)
        if existing is not None:
            old_dest = root.joinpath(*existing.relative_path.split("/"))
            if _is_regular_file(old_dest):
                report.duplicates.append((video_id, rel))
                continue
            new_lf = _local_file_from_existing(
                video_id, rel, path, info, previous=existing
            )
            store.record_ready(video_id, new_lf, now=now, delete_journal=False)
            report.relocated.append((video_id, existing.relative_path, rel))
        else:
            new_lf = _local_file_from_existing(video_id, rel, path, info)
            store.record_ready(video_id, new_lf, now=now, delete_journal=False)
            report.adopted.append((video_id, rel))
        known_paths.add(rel)
    return report


def reconcile_library(
    root: Path,
    store: StateStore,
    *,
    now: datetime | None = None,
    audio_info: Callable[[Path], Any] | None = None,
) -> Any:
    """Reconcile state with the filesystem using the shared inventory policy.

    Delegates to :func:`ytm_sync.services.inventory.reconcile_library` so the
    sync pipeline and the read-only inventory report always agree on adoption,
    relocation, missing-file and tombstone semantics.  The root-first argument
    order is kept for sync/QA callers.
    """

    from .inventory import reconcile_library as _shared_reconcile

    return _shared_reconcile(store, root, now=now, audio_info=audio_info)


def _audio_info_for_default() -> Callable[[Path], Any]:
    from ..adapters.audio import read_audio_info

    return read_audio_info


def _validate_tracked_files(
    root: Path,
    store: StateStore,
    *,
    now: datetime,
) -> list[tuple[str, str]]:
    """Post-download validation: mark READY items whose files vanished missing."""

    missing: list[tuple[str, str]] = []
    for lf in store.list_local_files():
        item = store.get_item(lf.video_id)
        if item is None or item.state != ItemState.READY:
            continue
        if not _existing_local_path(root, lf.relative_path):
            store.record_missing(lf.video_id, now=now)
            missing.append((lf.video_id, lf.relative_path))
    return missing


# ---------------------------------------------------------------------------
# URLs / session log
# ---------------------------------------------------------------------------


def _read_urls(root: Path) -> tuple[bool, list[str], str | None]:
    urls_path = root / "urls.txt"
    if not urls_path.exists():
        return False, [], None
    try:
        text = urls_path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        return True, [], f"cannot read urls.txt: {exc}"
    urls: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line not in seen:
            seen.add(line)
            urls.append(line)
    return True, urls, None


def _start_session_log(root: Path, gate: WriteGate, now: datetime) -> None:
    """Rotate current.log -> last.log and create a fresh timestamped current.log."""

    current = root / "current.log"
    last = root / "last.log"
    gate.ensure_write("rotate session log", current)
    if current.exists():
        gate.replace(current, last)
    gate.write_text(
        current,
        f"# Session started {format_local_timestamp(now)}\n",
    )


def _append_log_line(root: Path, gate: WriteGate, line: str) -> None:
    current = root / "current.log"
    gate.ensure_write("append session log", current)
    with open(current, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def _planned_log_writes(root: Path) -> list[PlannedWrite]:
    writes: list[PlannedWrite] = []
    current = root / "current.log"
    if current.exists():
        writes.append(PlannedWrite("log", "current.log", "rotate", "current.log -> last.log"))
    writes.append(PlannedWrite("log", "current.log", "create", "# Session started ..."))
    return writes


# ---------------------------------------------------------------------------
# Source refresh and planning
# ---------------------------------------------------------------------------


def _listing_download_url(source: SourceRecord, entry: ListedEntry) -> str:
    if source.kind == SourceKind.TRACK and source.url:
        return source.url
    if entry.url:
        return entry.url
    return f"https://www.youtube.com/watch?v={entry.video_id}"


def _outcome_from_decision(
    *,
    video_id: str,
    entry: ListedEntry,
    item: Any,
    local_file: LocalFile | None,
    decision: Any,
    source_ids: tuple[int, ...],
) -> TrackOutcome | None:
    action = decision.action
    title = entry.title or ""
    reason = decision.reason
    if action == PlannedAction.SKIP_PRESENT:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.SKIPPED,
            reason="already_present",
            relative_path=local_file.relative_path if local_file else None,
            source_ids=source_ids,
        )
    if action == PlannedAction.SKIP_TOMBSTONED:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.TOMBSTONED,
            reason="tombstoned",
            source_ids=source_ids,
        )
    if action == PlannedAction.SKIP_UNAVAILABLE:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.UNAVAILABLE,
            reason="permanently_unavailable",
            permanent_reason=item.unavailable_reason if item else None,
            source_ids=source_ids,
        )
    if action == PlannedAction.SKIP_LEGACY:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.SKIPPED,
            reason="legacy_archive_no_path",
            source_ids=source_ids,
        )
    if action == PlannedAction.SKIP_WAITING_RETRY:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.SKIPPED,
            reason="waiting_retry",
            category="transient",
            source_ids=source_ids,
        )
    if action == PlannedAction.SKIP_LOCAL_FAILURE:
        return TrackOutcome(
            video_id=video_id,
            title=title,
            outcome=OutcomeKind.LOCAL_FAILURE,
            reason="local_failure_requires_requeue",
            category="local",
            source_ids=source_ids,
        )
    return None


# ---------------------------------------------------------------------------
# Planned download execution
# ---------------------------------------------------------------------------


def _execute_planned(
    planned: PlannedDownload,
    *,
    settings: Settings,
    adapters: SyncAdapters,
    clock: Callable[[], datetime],
    root: Path,
    store: StateStore,
    gate: WriteGate,
    publish: PublishService,
    run_id: str,
    audio_info: Callable[[Path], Any],
    result: RootRunResult,
) -> TrackOutcome:
    """Download, enrich, tag, publish and log one planned track.

    Per-track errors are converted to typed outcomes; only truly unexpected
    errors escape (and are caught by the per-track guard in the caller).
    """

    from ..adapters.ytmusic import TrackDownloadError  # local import avoids cycles

    started = time.perf_counter()
    stage_root = root / ".ytm-sync" / "work" / run_id
    stage_dir = stage_root / _safe_video_dir(planned.video_id)
    attempts_in_run = 0
    previous_attempts = max(0, int(planned.previous_attempt_count or 0))
    base_display = SimpleNamespace(youtube_id=planned.video_id, title=planned.title or planned.video_id, artists=(UNKNOWN_ARTIST,), album="")

    def elapsed() -> float:
        return time.perf_counter() - started

    def outcome(kind: OutcomeKind, **kwargs: Any) -> TrackOutcome:
        defaults: dict[str, Any] = {
            "video_id": planned.video_id,
            "title": planned.title or "",
            "outcome": kind,
            "source_ids": planned.source_ids,
            "attempts": attempts_in_run,
            "duration_seconds": elapsed(),
        }
        defaults.update(kwargs)
        return TrackOutcome(**defaults)

    def record_local_failure(message: str) -> TrackOutcome:
        safe = _redact(settings, message)
        logger.warning(
            "Local failure for %s [%s]: %s",
            planned.title or planned.video_id,
            planned.video_id,
            safe,
        )
        try:
            store.record_local_failure(planned.video_id, message=safe, now=clock())
        except Exception as state_exc:  # e.g. DB failure after journal; recovery handles next run
            result.errors.append(
                _redact(settings, f"{planned.video_id}: could not record local failure: {state_exc}")
            )
        return outcome(OutcomeKind.LOCAL_FAILURE, reason=f"local failure: {safe}", category="local")

    try:
        staged = None
        while True:
            attempts_in_run += 1
            logger.info(
                "Downloading audio: %s [%s] (attempt %d/%d) ...",
                planned.title or planned.video_id,
                planned.video_id,
                attempts_in_run,
                settings.retry.max_attempts,
            )
            try:
                gate.mkdir(stage_dir)
                staged = adapters.ytmusic.download(planned.video_id, planned.url, stage_dir)
                break
            except TrackDownloadError as exc:
                category = exc.category
                if category == FailureCategory.PERMANENT:
                    safe = _redact(settings, exc.message)
                    reason = exc.permanent_reason or exc.code or "unavailable"
                    logger.warning(
                        "Permanent download failure for %s [%s] (%s): %s",
                        planned.title or planned.video_id,
                        planned.video_id,
                        reason,
                        safe,
                    )
                    try:
                        store.record_unavailable(
                            planned.video_id, reason=reason, message=safe, now=clock()
                        )
                    except Exception as state_exc:
                        result.errors.append(
                            _redact(settings, f"{planned.video_id}: could not record unavailable: {state_exc}")
                        )
                    return outcome(
                        OutcomeKind.UNAVAILABLE,
                        reason=f"permanently unavailable: {safe}",
                        category="permanent",
                        permanent_reason=reason,
                    )
                if category == FailureCategory.LOCAL:
                    return record_local_failure(exc.message)
                # transient: bounded per-run retries with exponential backoff + jitter.
                total_attempts = previous_attempts + attempts_in_run
                now_fail = clock()
                next_retry = compute_next_retry(
                    now_fail,
                    total_attempts,
                    base_seconds=settings.retry.base_seconds,
                    max_seconds=settings.retry.max_seconds,
                    jitter=settings.retry.jitter,
                    random_value=adapters.random(),
                )
                safe = _redact(settings, exc.message)
                try:
                    store.record_retryable_failure(
                        planned.video_id,
                        category=str(FailureCategory.TRANSIENT),
                        message=safe,
                        attempt_count=total_attempts,
                        next_retry_at=next_retry,
                        now=now_fail,
                    )
                except Exception as state_exc:
                    result.errors.append(
                        _redact(settings, f"{planned.video_id}: could not record transient failure: {state_exc}")
                    )
                if attempts_in_run < settings.retry.max_attempts:
                    delay = max(0.0, (next_retry - now_fail).total_seconds())
                    logger.info(
                        "transient download failure for %s (attempt %s/%s); retrying in %.1fs",
                        planned.video_id,
                        attempts_in_run,
                        settings.retry.max_attempts,
                        delay,
                    )
                    try:
                        gate.rmtree(stage_dir)
                    except Exception:
                        pass
                    adapters.sleep(delay)
                    continue
                return outcome(
                    OutcomeKind.RETRYABLE_FAILURE,
                    reason=f"transient failure: {safe}",
                    category="transient",
                    attempts=total_attempts,
                )
            except Exception as exc:
                # Unexpected adapter exception: classify conservatively instead
                # of crashing unrelated tracks.
                info = classify_download_error(str(exc))
                if info.category == FailureCategory.LOCAL:
                    return record_local_failure(info.message)
                if info.category == FailureCategory.PERMANENT:
                    safe = _redact(settings, info.message)
                    reason = info.permanent_reason or info.code or "unavailable"
                    try:
                        store.record_unavailable(
                            planned.video_id, reason=reason, message=safe, now=clock()
                        )
                    except Exception:
                        pass
                    return outcome(
                        OutcomeKind.UNAVAILABLE,
                        reason=f"permanently unavailable: {safe}",
                        category="permanent",
                        permanent_reason=reason,
                    )
                # treat like a transient failure through the same path
                class _UnexpectedTransient(Exception):
                    pass

                # Re-enter the transient branch via a direct implementation.
                total_attempts = previous_attempts + attempts_in_run
                now_fail = clock()
                next_retry = compute_next_retry(
                    now_fail,
                    total_attempts,
                    base_seconds=settings.retry.base_seconds,
                    max_seconds=settings.retry.max_seconds,
                    jitter=settings.retry.jitter,
                    random_value=adapters.random(),
                )
                safe = _redact(settings, info.message)
                try:
                    store.record_retryable_failure(
                        planned.video_id,
                        category=str(FailureCategory.TRANSIENT),
                        message=safe,
                        attempt_count=total_attempts,
                        next_retry_at=next_retry,
                        now=now_fail,
                    )
                except Exception:
                    pass
                if attempts_in_run < settings.retry.max_attempts:
                    delay = max(0.0, (next_retry - now_fail).total_seconds())
                    try:
                        gate.rmtree(stage_dir)
                    except Exception:
                        pass
                    adapters.sleep(delay)
                    continue
                return outcome(
                    OutcomeKind.RETRYABLE_FAILURE,
                    reason=f"transient failure: {safe}",
                    category="transient",
                    attempts=total_attempts,
                )

        if staged is None:
            return record_local_failure("downloader returned no result")
        try:
            downloaded_size = staged.audio_path.stat().st_size
        except OSError:
            downloaded_size = 0
        logger.info(
            "Downloaded audio for %s [%s]: %s (%d bytes, %.1fs)",
            planned.title or planned.video_id,
            planned.video_id,
            staged.audio_path.name,
            downloaded_size,
            elapsed(),
        )

        # Metadata: raw YouTube metadata is authoritative, MusicBrainz optional.
        try:
            source_meta = build_source_metadata(
                staged.info,
                playlist_id=planned.playlist_id,
            )
        except Exception as exc:
            return record_local_failure(f"metadata extraction failed: {exc}")

        enrichment = None
        if settings.musicbrainz.enabled and adapters.musicbrainz is not None:
            try:
                enrichment = adapters.musicbrainz.enrich(source_meta)
            except Exception as exc:  # enrichment is always optional
                logger.warning(
                    "MusicBrainz enrichment failed for %s: %s",
                    planned.video_id,
                    _redact(settings, exc),
                )
                enrichment = None
        if settings.musicbrainz.enabled and adapters.musicbrainz is not None:
            if enrichment is not None:
                logger.info(
                    "MusicBrainz match for %s [%s]: recording=%s release=%s confidence=%.2f aligned=%s",
                    planned.title or planned.video_id,
                    planned.video_id,
                    enrichment.recording_id or "?",
                    enrichment.release_id or "?",
                    enrichment.confidence,
                    enrichment.release_aligned,
                )
            else:
                logger.info(
                    "MusicBrainz: no confident match for %s [%s]; keeping YouTube metadata",
                    planned.title or planned.video_id,
                    planned.video_id,
                )
        try:
            resolved = resolve_metadata(source_meta, enrichment)
        except Exception as exc:
            return record_local_failure(f"metadata resolution failed: {exc}")
        logger.info(
            "Resolved metadata for %s [%s]: artist=%r title=%r album=%r date=%r genres=%s",
            planned.video_id,
            planned.video_id,
            resolved.artists_display,
            resolved.title,
            resolved.album,
            resolved.date,
            ", ".join(resolved.genres) or "(none)",
        )

        thumbnail_url = None
        try:
            raw_thumb = staged.info.get("thumbnail") if staged.info else None
            if isinstance(raw_thumb, str) and raw_thumb.startswith(("http://", "https://")):
                thumbnail_url = raw_thumb
        except Exception:
            thumbnail_url = None

        try:
            published = publish.publish(
                video_id=planned.video_id,
                staging_dir=stage_dir,
                raw_audio_path=staged.audio_path,
                metadata=resolved,
                thumbnail_path=staged.thumbnail_path,
                thumbnail_url=thumbnail_url,
            )
        except ReadOnlyViolation:
            raise
        except EssentiaTaggingError as exc:
            # Optional Essentia content tagging failed on the staged Opus
            # before anything was published.  Record a retryable failure (not
            # LOCAL_FAILURE, which would need an explicit requeue) so the
            # track is downloaded/tagged again after the normal backoff; no
            # untagged audio reaches the library.
            safe = _redact(settings, str(exc))
            total_attempts = previous_attempts + 1
            now_fail = clock()
            next_retry = compute_next_retry(
                now_fail,
                total_attempts,
                base_seconds=settings.retry.base_seconds,
                max_seconds=settings.retry.max_seconds,
                jitter=settings.retry.jitter,
                random_value=adapters.random(),
            )
            try:
                store.record_retryable_failure(
                    planned.video_id,
                    category=str(FailureCategory.TRANSIENT),
                    message=safe,
                    attempt_count=total_attempts,
                    next_retry_at=next_retry,
                    now=now_fail,
                )
            except Exception as state_exc:
                result.errors.append(
                    _redact(
                        settings,
                        f"{planned.video_id}: could not record Essentia tagging failure: {state_exc}",
                    )
                )
            delay = max(0.0, (next_retry - now_fail).total_seconds())
            logger.warning(
                "Essentia tagging failed for %s [%s]; track was not published and "
                "will be retried after %.0fs: %s",
                planned.title or planned.video_id,
                planned.video_id,
                delay,
                safe,
            )
            return outcome(
                OutcomeKind.RETRYABLE_FAILURE,
                reason=f"Essentia tagging failed: {safe}",
                category="transient",
                attempts=total_attempts,
            )
        except Exception as exc:
            return record_local_failure(str(exc))
        logger.info(
            "Published %s [%s] -> %s (%d bytes, artwork=%s%s)",
            resolved.title,
            planned.video_id,
            published.relative_path,
            published.local_file.size_bytes,
            published.local_file.artwork_source,
            ", reused existing file" if published.existing_file_reused else "",
        )

        line = format_saved_log_line(resolved, published.relative_path)
        result.new_songs.append(display_track(resolved))
        result.log_lines.append(line)
        if not settings.read_only:
            try:
                _append_log_line(root, gate, line)
            except Exception as exc:
                result.errors.append(
                    _redact(settings, f"{planned.video_id}: could not append session log: {exc}")
                )
        return outcome(
            OutcomeKind.SAVED,
            title=resolved.title,
            artists=resolved.artists,
            album=resolved.album,
            relative_path=published.relative_path,
            reason=("existing_file_reused" if published.existing_file_reused else ""),
        )
    finally:
        if not settings.read_only:
            try:
                gate.rmtree(stage_dir)
            except Exception as exc:
                logger.warning("could not clean staging dir %s: %s", stage_dir, exc)


# ---------------------------------------------------------------------------
# Root processing
# ---------------------------------------------------------------------------


def _notify_error(
    settings: Settings,
    adapters: SyncAdapters | None,
    result: RootRunResult,
    message: str,
) -> None:
    if settings.read_only or adapters is None or adapters.notifier is None:
        return
    if getattr(adapters.notifier, "enabled", True) is False:
        return
    body = _redact(settings, message)
    title = "EXCEPTION in ytm-sync"
    try:
        delivered = bool(adapters.notifier.send(title, body))
    except Exception:
        delivered = False
    result.notifications.append(
        {"title": title, "body": body, "status": "sent" if delivered else "failed"}
    )


def _unhandled_root_failure(
    settings: Settings,
    adapters: SyncAdapters | None,
    result: RootRunResult,
    exc: BaseException,
) -> None:
    message = _redact(settings, f"{type(exc).__name__}: {exc}")
    result.errors.append(message)
    result.exit_code = exit_code_for_root(root_failed=True, maintenance_failed=False, partial_failure=False)
    _notify_error(settings, adapters, result, message)


def _process_root_locked(
    settings: Settings,
    root: Path,
    run_id: str,
    adapters: SyncAdapters,
    clock: Callable[[], datetime],
    store: StateStore,
    result: RootRunResult,
) -> None:
    """Run all stages for one root while its job lock is held.

    Expected per-track/source/maintenance failures are recorded; unexpected
    exceptions propagate to ``_run_root`` which marks the root failed and
    notifies once.
    """

    gate = WriteGate(read_only=settings.read_only, root=root)
    audio_info = _audio_info_fn(adapters)
    read_only = settings.read_only
    partial_failure = False
    maintenance_failed = False
    result.maintenance = MaintenanceResult()

    # ---- state + migration -------------------------------------------------
    was_new = store.is_new
    legacy_was_imported = store.legacy_imported
    if not legacy_was_imported:
        migration = migrate_legacy(store, root, now=clock(), audio_info=audio_info)
        store.set_meta("legacy_archive_imported_at", to_iso(clock()))
        if read_only:
            action = "create" if was_new else "import_legacy"
            result.planned_writes.append(
                PlannedWrite(
                    "state",
                    str(state_db_path(root, settings.state_dir)),
                    action,
                    f"preview only; legacy entries={len(migration.entries)}",
                )
            )
            result.maintenance.notes.append(
                f"legacy migration preview: {len(migration.entries)} archive entr{'y' if len(migration.entries) == 1 else 'ies'}"
            )
        else:
            result.maintenance.notes.append(
                f"migrated legacy downloaded.txt: {len(migration.entries)} entr{'y' if len(migration.entries) == 1 else 'ies'}"
            )
        logger.info(
            "Root %s: %s legacy downloaded.txt (%d entries)%s",
            root,
            "would import" if read_only else "imported",
            len(migration.entries),
            " [read-only preview]" if read_only else "",
        )
        for warning in getattr(migration, "warnings", []) or []:
            result.maintenance.notes.append(_redact(settings, warning))
    elif read_only:
        # Existing state snapshot; no state write will occur, but the run record
        # and session log would be written in a real pass.
        pass

    if read_only:
        result.planned_writes.extend(_planned_log_writes(root))
    else:
        _start_session_log(root, gate, clock())

    # ---- publish recovery --------------------------------------------------
    publish = PublishService(
        root,
        store,
        gate,
        run_id=run_id,
        clock=clock,
        encoder=adapters.encoder,
        tagger=adapters.tagger,
        artwork_resolver=adapters.artwork_resolver,
        audio_info=adapters.audio_info,
        essentia_tagger=getattr(adapters, "essentia", None),
        ffmpeg_bin=settings.tools.ffmpeg,
        ffmpeg_timeout=settings.tools.ffmpeg_timeout,
        http_timeout=settings.http_timeout,
        user_agent=f"ytm-sync/0.1.0 ( {settings.musicbrainz.contact} )",
    )
    recovery = publish.recover()
    for rec in recovery:
        logger.debug(
            "Publish recovery: %s [%s] -> %s", rec.status, rec.video_id, rec.relative_path
        )
        result.recovered.append(
            {
                "video_id": rec.video_id,
                "relative_path": rec.relative_path,
                "status": rec.status,
            }
        )
        if rec.status == "finalized" and rec.local_file is not None:
            dest = root.joinpath(*rec.relative_path.split("/"))
            info = audio_info(dest) if _is_regular_file(dest) else None
            title = getattr(info, "title", "") or rec.video_id
            artists = tuple(getattr(info, "artists", ()) or ()) or (UNKNOWN_ARTIST,)
            display = f"{', '.join(artists)} – {title}"
            result.new_songs.append(display)
            line = format_saved_log_line(
                SimpleNamespace(
                    artists_display=", ".join(artists),
                    title=title,
                    album="",
                    youtube_id=rec.video_id,
                ),
                rec.relative_path,
            )
            result.log_lines.append(line)
            if not read_only:
                try:
                    _append_log_line(root, gate, line)
                except Exception as exc:
                    result.errors.append(
                        _redact(settings, f"{rec.video_id}: could not append recovery log line: {exc}")
                    )
            result.outcomes.append(
                TrackOutcome(
                    video_id=rec.video_id,
                    title=title,
                    artists=artists,
                    outcome=OutcomeKind.RECOVERED,
                    reason="publish_journal_recovered",
                    relative_path=rec.relative_path,
                )
            )
            logger.info(
                "Recovered published track %s [%s] -> %s",
                title,
                rec.video_id,
                rec.relative_path,
            )
        elif rec.status in {"discarded", "would_discard"}:
            result.maintenance.notes.append(
                f"publish journal for {rec.video_id} had no published file; it will be downloaded again"
            )
        elif rec.status == "collision":
            result.maintenance.notes.append(
                f"publish journal for {rec.video_id} collided with a foreign file at {rec.relative_path}; file left untouched"
            )
        elif rec.status == "invalid_journal":
            result.maintenance.notes.append(
                f"publish journal for {rec.video_id} contained an unsafe path; ignored"
            )
        elif rec.status == "tombstoned":
            result.maintenance.notes.append(
                f"publish journal for {rec.video_id} was discarded because the track is tombstoned"
            )

    # ---- cleanup stale work directories (write mode only) ------------------
    work_root = root / ".ytm-sync" / "work"
    if not read_only and work_root.exists():
        for child in list(work_root.iterdir()):
            try:
                logger.debug("Cleaning stale staging work directory %s", child)
                gate.rmtree(child)
            except Exception as exc:
                logger.warning("could not clean stale work dir %s: %s", child, exc)

    # ---- reconcile / adopt -------------------------------------------------
    reconcile = reconcile_library(root, store, now=clock(), audio_info=audio_info)
    result.maintenance.reconciled = True
    if reconcile.adopted:
        result.maintenance.notes.append(
            "adopted untracked tagged file(s): "
            + ", ".join(f"{vid}->{rel}" for vid, rel in reconcile.adopted)
        )
    if reconcile.relocated:
        result.maintenance.notes.append(
            "relocated tagged file(s): "
            + ", ".join(f"{vid}: {old} -> {new}" for vid, old, new in reconcile.relocated)
        )
    if reconcile.marked_missing:
        result.maintenance.notes.append(
            "tracked file(s) missing (will be repaired): "
            + ", ".join(f"{vid} ({rel})" for vid, rel in reconcile.marked_missing)
        )
    if reconcile.restored_ready:
        result.maintenance.notes.append(
            "restored ready state for existing file(s): "
            + ", ".join(f"{vid}" for vid, _ in reconcile.restored_ready)
        )
    if reconcile.duplicates:
        result.maintenance.notes.append(
            "duplicate tagged copies ignored: "
            + ", ".join(f"{vid} ({rel})" for vid, rel in reconcile.duplicates)
        )
    if reconcile.skipped_tombstones:
        result.maintenance.notes.append(
            "tombstoned file(s) not adopted: " + ", ".join(reconcile.skipped_tombstones)
        )
    logger.info(
        "Reconcile %s: adopted=%d relocated=%d restored_ready=%d marked_missing=%d duplicates=%d untracked_foreign=%d tombstones_skipped=%d",
        root,
        len(reconcile.adopted),
        len(reconcile.relocated),
        len(reconcile.restored_ready),
        len(reconcile.marked_missing),
        len(reconcile.duplicates),
        len(reconcile.untracked_foreign),
        len(reconcile.skipped_tombstones),
    )
    for vid, rel in reconcile.adopted:
        logger.info("Adopted untracked tagged file: %s -> %s", vid, rel)
    for vid, old_rel, new_rel in reconcile.relocated:
        logger.info("Relocated tagged file: %s: %s -> %s", vid, old_rel, new_rel)

    # ---- sources + downloads ----------------------------------------------
    urls_present, urls, urls_error = _read_urls(root)
    if not urls_present:
        logger.info("Root %s: no urls.txt; skipping source refresh and downloads", root)
    elif urls_error is not None:
        logger.warning("Root %s: could not read urls.txt: %s", root, _redact(settings, urls_error))
    else:
        logger.info("Root %s: %d configured URL(s)", root, len(urls))
    refreshed: list[tuple[SourceRecord, SourceListing]] = []
    seen_source_ids: set[int] = set()
    if urls_present and urls_error is not None:
        safe = _redact(settings, urls_error)
        result.errors.append(safe)
        partial_failure = True

    if urls_present and urls_error is None:
        for url in urls:
            logger.info("Inspecting source %s ...", url)
            try:
                listing = adapters.ytmusic.inspect_source(url)
            except Exception as exc:
                message = _redact(settings, exc)
                logger.warning("Source inspection failed for %s: %s", url, message)
                category = str(getattr(exc, "category", "") or "")
                existing = store.find_source_by_url(url)
                source_id = None
                kind = ""
                youtube_id = ""
                title = ""
                if existing is not None:
                    source_id = existing.id
                    kind = str(existing.kind)
                    youtube_id = existing.youtube_id
                    title = existing.title
                    seen_source_ids.add(existing.id)
                    try:
                        store.set_source_error(existing.id, message, now=clock())
                    except Exception:
                        pass
                result.source_results.append(
                    SourceResult(
                        url=url,
                        status="error",
                        source_id=source_id,
                        kind=kind,
                        youtube_id=youtube_id,
                        title=title,
                        error=message,
                        error_category=category,
                    )
                )
                partial_failure = True
                continue

            now_refresh = clock()
            source = store.upsert_source(
                kind=listing.kind,
                youtube_id=listing.youtube_id,
                url=url,
                title=listing.title or listing.youtube_id,
                origin="urls_txt",
                active=True,
                now=now_refresh,
                refreshed=True,
            )
            store.replace_source_members(
                source.id,
                [entry.video_id for entry in listing.entries],
                now=now_refresh,
            )
            source = store.get_source(source.id) or source
            seen_source_ids.add(source.id)
            refreshed.append((source, listing))
            logger.info(
                "Source ready: %s %r [%s] entries=%d",
                source.kind,
                source.title,
                source.youtube_id,
                len(listing.entries),
            )
            logger.debug(
                "Source %s entries: %s",
                source.youtube_id,
                ", ".join(entry.video_id for entry in listing.entries) or "(none)",
            )
            result.source_results.append(
                SourceResult(
                    url=url,
                    status="ok",
                    source_id=source.id,
                    kind=str(source.kind),
                    youtube_id=source.youtube_id,
                    title=source.title,
                    entries=len(listing.entries),
                )
            )

        # Deactivate urls.txt subscriptions that are no longer listed.  Sources
        # whose URL failed this run remain active (and keep their snapshot).
        configured_urls = set(urls)
        for source in store.list_sources(active_only=True):
            if source.origin != "urls_txt":
                continue
            if source.id in seen_source_ids:
                continue
            if source.url in configured_urls:
                continue
            store.set_source_active(source.id, False, now=clock())
            logger.info(
                "Deactivated source no longer in urls.txt: %s [%s]",
                source.title or source.youtube_id,
                source.youtube_id,
            )

    # ---- plan --------------------------------------------------------------
    planned: list[PlannedDownload] = []
    outcome_seen: set[str] = set()
    planned_ids: set[str] = set()
    membership_sources: dict[str, list[int]] = {}

    if urls_present and urls_error is None:
        for source, listing in refreshed:
            for entry in listing.entries:
                video_id = entry.video_id
                if not video_id or not _VIDEO_ID_SAFE_RE.match(video_id):
                    continue
                source_ids_list = membership_sources.setdefault(video_id, [])
                if source.id not in source_ids_list:
                    source_ids_list.append(source.id)
                source_ids = tuple(source_ids_list)
                if video_id in outcome_seen or video_id in planned_ids:
                    continue
                item = store.get_item(video_id)
                local_file = store.get_local_file(video_id)
                state = item.state if item is not None else None
                if state == ItemState.READY and not _existing_local_path(
                    root, local_file.relative_path if local_file else None
                ):
                    store.record_missing(video_id, now=clock())
                    item = store.get_item(video_id)
                    local_file = store.get_local_file(video_id)
                    state = item.state if item is not None else None

                decision = plan_track(
                    state,
                    now=clock(),
                    next_retry_at=item.next_retry_at if item is not None else None,
                    unavailable_at=item.unavailable_at if item is not None else None,
                    unavailable_checked_at=item.unavailable_checked_at if item is not None else None,
                    recheck_days=settings.retry.unavailable_recheck_days,
                )
                action = decision.action

                if action in DOWNLOAD_ACTIONS:
                    if entry.availability and is_permanent_availability(entry.availability):
                        availability = entry.availability
                        store.record_unavailable(
                            video_id,
                            reason=availability,
                            message=f"flat listing reports availability={availability}",
                            now=clock(),
                        )
                        result.outcomes.append(
                            TrackOutcome(
                                video_id=video_id,
                                title=entry.title or "",
                                outcome=OutcomeKind.UNAVAILABLE,
                                reason=f"permanently unavailable ({availability})",
                                permanent_reason=availability,
                                source_ids=source_ids,
                            )
                        )
                        logger.info(
                            "Unavailable in flat listing: %s [%s] availability=%s",
                            entry.title or video_id,
                            video_id,
                            availability,
                        )
                        outcome_seen.add(video_id)
                        continue

                    planned_ids.add(video_id)
                    playlist_id = (
                        source.youtube_id
                        if source.kind in (SourceKind.PLAYLIST, SourceKind.ALBUM)
                        else ""
                    )
                    url = _listing_download_url(source, entry)
                    planned.append(
                        PlannedDownload(
                            video_id=video_id,
                            source_id=source.id,
                            source_kind=source.kind,
                            source_youtube_id=source.youtube_id,
                            url=url,
                            title=entry.title or "",
                            action=action,
                            playlist_id=playlist_id,
                            previous_attempt_count=item.attempt_count if item is not None else 0,
                            previous_state=state,
                            source_ids=source_ids,
                        )
                    )
                    if read_only:
                        result.outcomes.append(
                            TrackOutcome(
                                video_id=video_id,
                                title=entry.title or "",
                                outcome=OutcomeKind.WOULD_DOWNLOAD,
                                reason=f"would_download:{action.value}",
                                relative_path=local_file.relative_path if local_file is not None else None,
                                source_ids=source_ids,
                            )
                        )
                        outcome_seen.add(video_id)
                        result.planned_writes.append(
                            PlannedWrite(
                                "download",
                                f".ytm-sync/work/{run_id}/{_safe_video_dir(video_id)}",
                                "download",
                                detail=f"{entry.title or video_id} ({action.value}) from {url}",
                            )
                        )
                    continue

                if action == PlannedAction.SKIP_DUPLICATE:
                    outcome_seen.add(video_id)
                    continue
                outcome = _outcome_from_decision(
                    video_id=video_id,
                    entry=entry,
                    item=item,
                    local_file=local_file,
                    decision=decision,
                    source_ids=source_ids,
                )
                if outcome is not None:
                    result.outcomes.append(outcome)
                    outcome_seen.add(video_id)
                    logger.debug(
                        "Plan outcome: %s %s [%s]%s",
                        outcome.outcome,
                        outcome.title or video_id,
                        video_id,
                        f" ({outcome.reason})" if outcome.reason else "",
                    )
                    if action == PlannedAction.SKIP_WAITING_RETRY:
                        partial_failure = True
                    elif action == PlannedAction.SKIP_LOCAL_FAILURE:
                        partial_failure = True

    # ---- execute downloads -------------------------------------------------
    if urls_present and urls_error is None:
        planned_counts: dict[str, int] = {}
        for plan in planned:
            key = str(plan.action)
            planned_counts[key] = planned_counts.get(key, 0) + 1
        counts_text = ", ".join(f"{k}={v}" for k, v in sorted(planned_counts.items())) or "none"
        logger.info(
            "Plan %s: %d download(s) queued (%s); %d other outcome(s)%s",
            root,
            len(planned),
            counts_text,
            len(result.outcomes),
            " [read-only plan; no downloads executed]" if read_only else "",
        )
        for plan in planned:
            logger.info(
                "Planned %s: %s [%s] from %s",
                plan.action.value,
                plan.title or plan.video_id,
                plan.video_id,
                plan.url,
            )
    if planned and not read_only:
        for plan in planned:
            logger.info(
                "Starting download: %s [%s] (%s)",
                plan.title or plan.video_id,
                plan.video_id,
                plan.action.value,
            )
            try:
                out = _execute_planned(
                    plan,
                    settings=settings,
                    adapters=adapters,
                    clock=clock,
                    root=root,
                    store=store,
                    gate=gate,
                    publish=publish,
                    run_id=run_id,
                    audio_info=audio_info,
                    result=result,
                )
            except ReadOnlyViolation:
                raise
            except Exception as exc:
                message = _redact(settings, f"{plan.video_id}: unexpected download processing error: {type(exc).__name__}: {exc}")
                result.errors.append(message)
                try:
                    store.record_local_failure(plan.video_id, message=message, now=clock())
                except Exception:
                    pass
                out = TrackOutcome(
                    video_id=plan.video_id,
                    title=plan.title or "",
                    outcome=OutcomeKind.LOCAL_FAILURE,
                    reason=f"unexpected processing error: {type(exc).__name__}: {_redact(settings, exc)}",
                    category="local",
                    source_ids=plan.source_ids,
                )
            result.outcomes.append(out)
            if out.outcome == OutcomeKind.SAVED:
                logger.info(
                    "Saved %s [%s] -> %s",
                    out.title or plan.video_id,
                    plan.video_id,
                    out.relative_path or "(unknown path)",
                )
            elif out.outcome in (
                OutcomeKind.RETRYABLE_FAILURE,
                OutcomeKind.LOCAL_FAILURE,
                OutcomeKind.FAILED,
            ):
                logger.warning(
                    "%s: %s [%s]%s",
                    out.outcome,
                    out.title or plan.video_id,
                    plan.video_id,
                    f": {out.reason}" if out.reason else "",
                )
            elif out.outcome == OutcomeKind.UNAVAILABLE:
                logger.warning(
                    "Unavailable: %s [%s]: %s",
                    out.title or plan.video_id,
                    plan.video_id,
                    out.reason,
                )
            if out.outcome in (OutcomeKind.RETRYABLE_FAILURE, OutcomeKind.LOCAL_FAILURE):
                partial_failure = True

    # Remove this run's staging directory (empty or stale) in write mode.
    if not read_only:
        run_work_dir = work_root / run_id
        if run_work_dir.exists():
            try:
                gate.rmtree(run_work_dir, missing_ok=True)
            except Exception as exc:
                logger.warning("could not remove run work dir %s: %s", run_work_dir, exc)

    # ---- playlists ---------------------------------------------------------
    logger.info("Regenerating playlists under %s ...", root / "playlists")
    try:
        playlist_report = playlists_service.regenerate_playlists(
            store,
            root,
            read_only=read_only,
            gate=gate,
            audio_info=audio_info,
        )
        for entry in playlist_report.entries:
            data = entry.to_dict() if hasattr(entry, "to_dict") else dict(entry)
            result.playlists.append(data)
            logger.info(
                "Playlist %s: playlists/%s (included=%s, omitted=%s%s)",
                data.get("status", ""),
                data.get("filename", ""),
                data.get("included", 0),
                data.get("omitted", 0),
                f", diff={data['diff']}" if data.get("diff") else "",
            )
            if read_only and data.get("status") in {"would_write", "would_update"}:
                result.planned_writes.append(
                    PlannedWrite("playlist", f"playlists/{data.get('filename', '')}", str(data.get("status", "write")).replace("would_", ""), detail=data.get("diff", ""))
                )
        playlist_errors = list(getattr(playlist_report, "errors", []) or [])
        for err in playlist_errors:
            logger.warning("Playlist error under %s: %s", root, _redact(settings, err))
            result.errors.append(_redact(settings, err))
            maintenance_failed = True
    except Exception as exc:
        maintenance_failed = True
        logger.warning("Playlist generation failed under %s: %s", root, _redact(settings, exc))
        result.errors.append(_redact(settings, f"playlist generation failed: {exc}"))

    # ---- maintenance: ReplayGain + integrity + post validation -------------
    # Files published/recovered in this pass are always ReplayGain candidates,
    # even if a directory-mtime index would otherwise reuse a stale directory
    # snapshot (e.g. a network mount with lagging directory mtimes).
    replaygain_hints = [
        outcome.relative_path
        for outcome in result.outcomes
        if outcome.outcome in (OutcomeKind.SAVED, OutcomeKind.RECOVERED)
        and outcome.relative_path
    ]
    try:
        rg_result = maintenance_service.run_replaygain_maintenance(
            root,
            store,
            adapters.rsgain,
            mode=settings.tools.replaygain_mode,
            discovery=settings.tools.replaygain_discovery,
            audit_hours=settings.tools.replaygain_audit_hours,
            hint_paths=replaygain_hints,
            read_only=read_only,
            now=clock(),
            batch_size=settings.tools.replaygain_batch_size,
            redact=settings.redact,
        )
    except ReadOnlyViolation:
        raise
    except Exception as exc:
        maintenance_failed = True
        result.maintenance.replaygain = "failed"
        result.maintenance.replaygain_mode = settings.tools.replaygain_mode
        result.maintenance.replaygain_error = _redact(settings, exc)
        rg_result = None
    if rg_result is not None:
        result.maintenance.replaygain = rg_result.status
        result.maintenance.replaygain_mode = rg_result.mode
        result.maintenance.replaygain_total_files = rg_result.total_files
        result.maintenance.replaygain_candidates = rg_result.candidates
        result.maintenance.replaygain_new_files = rg_result.new_files
        result.maintenance.replaygain_changed_files = rg_result.changed_files
        result.maintenance.replaygain_processed = rg_result.processed
        result.maintenance.replaygain_failed_files = rg_result.failed_files
        result.maintenance.replaygain_pruned = rg_result.pruned
        result.maintenance.replaygain_discovery = rg_result.discovery
        result.maintenance.replaygain_dirs_scanned = rg_result.dirs_scanned
        result.maintenance.replaygain_dirs_cached = rg_result.dirs_cached
        result.maintenance.replaygain_files_statted = rg_result.files_statted
        result.maintenance.replaygain_error = rg_result.error
        result.maintenance.notes.extend(rg_result.notes)
        if rg_result.status == "failed":
            maintenance_failed = True
        if read_only and rg_result.status == "would_run":
            if rg_result.mode == maintenance_service.MODE_FULL:
                detail = (
                    f"{settings.tools.rsgain} easy -p no_album -S <root> "
                    f"(full sweep; {rg_result.total_files} audio file(s))"
                )
            elif rg_result.mode == maintenance_service.MODE_FULL_FORCE:
                detail = (
                    f"{settings.tools.rsgain} easy -p no_album <root> "
                    f"(force recompute; {rg_result.total_files} audio file(s))"
                )
            else:
                detail = (
                    f"{settings.tools.rsgain} custom on {rg_result.candidates} file(s): "
                    f"{rg_result.new_files} new, {rg_result.changed_files} changed; "
                    f"{rg_result.up_to_date} up to date"
                )
            result.planned_writes.append(
                PlannedWrite("replaygain", str(root), "run", detail)
            )

    try:
        issues = store.integrity_check()
        if issues:
            maintenance_failed = True
            result.maintenance.integrity = "failed"
            result.maintenance.integrity_errors = [_redact(settings, i) for i in issues]
            for issue in result.maintenance.integrity_errors:
                logger.warning("State integrity issue under %s: %s", root, issue)
        else:
            result.maintenance.integrity = "ok"
            logger.debug("State integrity check passed for %s", root)
    except Exception as exc:
        maintenance_failed = True
        result.maintenance.integrity = "failed"
        result.maintenance.integrity_errors.append(_redact(settings, exc))

    try:
        vanished = _validate_tracked_files(root, store, now=clock())
        if vanished:
            result.maintenance.notes.append(
                "post-download validation marked missing: "
                + ", ".join(f"{vid} ({rel})" for vid, rel in vanished)
            )
            logger.warning(
                "Post-download validation marked missing under %s: %s",
                root,
                ", ".join(f"{vid} ({rel})" for vid, rel in vanished),
            )
    except Exception as exc:
        maintenance_failed = True
        result.errors.append(_redact(settings, f"post-download validation failed: {exc}"))

    # ---- notifications -----------------------------------------------------
    if result.new_songs:
        title, body = format_download_notification(result.new_songs)
        if read_only:
            logger.info("Notification suppressed (read-only): %s", title)
            result.notifications.append(
                {"title": title, "body": body, "status": "suppressed_read_only"}
            )
        elif adapters.notifier is None or getattr(adapters.notifier, "enabled", True) is False:
            logger.info("Notification disabled (no ntfy configured): %s", title)
            result.notifications.append({"title": title, "body": body, "status": "disabled"})
        else:
            logger.info("Sending ntfy notification: %s", title)
            try:
                delivered = bool(adapters.notifier.send(title, body))
            except Exception:
                delivered = False
            result.notifications.append(
                {"title": title, "body": body, "status": "sent" if delivered else "failed"}
            )
            if not delivered:
                logger.warning("ntfy notification failed: %s", title)
                result.maintenance.notes.append("ntfy notification failed (pipeline unaffected)")
            else:
                logger.info("ntfy notification sent: %s", title)

    # ---- consume coalesced sync triggers at successful completion ----------
    try:
        consumed = store.consume_pending_sync_requests(run_id=run_id, now=clock())
        if consumed:
            logger.info("Consumed %d pending sync request(s)", consumed)
            result.maintenance.notes.append(
                f"handled {consumed} pending sync request{'s' if consumed != 1 else ''}"
            )
    except Exception as exc:
        partial_failure = True
        result.errors.append(_redact(settings, f"could not consume pending sync requests: {exc}"))

    # ---- finalise result + structured run record ---------------------------
    result.exit_code = exit_code_for_root(
        root_failed=False,
        maintenance_failed=maintenance_failed,
        partial_failure=partial_failure,
    )
    result.finished_at = clock()

    run_record_rel = f".ytm-sync/runs/{run_id}.json"
    if read_only:
        result.planned_writes.append(PlannedWrite("run_record", run_record_rel, "create"))
    else:
        import json

        try:
            runs_dir = root / ".ytm-sync" / "runs"
            gate.mkdir(runs_dir)
            gate.atomic_write_text(
                runs_dir / f"{run_id}.json",
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
            logger.debug("Structured run record written: %s", runs_dir / f"{run_id}.json")
        except Exception as exc:
            logger.warning("could not write structured run record: %s", exc)


def _run_root(
    settings: Settings,
    root: Path,
    *,
    run_id: str,
    adapters: SyncAdapters | None,
    clock: Callable[[], datetime],
    trigger_only: bool,
) -> RootRunResult:
    started = clock()
    result = RootRunResult(
        root=str(root),
        run_id=run_id,
        command="sync",
        read_only=settings.read_only,
        started_at=started,
        maintenance=MaintenanceResult(),
    )
    if not root.exists() or not root.is_dir():
        logger.error("Root %s: directory does not exist or is not a directory", root)
        result.errors.append(f"root directory does not exist or is not a directory: {root}")
        result.exit_code = exit_code_for_root(root_failed=True, maintenance_failed=False, partial_failure=False)
        result.finished_at = clock()
        return result

    lock: RootJobLock | None = None
    store: StateStore | None = None
    try:
        if not settings.read_only:
            lock = RootJobLock(root, state_dir=settings.state_dir)
            if not lock.acquire():
                logger.info(
                    "Root %s: skipped - another sync or control job holds %s",
                    root,
                    lock.path,
                )
                result.skipped_reason = "another sync or control job is running for this root"
                result.exit_code = 0
                result.finished_at = clock()
                return result
            logger.debug("Root %s: acquired job lock %s", root, lock.path)
        store = StateStore.open(
            root,
            read_only=settings.read_only,
            clock=clock,
            state_dir=settings.state_dir,
        )
        if settings.read_only:
            logger.info(
                "Root %s: state %s (%s) [read-only snapshot; nothing written]",
                root,
                "loaded" if store.is_new is False else "preview",
                store.db_path if store.db_path is not None else "in-memory snapshot",
            )
        else:
            logger.info(
                "Root %s: state %s (%s)",
                root,
                "loaded" if store.is_new is False else "created",
                store.db_path if store.db_path is not None else "in-memory snapshot",
            )
        if trigger_only and store.count_pending_sync_requests() == 0:
            logger.info("Root %s: skipped - no pending sync request", root)
            result.skipped_reason = "no pending sync request"
            result.exit_code = 0
            result.finished_at = clock()
            return result
        assert adapters is not None
        _process_root_locked(settings, root, run_id, adapters, clock, store, result)
        if result.finished_at is None:
            result.finished_at = clock()
    except Exception as exc:
        _unhandled_root_failure(settings, adapters, result, exc)
        result.finished_at = clock()
    finally:
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                logger.warning("could not close state store for %s: %s", root, exc)
        if lock is not None:
            lock.release()
    logger.info(
        "Root %s: finished exit=%d (%.2fs)%s",
        root,
        result.exit_code,
        max(0.0, (result.finished_at or clock()).timestamp() - started.timestamp()),
        f" errors={len(result.errors)}" if result.errors else "",
    )
    return result


def run_sync(
    settings: Settings,
    *,
    adapters: SyncAdapters | None = None,
    clock: Callable[[], datetime] = utc_now,
    run_id: str | None = None,
    trigger_only: bool = False,
    progress: Callable[[str], None] | None = None,
) -> SyncRunResult:
    """Synchronize every configured root in order.

    ``trigger_only=True`` is used by the Navidrome control job: a root is only
    processed when it has at least one pending sync request, and pending
    requests are consumed only when the pass completes.  Scheduled ``sync``
    passes always run and also consume any coalesced triggers.
    """

    started = clock()
    actual_run_id = run_id or make_run_id(started)
    actual_adapters = adapters if adapters is not None else default_adapters(settings)
    logger.info(
        "Sync run %s: %s; %d root(s): %s",
        actual_run_id,
        "read-only plan (no files will be changed)" if settings.read_only else "writable",
        len(settings.roots),
        ", ".join(str(r) for r in settings.roots),
    )
    root_results: list[RootRunResult] = []
    for root in settings.roots:
        if progress is not None:
            progress(f"Processing root {root} ...")
        root_result = _run_root(
            settings,
            root,
            run_id=actual_run_id,
            adapters=actual_adapters,
            clock=clock,
            trigger_only=trigger_only,
        )
        # Mirror the working DB into the library's cold copy once this root's
        # operations are complete.  Skipped roots (lock busy / no pending
        # trigger / missing root) were not mutated by this run and are left
        # alone.  Partial/maintenance failures still mirror whatever committed
        # state the active DB holds; only a mirror failure is a root error.
        if (
            not settings.read_only
            and settings.state_dir is not None
            and not root_result.skipped_reason
            and root.exists()
            and root.is_dir()
        ):
            try:
                cold_path = mirror_cold_state(
                    root,
                    settings.state_dir,
                    library_timeout=settings.tools.cold_mirror_timeout_seconds,
                )
                if cold_path is not None:
                    try:
                        cold_size = cold_path.stat().st_size
                    except OSError:
                        cold_size = 0
                    logger.info(
                        "Root %s: cold state copy updated -> %s (%d bytes)",
                        root,
                        cold_path,
                        cold_size,
                    )
            except Exception as exc:
                logger.error("Root %s: cold state mirror failed: %s", root, exc)
                root_result.errors.append(
                    _redact(settings, f"cold state backup failed: {exc}")
                )
                root_result.exit_code = combine_exit_codes(
                    [root_result.exit_code, EXIT_ROOT_FAILURE]
                )
        root_results.append(root_result)
    run_result = SyncRunResult(
        run_id=actual_run_id,
        started_at=started,
        finished_at=clock(),
        read_only=settings.read_only,
        roots=root_results,
    )
    logger.info(
        "Sync run %s finished: exit=%d (root exits: %s)",
        actual_run_id,
        run_result.exit_code,
        "+".join(str(r.exit_code) for r in root_results) or "no roots",
    )
    return run_result


__all__ = [
    "PlannedDownload",
    "ReconciliationReport",
    "SyncAdapters",
    "SyncRunResult",
    "default_adapters",
    "make_run_id",
    "reconcile_library",
    "run_sync",
]
