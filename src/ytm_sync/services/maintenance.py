"""Library maintenance: incremental ReplayGain ledger, full sweeps, integrity.

ReplayGain is the expensive maintenance step (it decodes audio).  The default
``incremental`` mode keeps a per-root ledger of every audio file's post-scan
``(size_bytes, mtime_ns)`` fingerprint, including files not managed by
ytm-sync (external additions).  Each sync only invokes rsgain on files that
are new, changed since the last successful scan, or previously failed.  When
everything is up to date rsgain is not invoked at all.

``full`` keeps the legacy whole-root ``rsgain easy -p no_album -S <root>``
sweep and refreshes the ledger afterwards; ``off`` disables ReplayGain
entirely.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..adapters.state import StateStore
from ..errors import ReadOnlyViolation
from ..models import ReplaygainRecord, ReplaygainStatus
from ..timeutil import ensure_utc

logger = logging.getLogger("ytm_sync.maintenance")

#: File types rsgain can tag.  This is intentionally broader than the library's
#: Opus/adoption format set: external downloads in FLAC/MP3/M4A/etc. (and even
#: audio-bearing Matroska/WebM files) must still receive ReplayGain.
REPLAYGAIN_EXTENSIONS = frozenset(
    {
        ".aif",
        ".aifc",
        ".aiff",
        ".ape",
        ".dsf",
        ".flac",
        ".m4a",
        ".m4b",
        ".mka",
        ".mkv",
        ".mp2",
        ".mp3",
        ".mp4",
        ".mpc",
        ".oga",
        ".ogg",
        ".opus",
        ".spx",
        ".tak",
        ".wav",
        ".wave",
        ".webm",
        ".wma",
        ".wv",
    }
)

EXCLUDED_SCAN_DIRS = frozenset({".ytm-sync", "playlists", ".tmp_ytdl"})

MODE_INCREMENTAL = "incremental"
MODE_FULL = "full"
MODE_OFF = "off"
VALID_MODES = frozenset({MODE_INCREMENTAL, MODE_FULL, MODE_OFF})


@dataclass(frozen=True, slots=True)
class AudioFingerprint:
    relative_path: str
    path: Path
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class ReplayGainPlan:
    all_files: tuple[AudioFingerprint, ...] = ()
    new_files: tuple[AudioFingerprint, ...] = ()
    changed_files: tuple[AudioFingerprint, ...] = ()
    up_to_date: tuple[AudioFingerprint, ...] = ()
    stale_ledger_paths: tuple[str, ...] = ()

    @property
    def candidates(self) -> tuple[AudioFingerprint, ...]:
        return self.new_files + self.changed_files

    @property
    def candidate_count(self) -> int:
        return len(self.new_files) + len(self.changed_files)


@dataclass(slots=True)
class ReplayGainResult:
    mode: str
    status: str = "not_run"  # ok | failed | would_run | disabled | not_run
    total_files: int = 0
    new_files: int = 0
    changed_files: int = 0
    up_to_date: int = 0
    candidates: int = 0
    processed: int = 0
    failed_files: int = 0
    pruned: int = 0
    error: str = ""
    notes: list[str] = field(default_factory=list)


def discover_audio_files(root: Path) -> list[AudioFingerprint]:
    """Enumerate all rsgain-supported audio files under ``root`` (deterministic).

    Skips ytm-sync control/playlist/hidden directories, directory symlinks and
    symlinked files.  Only directory entries and ``stat`` are used; no audio
    content or tags are read here.
    """

    root = Path(root)
    found: list[AudioFingerprint] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_SCAN_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.suffix.lower() not in REPLAYGAIN_EXTENSIONS:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                rel = path.relative_to(root).as_posix()
            except OSError:
                continue
            found.append(
                AudioFingerprint(
                    relative_path=rel,
                    path=path,
                    size_bytes=int(stat.st_size),
                    mtime_ns=int(stat.st_mtime_ns),
                )
            )
    found.sort(key=lambda item: item.relative_path)
    return found


def plan_replaygain(
    files: Sequence[AudioFingerprint],
    ledger: Iterable[ReplaygainRecord],
) -> ReplayGainPlan:
    """Pure classification of discovered files against ledger rows."""

    by_path = {record.relative_path: record for record in ledger}
    new_files: list[AudioFingerprint] = []
    changed_files: list[AudioFingerprint] = []
    up_to_date: list[AudioFingerprint] = []
    present: set[str] = set()
    for fp in files:
        present.add(fp.relative_path)
        record = by_path.get(fp.relative_path)
        if record is None:
            new_files.append(fp)
        elif (
            record.status == ReplaygainStatus.OK.value
            and record.size_bytes == fp.size_bytes
            and record.mtime_ns == fp.mtime_ns
        ):
            up_to_date.append(fp)
        else:
            # Changed file, or a previous failure with the same/other
            # fingerprint: retry and force a rescan (no -S).
            changed_files.append(fp)
    stale = tuple(sorted(path for path in by_path if path not in present))
    return ReplayGainPlan(
        all_files=tuple(files),
        new_files=tuple(new_files),
        changed_files=tuple(changed_files),
        up_to_date=tuple(up_to_date),
        stale_ledger_paths=stale,
    )


def _post_scan_record(
    fp: AudioFingerprint,
    *,
    status: ReplaygainStatus,
    now: datetime,
    error: str | None = None,
) -> ReplaygainRecord:
    """Build a ledger row using the file's facts *after* rsgain touched it."""

    size = fp.size_bytes
    mtime_ns = fp.mtime_ns
    try:
        stat = fp.path.stat()
        size = int(stat.st_size)
        mtime_ns = int(stat.st_mtime_ns)
    except OSError:
        pass
    return ReplaygainRecord(
        relative_path=fp.relative_path,
        size_bytes=size,
        mtime_ns=mtime_ns,
        status=status.value,
        scanned_at=now,
        last_error=None if status == ReplaygainStatus.OK else (error or "ReplayGain failed"),
    )


def _chunks(items: Sequence[AudioFingerprint], size: int) -> Iterable[Sequence[AudioFingerprint]]:
    step = max(1, int(size))
    for index in range(0, len(items), step):
        yield items[index : index + step]


def _is_fatal_launch_error(message: str) -> bool:
    lowered = message.lower()
    return (
        "executable not found" in lowered
        or "could not be executed" in lowered
        or "failed to run" in lowered
    )


def run_replaygain_maintenance(
    root: Path,
    store: StateStore,
    adapter: Any | None,
    *,
    mode: str = MODE_INCREMENTAL,
    read_only: bool = False,
    now: datetime,
    batch_size: int = 50,
    redact: Callable[[object], str] | None = None,
) -> ReplayGainResult:
    """Plan and (outside read-only mode) execute ReplayGain maintenance."""

    root = Path(root)
    normalized_mode = (mode or MODE_INCREMENTAL).strip().lower()
    if normalized_mode not in VALID_MODES:
        raise ValueError(f"unknown ReplayGain mode: {mode!r}")
    now = ensure_utc(now)
    safe = redact if redact is not None else (lambda value: str(value))

    files = discover_audio_files(root)
    ledger = store.list_replaygain_files()
    plan = plan_replaygain(files, ledger)
    total = len(files)
    counts = dict(
        total_files=total,
        new_files=len(plan.new_files),
        changed_files=len(plan.changed_files),
        up_to_date=len(plan.up_to_date),
    )

    if normalized_mode == MODE_OFF:
        return ReplayGainResult(
            mode=normalized_mode,
            status="disabled",
            notes=["ReplayGain disabled (YTM_SYNC_REPLAYGAIN_MODE=off)"],
            **counts,
        )

    # ---- read-only planning -------------------------------------------------
    if read_only:
        if normalized_mode == MODE_FULL:
            if total == 0:
                return ReplayGainResult(
                    mode=normalized_mode,
                    status="ok",
                    notes=["ReplayGain: no audio files found; nothing to scan"],
                    **counts,
                )
            return ReplayGainResult(
                mode=normalized_mode,
                status="would_run",
                candidates=total,
                notes=[
                    f"would run full ReplayGain over {total} audio file(s) "
                    "(rsgain easy -p no_album -S <root>)"
                ],
                **counts,
            )
        if plan.candidate_count:
            return ReplayGainResult(
                mode=normalized_mode,
                status="would_run",
                candidates=plan.candidate_count,
                notes=[
                    f"would run ReplayGain on {plan.candidate_count} file(s): "
                    f"{len(plan.new_files)} new, {len(plan.changed_files)} changed; "
                    f"{len(plan.up_to_date)} up to date"
                ],
                **counts,
            )
        notes = [
            f"ReplayGain up to date: {len(plan.up_to_date)} file(s) tracked, 0 to scan"
        ]
        if plan.stale_ledger_paths:
            notes.append(
                f"would prune {len(plan.stale_ledger_paths)} stale ReplayGain ledger row(s)"
            )
        return ReplayGainResult(
            mode=normalized_mode,
            status="ok",
            candidates=0,
            notes=notes,
            **counts,
        )

    # ---- write mode ---------------------------------------------------------
    if adapter is None:
        return ReplayGainResult(
            mode=normalized_mode,
            status="failed",
            error="rsgain adapter is not configured",
            **counts,
        )

    if normalized_mode == MODE_FULL:
        if total == 0:
            pruned = len(plan.stale_ledger_paths)
            if pruned:
                store.update_replaygain_files((), delete_paths=plan.stale_ledger_paths, now=now)
            return ReplayGainResult(
                mode=normalized_mode,
                status="ok",
                candidates=total,
                pruned=pruned,
                notes=["ReplayGain: no audio files found; nothing to scan"],
                **counts,
            )
        try:
            adapter.run(root)
        except ReadOnlyViolation:
            raise
        except Exception as exc:
            message = safe(str(exc))
            return ReplayGainResult(
                mode=normalized_mode,
                status="failed",
                candidates=total,
                error=message,
                notes=["full ReplayGain sweep failed; the ReplayGain ledger was left unchanged for retry"],
                **counts,
            )
        records: list[ReplaygainRecord] = []
        vanished: list[str] = []
        for fp in files:
            try:
                fp.path.stat()
            except OSError:
                vanished.append(fp.relative_path)
                continue
            records.append(
                _post_scan_record(fp, status=ReplaygainStatus.OK, now=now)
            )
        stale = tuple(sorted(set(plan.stale_ledger_paths) | set(vanished)))
        store.update_replaygain_files(records, delete_paths=stale, now=now)
        return ReplayGainResult(
            mode=normalized_mode,
            status="ok",
            candidates=total,
            processed=len(records),
            pruned=len(stale),
            notes=[
                f"full ReplayGain sweep complete: {len(records)} audio file(s); "
                f"ledger updated ({len(plan.stale_ledger_paths)} stale row(s) pruned)"
            ],
            **counts,
        )

    # ---- incremental write mode --------------------------------------------
    if not plan.candidates:
        pruned = len(plan.stale_ledger_paths)
        if pruned:
            store.update_replaygain_files((), delete_paths=plan.stale_ledger_paths, now=now)
        note = (
            f"ReplayGain up to date: {len(plan.up_to_date)} file(s) tracked, 0 scanned"
            if total
            else "ReplayGain: no audio files found; nothing to scan"
        )
        notes = [note]
        if pruned:
            notes.append(f"pruned {pruned} stale ReplayGain ledger row(s)")
        return ReplayGainResult(
            mode=normalized_mode,
            status="ok",
            candidates=0,
            pruned=pruned,
            notes=notes,
            **counts,
        )

    records_by_path: dict[str, ReplaygainRecord] = {}
    errors: list[str] = []
    groups: tuple[tuple[Sequence[AudioFingerprint], bool], ...] = (
        (plan.new_files, True),
        (plan.changed_files, False),
    )
    for group, skip_existing in groups:
        for batch in _chunks(group, batch_size):
            batch_error: str | None = None
            try:
                adapter.run_files(
                    root,
                    [fp.path for fp in batch],
                    skip_existing=skip_existing,
                )
            except ReadOnlyViolation:
                raise
            except Exception as exc:
                batch_error = safe(str(exc))

            if batch_error is None:
                for fp in batch:
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp, status=ReplaygainStatus.OK, now=now
                    )
                continue

            if _is_fatal_launch_error(batch_error):
                # Missing/unexecutable rsgain (or runner failure): retrying each
                # file would fail identically; record the batch failure once.
                for fp in batch:
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp,
                        status=ReplaygainStatus.FAILED,
                        now=now,
                        error=batch_error,
                    )
                    errors.append(f"{fp.relative_path}: {batch_error}")
                continue

            # Isolate a bad file (or a transient batch failure) with per-file
            # retries; successful files are recorded immediately.
            logger.warning(
                "ReplayGain batch of %d file(s) failed (%s); retrying individually",
                len(batch),
                batch_error,
            )
            for fp in batch:
                try:
                    adapter.run_files(
                        root,
                        [fp.path],
                        skip_existing=skip_existing,
                    )
                except ReadOnlyViolation:
                    raise
                except Exception as exc:
                    message = safe(str(exc))
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp,
                        status=ReplaygainStatus.FAILED,
                        now=now,
                        error=message,
                    )
                    errors.append(f"{fp.relative_path}: {message}")
                else:
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp, status=ReplaygainStatus.OK, now=now
                    )

    store.update_replaygain_files(
        list(records_by_path.values()),
        delete_paths=plan.stale_ledger_paths,
        now=now,
    )
    failed = sum(
        1 for record in records_by_path.values() if record.status != ReplaygainStatus.OK.value
    )
    processed = len(records_by_path) - failed
    notes: list[str] = []
    error_text = ""
    if errors:
        summary = "; ".join(errors[:3])
        if len(errors) > 3:
            summary += f"; … and {len(errors) - 3} more"
        error_text = f"ReplayGain failed for {failed} file(s): {summary}"
        notes.append(
            f"ReplayGain partial failure: {failed} of {len(records_by_path)} candidate file(s) failed; "
            "failed files stay in the ledger and are retried next sync"
        )
    else:
        notes.append(
            f"ReplayGain incremental: scanned {processed} file(s) "
            f"({len(plan.new_files)} new, {len(plan.changed_files)} changed); "
            f"{len(plan.up_to_date)} already up to date"
        )
    if plan.stale_ledger_paths:
        notes.append(f"pruned {len(plan.stale_ledger_paths)} stale ReplayGain ledger row(s)")
    return ReplayGainResult(
        mode=normalized_mode,
        status="failed" if errors else "ok",
        candidates=plan.candidate_count,
        processed=processed,
        failed_files=failed,
        pruned=len(plan.stale_ledger_paths),
        error=error_text,
        notes=notes,
        **counts,
    )


__all__ = [
    "AudioFingerprint",
    "EXCLUDED_SCAN_DIRS",
    "MODE_FULL",
    "MODE_INCREMENTAL",
    "MODE_OFF",
    "REPLAYGAIN_EXTENSIONS",
    "ReplayGainPlan",
    "ReplayGainResult",
    "VALID_MODES",
    "discover_audio_files",
    "plan_replaygain",
    "run_replaygain_maintenance",
]
