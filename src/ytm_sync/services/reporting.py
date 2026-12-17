"""Structured run records, human summaries and notification formatting.

This module is pure reporting: it never touches library files.  The sync
service decides where a structured record is written (or printed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..exit_codes import (
    EXIT_CONFIG_ERROR,
    EXIT_MAINTENANCE_FAILURE,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_ROOT_FAILURE,
)
from ..models import OutcomeKind
from ..timeutil import to_iso


@dataclass(slots=True)
class TrackOutcome:
    video_id: str
    title: str = ""
    artists: tuple[str, ...] = ()
    album: str = ""
    outcome: OutcomeKind = OutcomeKind.SAVED
    reason: str = ""
    category: str = ""
    relative_path: str | None = None
    source_ids: tuple[int, ...] = ()
    attempts: int = 0
    duration_seconds: float = 0.0
    permanent_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "artists": list(self.artists),
            "album": self.album,
            "outcome": str(self.outcome),
            "reason": self.reason,
            "category": self.category,
            "relative_path": self.relative_path,
            "source_ids": list(self.source_ids),
            "attempts": self.attempts,
            "duration_seconds": round(self.duration_seconds, 3),
            "permanent_reason": self.permanent_reason,
        }


@dataclass(slots=True)
class PlannedWrite:
    """A filesystem effect that was performed (write mode) or would happen."""

    kind: str
    path: str
    action: str = "write"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "path": self.path, "action": self.action, "detail": self.detail}


@dataclass(slots=True)
class SourceResult:
    url: str
    status: str = "ok"
    source_id: int | None = None
    kind: str = ""
    youtube_id: str = ""
    title: str = ""
    entries: int = 0
    error: str = ""
    error_category: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "status": self.status,
            "source_id": self.source_id,
            "kind": self.kind,
            "youtube_id": self.youtube_id,
            "title": self.title,
            "entries": self.entries,
            "error": self.error,
            "error_category": self.error_category,
        }


@dataclass(slots=True)
class MaintenanceResult:
    replaygain: str = "not_run"  # not_run | ok | failed | would_run | disabled
    replaygain_error: str = ""
    replaygain_mode: str = ""
    replaygain_total_files: int = 0
    replaygain_candidates: int = 0
    replaygain_new_files: int = 0
    replaygain_changed_files: int = 0
    replaygain_processed: int = 0
    replaygain_failed_files: int = 0
    replaygain_pruned: int = 0
    replaygain_discovery: str = ""
    replaygain_dirs_scanned: int = 0
    replaygain_dirs_cached: int = 0
    replaygain_files_statted: int = 0
    integrity: str = "not_run"  # not_run | ok | failed
    integrity_errors: list[str] = field(default_factory=list)
    reconciled: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "replaygain": self.replaygain,
            "replaygain_error": self.replaygain_error,
            "replaygain_mode": self.replaygain_mode,
            "replaygain_total_files": self.replaygain_total_files,
            "replaygain_candidates": self.replaygain_candidates,
            "replaygain_new_files": self.replaygain_new_files,
            "replaygain_changed_files": self.replaygain_changed_files,
            "replaygain_processed": self.replaygain_processed,
            "replaygain_failed_files": self.replaygain_failed_files,
            "replaygain_pruned": self.replaygain_pruned,
            "replaygain_discovery": self.replaygain_discovery,
            "replaygain_dirs_scanned": self.replaygain_dirs_scanned,
            "replaygain_dirs_cached": self.replaygain_dirs_cached,
            "replaygain_files_statted": self.replaygain_files_statted,
            "integrity": self.integrity,
            "integrity_errors": list(self.integrity_errors),
            "reconciled": self.reconciled,
            "notes": list(self.notes),
        }

    @property
    def failed(self) -> bool:
        return self.replaygain == "failed" or self.integrity == "failed"


@dataclass(slots=True)
class RootRunResult:
    root: str
    run_id: str
    command: str
    read_only: bool
    started_at: datetime
    finished_at: datetime | None = None
    outcomes: list[TrackOutcome] = field(default_factory=list)
    source_results: list[SourceResult] = field(default_factory=list)
    maintenance: MaintenanceResult = field(default_factory=MaintenanceResult)
    planned_writes: list[PlannedWrite] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    exit_code: int = EXIT_OK
    log_lines: list[str] = field(default_factory=list)
    new_songs: list[str] = field(default_factory=list)
    playlists: list[dict[str, Any]] = field(default_factory=list)
    recovered: list[dict[str, Any]] = field(default_factory=list)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    skipped_reason: str = ""

    def counts(self) -> dict[str, int]:
        # Include every outcome key even when its count is zero so structured
        # consumers can rely on a stable schema across passes.
        counts: dict[str, int] = {str(kind): 0 for kind in OutcomeKind}
        for outcome in self.outcomes:
            key = str(outcome.outcome)
            counts[key] = counts.get(key, 0) + 1
        counts["new_songs"] = len(self.new_songs)
        counts["sources_ok"] = sum(1 for s in self.source_results if s.status == "ok")
        counts["sources_failed"] = sum(1 for s in self.source_results if s.status != "ok")
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "root": self.root,
            "command": self.command,
            "read_only": self.read_only,
            "started_at": to_iso(self.started_at),
            "finished_at": to_iso(self.finished_at) if self.finished_at else None,
            "exit_code": self.exit_code,
            "counts": self.counts(),
            "outcomes": [o.to_dict() for o in self.outcomes],
            "sources": [s.to_dict() for s in self.source_results],
            "maintenance": self.maintenance.to_dict(),
            "planned_writes": [w.to_dict() for w in self.planned_writes],
            "playlists": list(self.playlists),
            "recovered": list(self.recovered),
            "new_songs": list(self.new_songs),
            "log_lines": list(self.log_lines),
            "notifications": list(self.notifications),
            "errors": list(self.errors),
            "skipped_reason": self.skipped_reason,
        }


def format_saved_log_line(metadata: Any, relative_path: str) -> str:
    """Human-readable current.log line for a newly saved track."""

    artists = getattr(metadata, "artists_display", None) or ", ".join(getattr(metadata, "artists", ()) or ())
    artists = artists or "Unknown Artist"
    title = getattr(metadata, "title", "") or "Unknown Title"
    album = getattr(metadata, "album", "") or ""
    video_id = getattr(metadata, "youtube_id", "") or ""
    return f"{artists} – {title} [{album}]  {video_id}  → {relative_path}"


def display_track(metadata: Any) -> str:
    artists = getattr(metadata, "artists_display", None) or ", ".join(getattr(metadata, "artists", ()) or ())
    title = getattr(metadata, "title", "") or "Unknown Title"
    return f"{artists or 'Unknown Artist'} – {title}"


def format_download_notification(new_songs: Sequence[str]) -> tuple[str, str]:
    """Return (title, body) for the ntfy "new songs" digest.

    No summary is produced when there is nothing new (caller should not send).
    """

    count = len(new_songs)
    title = f"Downloaded {count} song{'s' if count != 1 else ''}"
    lines = [f"{index}. {song}" for index, song in enumerate(new_songs[:5], start=1)]
    if count > 5:
        lines.append(f"and {count - 5} more")
    return title, "\n".join(lines)


def exit_code_for_root(*, root_failed: bool, maintenance_failed: bool, partial_failure: bool) -> int:
    if root_failed:
        return EXIT_ROOT_FAILURE
    if maintenance_failed:
        return EXIT_MAINTENANCE_FAILURE
    if partial_failure:
        return EXIT_PARTIAL_FAILURE
    return EXIT_OK


_EXIT_PRIORITY = {
    EXIT_OK: 0,
    EXIT_PARTIAL_FAILURE: 1,
    EXIT_MAINTENANCE_FAILURE: 2,
    EXIT_ROOT_FAILURE: 3,
    EXIT_CONFIG_ERROR: 4,
}


def combine_exit_codes(codes: Sequence[int]) -> int:
    """Pick the most severe code.  Unknown/nonzero codes win over OK."""

    result = EXIT_OK
    for code in codes:
        if code == EXIT_OK:
            continue
        if _EXIT_PRIORITY.get(code, 99) >= _EXIT_PRIORITY.get(result, 0):
            result = code
    return result


def render_root_summary(result: RootRunResult) -> str:
    """Human-readable pass summary (also used for read-only output)."""

    counts = result.counts()
    mode = " (read-only: no files were changed)" if result.read_only else ""
    lines: list[str] = []
    lines.append(f"Root: {result.root}{mode}")
    lines.append(f"  run: {result.run_id}")
    if result.skipped_reason:
        lines.append(f"  skipped: {result.skipped_reason}")
    if result.source_results:
        lines.append("  sources:")
        for source in result.source_results:
            if source.status == "ok":
                lines.append(
                    f"    - {source.kind or 'source'} {source.title or source.youtube_id} "
                    f"[{source.youtube_id}] entries={source.entries}"
                )
            else:
                lines.append(f"    - ERROR {source.url}: {source.error}")
    if result.outcomes:
        lines.append("  tracks:")
        for outcome in result.outcomes:
            detail = f" ({outcome.reason})" if outcome.reason else ""
            where = f" -> {outcome.relative_path}" if outcome.relative_path else ""
            label = f"{outcome.video_id} {outcome.title}".strip()
            lines.append(f"    - {outcome.outcome}: {label}{where}{detail}")
    counts_text = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    if counts_text:
        lines.append(f"  counts: {counts_text}")
    if result.playlists:
        lines.append("  playlists:")
        for playlist in result.playlists:
            state = playlist.get("status", "")
            path = playlist.get("filename", "")
            included = playlist.get("included", 0)
            omitted = playlist.get("omitted", 0)
            extra = ""
            if playlist.get("diff"):
                extra = f" diff={playlist['diff']}"
            lines.append(f"    - {state}: playlists/{path} included={included} omitted={omitted}{extra}")
    if result.planned_writes:
        lines.append("  would write:" if result.read_only else "  writes:")
        for write in result.planned_writes:
            lines.append(f"    - {write.kind} {write.action}: {write.path}" + (f" ({write.detail})" if write.detail else ""))
    if result.maintenance.replaygain != "not_run" or result.maintenance.integrity != "not_run":
        rg = result.maintenance.replaygain
        ig = result.maintenance.integrity
        rg_detail = ""
        if result.maintenance.replaygain_mode:
            rg_detail = (
                f" ({result.maintenance.replaygain_mode}; "
                f"tracked={result.maintenance.replaygain_total_files}, "
                f"candidates={result.maintenance.replaygain_candidates}, "
                f"new={result.maintenance.replaygain_new_files}, "
                f"changed={result.maintenance.replaygain_changed_files}, "
                f"scanned={result.maintenance.replaygain_processed}, "
                f"failed={result.maintenance.replaygain_failed_files}, "
                f"pruned={result.maintenance.replaygain_pruned})"
            )
        maintenance_line = f"  maintenance: replaygain={rg}{rg_detail} integrity={ig}"
        if result.maintenance.replaygain_discovery:
            maintenance_line += (
                f" [discovery={result.maintenance.replaygain_discovery}; "
                f"dirs_scanned={result.maintenance.replaygain_dirs_scanned}, "
                f"dirs_cached={result.maintenance.replaygain_dirs_cached}, "
                f"files_statted={result.maintenance.replaygain_files_statted}]"
            )
        lines.append(maintenance_line)
        if result.maintenance.replaygain_error:
            lines.append(f"    replaygain error: {result.maintenance.replaygain_error}")
        for issue in result.maintenance.integrity_errors:
            lines.append(f"    integrity: {issue}")
        for note in result.maintenance.notes:
            lines.append(f"    note: {note}")
    for note in result.recovered:
        lines.append(f"  recovery: {note.get('status', '')} {note.get('video_id', '')} -> {note.get('relative_path', '')}")
    for outcome_line in result.log_lines:
        if result.read_only:
            lines.append(f"  would log: {outcome_line}")
    for error in result.errors:
        lines.append(f"  error: {error}")
    if result.exit_code != EXIT_OK:
        lines.append(f"  exit code: {result.exit_code}")
    return "\n".join(lines)


def root_record_filename(run_id: str) -> str:
    return f"{run_id}.json"


def serialise_run_record(result: RootRunResult) -> str:
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
