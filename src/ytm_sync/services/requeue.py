"""Explicitly clear tombstone / unavailable / failure state for video ids.

Normal sync never clears tombstones (including when a source is removed and
re-added).  ``requeue`` is the explicit operator action: it removes the
library item + tombstone/local-file rows and cancels pending delete cleanup, so
the next sync treats the video as new.  Ready/missing items are refused (they
are already present or automatically repaired).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from ..adapters.locking import RootJobLock
from ..adapters.state import StateStore
from ..config import Settings
from ..errors import ReadOnlyViolation, StateError
from ..exit_codes import EXIT_OK, EXIT_PARTIAL_FAILURE, EXIT_READ_ONLY_REFUSED
from ..models import ItemState, WorkKind
from ..state_copies import mirror_cold_state
from ..timeutil import utc_now

logger = logging.getLogger("ytm_sync.requeue")


@dataclass(slots=True)
class RequeueOutcome:
    root: str
    video_id: str
    status: str  # requeued | not_found | refused_ready | refused_missing | failed
    previous_state: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "root": self.root,
            "video_id": self.video_id,
            "status": self.status,
            "previous_state": self.previous_state,
            "message": self.message,
        }


@dataclass(slots=True)
class RequeueResult:
    read_only: bool
    outcomes: list[RequeueOutcome] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    exit_code: int = EXIT_OK

    def to_dict(self) -> dict[str, object]:
        return {
            "read_only": self.read_only,
            "exit_code": self.exit_code,
            "outcomes": [o.to_dict() for o in self.outcomes],
            "errors": list(self.errors),
        }


def render_requeue_summary(result: RequeueResult) -> str:
    lines: list[str] = []
    mode = " (read-only: no state was changed)" if result.read_only else ""
    lines.append(f"Requeue{mode}")
    for outcome in result.outcomes:
        detail = f" ({outcome.message})" if outcome.message else ""
        lines.append(
            f"  - {outcome.status}: {outcome.video_id} in {outcome.root}"
            + (f" [was {outcome.previous_state}]" if outcome.previous_state else "")
            + detail
        )
    for error in result.errors:
        lines.append(f"  error: {error}")
    return "\n".join(lines)


def run_requeue(
    settings: Settings,
    video_ids: Sequence[str],
    *,
    clock: Callable[[], datetime] = utc_now,
) -> RequeueResult:
    """Clear state for each video id in every configured root (write mode only)."""

    result = RequeueResult(read_only=settings.read_only)
    if settings.read_only:
        result.exit_code = EXIT_READ_ONLY_REFUSED
        result.errors.append(
            "requeue changes durable state and cannot run in read-only mode; "
            "unset YTM_SYNC_READ_ONLY / --read-only"
        )
        return result

    ids = [vid.strip() for vid in video_ids if vid and vid.strip()]
    if not ids:
        result.exit_code = EXIT_PARTIAL_FAILURE
        result.errors.append("no video ids supplied")
        return result

    logger.info(
        "Requeue job: video_ids=%s; roots=%s",
        ", ".join(ids),
        ", ".join(str(r) for r in settings.roots),
    )
    any_problem = False
    for root in settings.roots:
        if not root.exists() or not root.is_dir():
            any_problem = True
            result.errors.append(f"{root}: root directory does not exist or is not a directory")
            for video_id in ids:
                result.outcomes.append(
                    RequeueOutcome(str(root), video_id, "failed", message="root unavailable")
                )
            continue
        lock: RootJobLock | None = None
        store: StateStore | None = None
        try:
            lock = RootJobLock(root, state_dir=settings.state_dir)
            if not lock.acquire():
                any_problem = True
                message = "root job lock is busy (sync or control job is running)"
                logger.warning("Root %s: %s; requeue aborted for this root", root, message)
                result.errors.append(f"{root}: {message}")
                for video_id in ids:
                    result.outcomes.append(
                        RequeueOutcome(str(root), video_id, "failed", message=message)
                    )
                continue
            store = StateStore.open(
                root,
                read_only=False,
                clock=clock,
                state_dir=settings.state_dir,
            )
            logger.info("Root %s: requeue state loaded from %s", root, store.db_path or "in-memory")
            for video_id in ids:
                item = store.get_item(video_id)
                if item is None:
                    # Also cancel orphaned pending cleanup for this id, if any.
                    cancelled = _cancel_pending_deletes(store, video_id)
                    detail = "no state entry" + (f"; cancelled {cancelled} pending cleanup" if cancelled else "")
                    result.outcomes.append(
                        RequeueOutcome(str(root), video_id, "not_found", message=detail)
                    )
                    logger.warning("Requeue %s [%s]: not found (%s)", video_id, root, detail)
                    any_problem = True
                    continue
                if item.state == ItemState.READY:
                    result.outcomes.append(
                        RequeueOutcome(
                            str(root),
                            video_id,
                            "refused_ready",
                            previous_state=str(item.state),
                            message="track is ready/present; requeue only clears tombstone, unavailable, legacy or failed state",
                        )
                    )
                    logger.info(
                        "Requeue refused [%s] for %s: track is ready/present", root, video_id
                    )
                    any_problem = True
                    continue
                if item.state == ItemState.MISSING:
                    result.outcomes.append(
                        RequeueOutcome(
                            str(root),
                            video_id,
                            "refused_missing",
                            previous_state=str(item.state),
                            message="track is missing and already scheduled for repair; requeue is not needed",
                        )
                    )
                    logger.info(
                        "Requeue refused [%s] for %s: track is missing (already scheduled for repair)",
                        root,
                        video_id,
                    )
                    any_problem = True
                    continue
                try:
                    cancelled = _cancel_pending_deletes(store, video_id)
                    requeued = store.requeue_item(video_id, now=clock())
                except ReadOnlyViolation:
                    raise
                except Exception as exc:
                    any_problem = True
                    logger.error("Requeue failed for %s [%s]: %s", video_id, root, exc)
                    result.outcomes.append(
                        RequeueOutcome(
                            str(root),
                            video_id,
                            "failed",
                            previous_state=str(item.state),
                            message=str(exc),
                        )
                    )
                    continue
                if not requeued:
                    any_problem = True
                    logger.error("Requeue failed for %s [%s]: state store refused", video_id, root)
                    result.outcomes.append(
                        RequeueOutcome(
                            str(root),
                            video_id,
                            "failed",
                            previous_state=str(item.state),
                            message="state store refused the requeue",
                        )
                    )
                    continue
                note = "eligible for download on next sync"
                if cancelled:
                    note += f"; cancelled {cancelled} pending delete cleanup"
                result.outcomes.append(
                    RequeueOutcome(
                        str(root),
                        video_id,
                        "requeued",
                        previous_state=str(item.state),
                        message=note,
                    )
                )
                logger.info(
                    "Requeued %s [%s]: was %s; %s",
                    video_id,
                    root,
                    item.state,
                    note,
                )
        except Exception as exc:
            any_problem = True
            logger.error("Root %s: requeue failed: %s: %s", root, type(exc).__name__, exc)
            result.errors.append(f"{root}: requeue failed: {type(exc).__name__}: {exc}")
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
            if lock is not None and lock.held:
                lock.release()

    if settings.state_dir is not None:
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
                    logger.info("Root %s: cold state copy updated -> %s", root, cold_path)
            except Exception as exc:
                any_problem = True
                logger.error("Root %s: cold state mirror failed: %s", root, exc)
                result.errors.append(
                    settings.redact(
                        f"{root}: cold state backup failed: {type(exc).__name__}: {exc}"
                    )
                )
    result.exit_code = EXIT_PARTIAL_FAILURE if any_problem else EXIT_OK
    return result


def _cancel_pending_deletes(store: StateStore, video_id: str) -> int:
    cancelled = 0
    try:
        pending = store.list_pending_work(kind=WorkKind.DELETE)
    except Exception:
        return 0
    for work in pending:
        payload = work.payload if isinstance(work.payload, dict) else {}
        if str(payload.get("video_id") or "") == video_id:
            try:
                store.delete_pending_work(work.id)
                cancelled += 1
            except Exception:
                pass
    return cancelled


__all__ = [
    "RequeueOutcome",
    "RequeueResult",
    "render_requeue_summary",
    "run_requeue",
]
