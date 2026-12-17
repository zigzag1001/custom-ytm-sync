"""Per-track state machine: allowed transitions, planning decisions, backoff.

The state of a video in one library is :class:`~ytm_sync.models.ItemState`
(or ``None`` when the video has no row yet: unseen or explicitly requeued).

Transition table
----------------

Success events (``ADOPT_FILE``: an existing tagged file was found;
``DOWNLOAD_SUCCEEDED``: a new download was published and committed) move any
state **except TOMBSTONED** to ``READY``.  On ``READY`` they are idempotent
(re-adopting / re-publishing a ready item keeps it ready).  From ``LEGACY``,
``MISSING``, ``UNAVAILABLE``, ``RETRYABLE_FAILURE``, ``LOCAL_FAILURE`` and
``None`` they establish ``READY``.

``DELETE_ACKNOWLEDGED`` always results in ``TOMBSTONED`` (from any state,
including ``None``; on an existing tombstone it is an idempotent no-op).

``REQUEUE`` is the explicit user/operator reset and always results in
``None`` (no item row): it is the *only* event that clears a tombstone.

``FILE_MISSING`` is only valid from ``READY`` (-> ``MISSING``); a second
``FILE_MISSING`` on ``MISSING`` is an idempotent no-op (missing stays
missing).  It is invalid from every other state.  Missing is deliberately
distinct from tombstoned: a missing item is repaired/present in playlists
logic as absent, while a tombstone is durable intent that is never downloaded,
adopted or playlisted until explicitly requeued.

Failure events are valid only from states where a download attempt may
legitimately be in flight:

* ``TRANSIENT_FAILURE``  -> ``RETRYABLE_FAILURE`` from ``None``, ``MISSING``
  (repair attempt), ``UNAVAILABLE`` (recheck attempt), ``RETRYABLE_FAILURE``.
* ``LOCAL_FAILURE``      -> ``LOCAL_FAILURE`` from ``None``, ``MISSING``,
  ``UNAVAILABLE``, ``RETRYABLE_FAILURE``.
* ``VIDEO_UNAVAILABLE``  -> ``UNAVAILABLE`` from ``None``, ``MISSING``,
  ``UNAVAILABLE``, ``RETRYABLE_FAILURE``.
* ``RECHECK_UNAVAILABLE`` -> ``UNAVAILABLE`` only from ``UNAVAILABLE`` (a
  recheck confirmed the video is still unavailable; timestamps are updated by
  the state store, the state does not change).

They are invalid from ``READY`` (nothing is downloaded for a ready item),
``LOCAL_FAILURE`` / ``LEGACY`` (explicit requeue is required before another
attempt) and ``TOMBSTONED`` (never resurrected or otherwise changed by
automatic events).  Every other (state, event) pair raises
:class:`InvalidTransition`.

Planning (``plan_track``)
-------------------------

======================  ===========================================================
state                   action
======================  ===========================================================
``None``                ``DOWNLOAD_NEW``
``READY``               ``SKIP_PRESENT``
``MISSING``             ``DOWNLOAD_REPAIR``
``UNAVAILABLE``         ``DOWNLOAD_RECHECK`` when ``recheck_days > 0`` and never
                        checked or the last check is at least ``recheck_days``
                        old; otherwise ``SKIP_UNAVAILABLE``
``RETRYABLE_FAILURE``   ``DOWNLOAD_RETRY`` when ``next_retry_at`` is absent or
                        ``now >= next_retry_at``; otherwise
                        ``SKIP_WAITING_RETRY``
``LOCAL_FAILURE``       ``SKIP_LOCAL_FAILURE`` (explicit requeue required)
``TOMBSTONED``          ``SKIP_TOMBSTONED``
``LEGACY``              ``SKIP_LEGACY``
======================  ===========================================================

``SKIP_DUPLICATE`` exists for callers that deduplicate identical source
entries/destinations outside this per-item planner; ``plan_track`` never
returns it.  For UNAVAILABLE the "last check" is the later of
``unavailable_checked_at`` and ``unavailable_at`` (both are refreshed by the
state store when an item is marked unavailable or a recheck confirms it), so
the interval is measured from the most recent confirmation; if neither is
available the item is treated as due for a recheck.

Backoff (``compute_next_retry``)
--------------------------------

``raw = min(max_seconds, base_seconds * 2 ** (attempt_count - 1))`` for
``attempt_count >= 1``.  A bounded jitter factor
``1 + jitter * (2 * r - 1)`` (``r`` in ``[0, 1]``; ``jitter`` in ``[0, 1]``)
is applied and the result is clamped to ``max_seconds``:
``delay = min(max_seconds, raw * factor)``.  ``r = 0.5`` is the unjittered
backoff, ``r = 0`` the lower bound and ``r = 1`` the upper bound.  When
``random_value`` is omitted a value is drawn from ``random.random()``; tests
inject it for determinism.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from ..models import ItemState
from ..timeutil import ensure_utc

__all__ = [
    "InvalidTransition",
    "ItemEvent",
    "PlanDecision",
    "PlannedAction",
    "compute_next_retry",
    "next_state",
    "plan_track",
]


class ItemEvent(StrEnum):
    """Events that can be applied to an item in one library."""

    ADOPT_FILE = "adopt_file"
    FILE_MISSING = "file_missing"
    DOWNLOAD_SUCCEEDED = "download_succeeded"
    TRANSIENT_FAILURE = "transient_failure"
    LOCAL_FAILURE = "local_failure"
    VIDEO_UNAVAILABLE = "video_unavailable"
    DELETE_ACKNOWLEDGED = "delete_acknowledged"
    REQUEUE = "requeue"
    RECHECK_UNAVAILABLE = "recheck_unavailable"


class PlannedAction(StrEnum):
    """What a sync pass should do with one track."""

    DOWNLOAD_NEW = "download_new"
    DOWNLOAD_REPAIR = "download_repair"
    DOWNLOAD_RETRY = "download_retry"
    DOWNLOAD_RECHECK = "download_recheck"
    SKIP_PRESENT = "skip_present"
    SKIP_UNAVAILABLE = "skip_unavailable"
    SKIP_TOMBSTONED = "skip_tombstoned"
    SKIP_LEGACY = "skip_legacy"
    SKIP_WAITING_RETRY = "skip_waiting_retry"
    SKIP_LOCAL_FAILURE = "skip_local_failure"
    SKIP_DUPLICATE = "skip_duplicate"


@dataclass(frozen=True)
class PlanDecision:
    """Planning result for one item: the action plus a human-readable reason."""

    action: PlannedAction
    reason: str = ""


class InvalidTransition(ValueError):
    """Raised when an event is not allowed from the current item state."""


# ---------------------------------------------------------------------------
# Transition table
# ---------------------------------------------------------------------------

_ALL_STATES: tuple[ItemState, ...] = tuple(ItemState)
_ALL_CURRENTS: tuple[ItemState | None, ...] = (None, *_ALL_STATES)

#: States from which a download attempt may be in flight.
_ATTEMPTABLE: tuple[ItemState | None, ...] = (
    None,
    ItemState.MISSING,
    ItemState.UNAVAILABLE,
    ItemState.RETRYABLE_FAILURE,
)

_TRANSITIONS: dict[tuple[ItemState | None, ItemEvent], ItemState | None] = {}

# REQUEUE clears any state (including a tombstone) back to "no item".
for _state in _ALL_CURRENTS:
    _TRANSITIONS[(_state, ItemEvent.REQUEUE)] = None

# DELETE_ACKNOWLEDGED always results in a tombstone (idempotent on one).
for _state in _ALL_CURRENTS:
    _TRANSITIONS[(_state, ItemEvent.DELETE_ACKNOWLEDGED)] = ItemState.TOMBSTONED

# Success events: any state except TOMBSTONED -> READY (idempotent on READY).
for _state in _ALL_CURRENTS:
    if _state is ItemState.TOMBSTONED:
        continue
    _TRANSITIONS[(_state, ItemEvent.ADOPT_FILE)] = ItemState.READY
    _TRANSITIONS[(_state, ItemEvent.DOWNLOAD_SUCCEEDED)] = ItemState.READY

# File disappearance: only READY -> MISSING; MISSING + FILE_MISSING is a no-op.
_TRANSITIONS[(ItemState.READY, ItemEvent.FILE_MISSING)] = ItemState.MISSING
_TRANSITIONS[(ItemState.MISSING, ItemEvent.FILE_MISSING)] = ItemState.MISSING

# Failure events from states where an attempt may be in flight.
for _state in _ATTEMPTABLE:
    _TRANSITIONS[(_state, ItemEvent.TRANSIENT_FAILURE)] = ItemState.RETRYABLE_FAILURE
    _TRANSITIONS[(_state, ItemEvent.LOCAL_FAILURE)] = ItemState.LOCAL_FAILURE
    _TRANSITIONS[(_state, ItemEvent.VIDEO_UNAVAILABLE)] = ItemState.UNAVAILABLE

# A recheck only applies to an unavailable item and keeps it unavailable.
_TRANSITIONS[(ItemState.UNAVAILABLE, ItemEvent.RECHECK_UNAVAILABLE)] = ItemState.UNAVAILABLE

del _state


def _coerce_state(current: ItemState | None) -> ItemState | None:
    if current is None or isinstance(current, ItemState):
        return current
    try:
        return ItemState(current)
    except ValueError as exc:
        raise InvalidTransition(f"unknown item state: {current!r}") from exc


def _coerce_event(event: ItemEvent) -> ItemEvent:
    if isinstance(event, ItemEvent):
        return event
    try:
        return ItemEvent(event)
    except ValueError as exc:
        raise InvalidTransition(f"unknown item event: {event!r}") from exc


def _label(state: ItemState | None) -> str:
    return "none" if state is None else state.value


def next_state(current: ItemState | None, event: ItemEvent) -> ItemState | None:
    """Return the state after ``event``; raise :class:`InvalidTransition` if disallowed.

    ``None`` as ``current`` means the item does not exist yet (unseen or
    requeued); ``None`` as the result means the item row is cleared.  See the
    module docstring for the full transition table.
    """

    state = _coerce_state(current)
    resolved_event = _coerce_event(event)
    key = (state, resolved_event)
    if key in _TRANSITIONS:
        return _TRANSITIONS[key]
    raise InvalidTransition(
        f"event {resolved_event.value!r} is not allowed from state {_label(state)!r}"
    )


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def _optional_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return ensure_utc(value)


def plan_track(
    current: ItemState | None,
    *,
    now: datetime,
    next_retry_at: datetime | None = None,
    unavailable_at: datetime | None = None,
    unavailable_checked_at: datetime | None = None,
    recheck_days: int = 0,
) -> PlanDecision:
    """Decide what a sync pass should do for a track in ``current`` state.

    Pure: compares the supplied timestamps against ``now`` only.  See the
    module docstring for the decision table.  Timestamps may be naive (treated
    as UTC) or aware; ``now`` must be a datetime.
    """

    state = _coerce_state(current)
    current_time = ensure_utc(now)
    retry_at = _optional_utc(next_retry_at)
    unavailable = _optional_utc(unavailable_at)
    checked = _optional_utc(unavailable_checked_at)

    if state is None:
        return PlanDecision(PlannedAction.DOWNLOAD_NEW, "new track; no item exists yet")
    if state is ItemState.READY:
        return PlanDecision(PlannedAction.SKIP_PRESENT, "already present")
    if state is ItemState.MISSING:
        return PlanDecision(PlannedAction.DOWNLOAD_REPAIR, "local file missing; repair needed")
    if state is ItemState.UNAVAILABLE:
        if recheck_days <= 0:
            return PlanDecision(PlannedAction.SKIP_UNAVAILABLE, "unavailable; periodic recheck disabled")
        known_checks = [value for value in (checked, unavailable) if value is not None]
        if not known_checks:
            return PlanDecision(PlannedAction.DOWNLOAD_RECHECK, "unavailable; recheck due (never checked)")
        last_checked = max(known_checks)
        if current_time - last_checked >= timedelta(days=recheck_days):
            return PlanDecision(PlannedAction.DOWNLOAD_RECHECK, "unavailable; recheck due")
        return PlanDecision(PlannedAction.SKIP_UNAVAILABLE, "unavailable; recheck not due")
    if state is ItemState.RETRYABLE_FAILURE:
        if retry_at is None or current_time >= retry_at:
            return PlanDecision(PlannedAction.DOWNLOAD_RETRY, "retry due")
        return PlanDecision(PlannedAction.SKIP_WAITING_RETRY, "retry not due")
    if state is ItemState.LOCAL_FAILURE:
        return PlanDecision(PlannedAction.SKIP_LOCAL_FAILURE, "local failure; explicit requeue required")
    if state is ItemState.TOMBSTONED:
        return PlanDecision(PlannedAction.SKIP_TOMBSTONED, "tombstoned; never downloaded")
    if state is ItemState.LEGACY:
        return PlanDecision(PlannedAction.SKIP_LEGACY, "legacy archive entry without a local path")
    # Defensive: an ItemState added later without a planning rule.
    raise InvalidTransition(f"no planning rule for state {_label(state)!r}")


# ---------------------------------------------------------------------------
# Retry backoff
# ---------------------------------------------------------------------------


def _finite_non_negative(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return number


def compute_next_retry(
    now: datetime,
    attempt_count: int,
    *,
    base_seconds: float,
    max_seconds: float,
    jitter: float = 0.0,
    random_value: float | None = None,
) -> datetime:
    """Return the UTC datetime of the next retry after ``attempt_count`` attempts.

    ``attempt_count`` starts at 1.  Backoff is
    ``min(max_seconds, base_seconds * 2 ** (attempt_count - 1))``; a bounded
    jitter factor ``1 + jitter * (2 * random_value - 1)`` is applied and the
    delay is clamped to ``max_seconds`` (and never negative).  ``random_value``
    defaults to ``random.random()``; pass it explicitly for deterministic
    tests.  Raises ``ValueError`` for an attempt count below 1 or invalid
    numeric parameters.
    """

    if isinstance(attempt_count, bool) or not isinstance(attempt_count, int):
        raise ValueError(f"attempt_count must be an integer >= 1, got {attempt_count!r}")
    if attempt_count < 1:
        raise ValueError(f"attempt_count starts at 1, got {attempt_count!r}")
    base = _finite_non_negative("base_seconds", base_seconds)
    maximum = _finite_non_negative("max_seconds", max_seconds)
    try:
        jitter_value = float(jitter)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"jitter must be a finite number in [0, 1], got {jitter!r}") from exc
    if not math.isfinite(jitter_value) or not 0.0 <= jitter_value <= 1.0:
        raise ValueError(f"jitter must be a finite number in [0, 1], got {jitter!r}")

    if random_value is None:
        r = random.random()
    else:
        try:
            r = float(random_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"random_value must be a finite number in [0, 1], got {random_value!r}") from exc
        if not math.isfinite(r) or not 0.0 <= r <= 1.0:
            raise ValueError(f"random_value must be a finite number in [0, 1], got {random_value!r}")

    if base <= 0.0 or maximum <= 0.0:
        raw = 0.0
    else:
        exponent = attempt_count - 1
        if exponent > 1023:
            raw = maximum
        else:
            raw = min(maximum, base * (2.0**exponent))

    factor = 1.0 + jitter_value * (2.0 * r - 1.0)
    delay = min(maximum, max(0.0, raw * factor))
    return ensure_utc(now) + timedelta(seconds=delay)
