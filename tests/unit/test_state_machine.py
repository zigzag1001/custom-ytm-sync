"""Table-driven tests for ytm_sync.domain.state_machine (pure, offline)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ytm_sync.domain.state_machine import (
    InvalidTransition,
    ItemEvent,
    PlanDecision,
    PlannedAction,
    compute_next_retry,
    next_state,
    plan_track,
)
from ytm_sync.models import ItemState

UTC = timezone.utc
NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

READY = ItemState.READY
MISSING = ItemState.MISSING
UNAVAILABLE = ItemState.UNAVAILABLE
RETRYABLE_FAILURE = ItemState.RETRYABLE_FAILURE
LOCAL_FAILURE = ItemState.LOCAL_FAILURE
TOMBSTONED = ItemState.TOMBSTONED
LEGACY = ItemState.LEGACY
ALL_CURRENTS: tuple[ItemState | None, ...] = (None, *ItemState)


# ---------------------------------------------------------------------------
# Enums / value objects
# ---------------------------------------------------------------------------


def test_item_event_members_and_values() -> None:
    assert [event.name for event in ItemEvent] == [
        "ADOPT_FILE",
        "FILE_MISSING",
        "DOWNLOAD_SUCCEEDED",
        "TRANSIENT_FAILURE",
        "LOCAL_FAILURE",
        "VIDEO_UNAVAILABLE",
        "DELETE_ACKNOWLEDGED",
        "REQUEUE",
        "RECHECK_UNAVAILABLE",
    ]
    assert ItemEvent.ADOPT_FILE.value == "adopt_file"
    assert ItemEvent.FILE_MISSING.value == "file_missing"
    assert ItemEvent.DOWNLOAD_SUCCEEDED.value == "download_succeeded"
    assert ItemEvent.TRANSIENT_FAILURE.value == "transient_failure"
    assert ItemEvent.LOCAL_FAILURE.value == "local_failure"
    assert ItemEvent.VIDEO_UNAVAILABLE.value == "video_unavailable"
    assert ItemEvent.DELETE_ACKNOWLEDGED.value == "delete_acknowledged"
    assert ItemEvent.REQUEUE.value == "requeue"
    assert ItemEvent.RECHECK_UNAVAILABLE.value == "recheck_unavailable"
    assert ItemEvent.ADOPT_FILE == "adopt_file"  # StrEnum


def test_planned_action_members_and_values() -> None:
    assert [action.name for action in PlannedAction] == [
        "DOWNLOAD_NEW",
        "DOWNLOAD_REPAIR",
        "DOWNLOAD_RETRY",
        "DOWNLOAD_RECHECK",
        "SKIP_PRESENT",
        "SKIP_UNAVAILABLE",
        "SKIP_TOMBSTONED",
        "SKIP_LEGACY",
        "SKIP_WAITING_RETRY",
        "SKIP_LOCAL_FAILURE",
        "SKIP_DUPLICATE",
    ]
    assert PlannedAction.DOWNLOAD_NEW.value == "download_new"
    assert PlannedAction.DOWNLOAD_REPAIR.value == "download_repair"
    assert PlannedAction.DOWNLOAD_RETRY.value == "download_retry"
    assert PlannedAction.DOWNLOAD_RECHECK.value == "download_recheck"
    assert PlannedAction.SKIP_PRESENT.value == "skip_present"
    assert PlannedAction.SKIP_UNAVAILABLE.value == "skip_unavailable"
    assert PlannedAction.SKIP_TOMBSTONED.value == "skip_tombstoned"
    assert PlannedAction.SKIP_LEGACY.value == "skip_legacy"
    assert PlannedAction.SKIP_WAITING_RETRY.value == "skip_waiting_retry"
    assert PlannedAction.SKIP_LOCAL_FAILURE.value == "skip_local_failure"
    assert PlannedAction.SKIP_DUPLICATE.value == "skip_duplicate"
    assert PlannedAction.SKIP_PRESENT == "skip_present"  # StrEnum


def test_plan_decision_defaults_and_frozen() -> None:
    decision = PlanDecision(PlannedAction.SKIP_PRESENT)
    assert decision.action is PlannedAction.SKIP_PRESENT
    assert decision.reason == ""
    assert decision == PlanDecision(PlannedAction.SKIP_PRESENT, "")
    with pytest.raises(Exception):
        decision.action = PlannedAction.DOWNLOAD_NEW  # type: ignore[misc]


def test_invalid_transition_is_a_value_error() -> None:
    assert issubclass(InvalidTransition, ValueError)
    with pytest.raises(ValueError):
        next_state(TOMBSTONED, ItemEvent.ADOPT_FILE)


# ---------------------------------------------------------------------------
# Exhaustive transition matrix: every state (incl. None) x every event
# ---------------------------------------------------------------------------

INVALID = object()

EXPECTED_TRANSITIONS: dict[ItemState | None, dict[ItemEvent, object]] = {
    None: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: RETRYABLE_FAILURE,
        ItemEvent.LOCAL_FAILURE: LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE: UNAVAILABLE,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    READY: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: MISSING,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: INVALID,
        ItemEvent.LOCAL_FAILURE: INVALID,
        ItemEvent.VIDEO_UNAVAILABLE: INVALID,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    MISSING: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: MISSING,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: RETRYABLE_FAILURE,
        ItemEvent.LOCAL_FAILURE: LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE: UNAVAILABLE,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    UNAVAILABLE: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: RETRYABLE_FAILURE,
        ItemEvent.LOCAL_FAILURE: LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE: UNAVAILABLE,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: UNAVAILABLE,
    },
    RETRYABLE_FAILURE: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: RETRYABLE_FAILURE,
        ItemEvent.LOCAL_FAILURE: LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE: UNAVAILABLE,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    LOCAL_FAILURE: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: INVALID,
        ItemEvent.LOCAL_FAILURE: INVALID,
        ItemEvent.VIDEO_UNAVAILABLE: INVALID,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    LEGACY: {
        ItemEvent.ADOPT_FILE: READY,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: READY,
        ItemEvent.TRANSIENT_FAILURE: INVALID,
        ItemEvent.LOCAL_FAILURE: INVALID,
        ItemEvent.VIDEO_UNAVAILABLE: INVALID,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
    TOMBSTONED: {
        ItemEvent.ADOPT_FILE: INVALID,
        ItemEvent.FILE_MISSING: INVALID,
        ItemEvent.DOWNLOAD_SUCCEEDED: INVALID,
        ItemEvent.TRANSIENT_FAILURE: INVALID,
        ItemEvent.LOCAL_FAILURE: INVALID,
        ItemEvent.VIDEO_UNAVAILABLE: INVALID,
        ItemEvent.DELETE_ACKNOWLEDGED: TOMBSTONED,
        ItemEvent.REQUEUE: None,
        ItemEvent.RECHECK_UNAVAILABLE: INVALID,
    },
}


def test_transition_matrix_is_complete() -> None:
    assert set(EXPECTED_TRANSITIONS) == set(ALL_CURRENTS)
    for current, row in EXPECTED_TRANSITIONS.items():
        assert set(row) == set(ItemEvent), current


@pytest.mark.parametrize("current", ALL_CURRENTS, ids=lambda state: "none" if state is None else state.value)
def test_every_transition_matches_the_table(current: ItemState | None) -> None:
    for event in ItemEvent:
        expected = EXPECTED_TRANSITIONS[current][event]
        if expected is INVALID:
            with pytest.raises(InvalidTransition) as excinfo:
                next_state(current, event)
            assert isinstance(excinfo.value, ValueError)
            state_label = "none" if current is None else current.value
            assert event.value in str(excinfo.value)
            assert state_label in str(excinfo.value)
        else:
            assert next_state(current, event) is expected, (current, event)


# ---------------------------------------------------------------------------
# Focused rules
# ---------------------------------------------------------------------------


def test_tombstone_cannot_be_resurrected_by_adoption_or_download() -> None:
    for event in (ItemEvent.ADOPT_FILE, ItemEvent.DOWNLOAD_SUCCEEDED):
        with pytest.raises(InvalidTransition):
            next_state(TOMBSTONED, event)
    # Only REQUEUE clears a tombstone; DELETE_ACKNOWLEDGED is an idempotent no-op.
    assert next_state(TOMBSTONED, ItemEvent.REQUEUE) is None
    assert next_state(TOMBSTONED, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED
    # After REQUEUE the item is new again and may be adopted or downloaded.
    assert next_state(None, ItemEvent.ADOPT_FILE) is READY
    assert next_state(None, ItemEvent.DOWNLOAD_SUCCEEDED) is READY


@pytest.mark.parametrize(
    "event",
    [
        ItemEvent.FILE_MISSING,
        ItemEvent.TRANSIENT_FAILURE,
        ItemEvent.LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE,
        ItemEvent.RECHECK_UNAVAILABLE,
    ],
)
def test_tombstone_is_never_changed_by_automatic_file_or_failure_events(event: ItemEvent) -> None:
    with pytest.raises(InvalidTransition):
        next_state(TOMBSTONED, event)


def test_missing_is_distinct_from_tombstoned() -> None:
    # Missing only arises from a ready item whose file disappeared.
    assert next_state(READY, ItemEvent.FILE_MISSING) is MISSING
    # Repeated missing detection is an idempotent no-op ("missing stays missing").
    assert next_state(MISSING, ItemEvent.FILE_MISSING) is MISSING
    # Missing does not become tombstoned/legacy/unavailable/retryable by itself.
    for event in (
        ItemEvent.ADOPT_FILE,
        ItemEvent.DOWNLOAD_SUCCEEDED,
    ):
        assert next_state(MISSING, event) is READY
    # Missing can be repaired by a successful download or adoption.
    assert next_state(MISSING, ItemEvent.DOWNLOAD_SUCCEEDED) is READY
    assert next_state(MISSING, ItemEvent.ADOPT_FILE) is READY
    # An explicit delete acknowledged turns a missing item into a tombstone.
    assert next_state(MISSING, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED
    # An explicit requeue clears it like any other item.
    assert next_state(MISSING, ItemEvent.REQUEUE) is None
    # Missing never arises from any other state through FILE_MISSING.
    for other in (None, UNAVAILABLE, RETRYABLE_FAILURE, LOCAL_FAILURE, LEGACY, TOMBSTONED):
        with pytest.raises(InvalidTransition):
            next_state(other, ItemEvent.FILE_MISSING)


@pytest.mark.parametrize("current", ALL_CURRENTS, ids=lambda state: "none" if state is None else state.value)
def test_requeue_clears_every_state_to_none(current: ItemState | None) -> None:
    assert next_state(current, ItemEvent.REQUEUE) is None


@pytest.mark.parametrize("current", ALL_CURRENTS, ids=lambda state: "none" if state is None else state.value)
def test_delete_acknowledged_tombstones_every_state(current: ItemState | None) -> None:
    assert next_state(current, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED


@pytest.mark.parametrize(
    "current",
    [None, READY, MISSING, UNAVAILABLE, RETRYABLE_FAILURE, LOCAL_FAILURE, LEGACY],
    ids=lambda state: "none" if state is None else state.value,
)
@pytest.mark.parametrize("event", [ItemEvent.ADOPT_FILE, ItemEvent.DOWNLOAD_SUCCEEDED])
def test_success_events_lead_to_ready_from_every_non_tombstoned_state(
    current: ItemState | None, event: ItemEvent
) -> None:
    assert next_state(current, event) is READY


@pytest.mark.parametrize("current", [None, MISSING, UNAVAILABLE, RETRYABLE_FAILURE], ids=lambda state: "none" if state is None else state.value)
@pytest.mark.parametrize(
    "event, expected",
    [
        (ItemEvent.TRANSIENT_FAILURE, RETRYABLE_FAILURE),
        (ItemEvent.LOCAL_FAILURE, LOCAL_FAILURE),
        (ItemEvent.VIDEO_UNAVAILABLE, UNAVAILABLE),
    ],
)
def test_failure_events_are_allowed_from_attemptable_states(
    current: ItemState | None, event: ItemEvent, expected: ItemState
) -> None:
    assert next_state(current, event) is expected


@pytest.mark.parametrize("current", [READY, LOCAL_FAILURE, LEGACY, TOMBSTONED], ids=lambda state: state.value)
@pytest.mark.parametrize(
    "event",
    [ItemEvent.TRANSIENT_FAILURE, ItemEvent.LOCAL_FAILURE, ItemEvent.VIDEO_UNAVAILABLE],
)
def test_failure_events_are_invalid_from_settled_states(current: ItemState, event: ItemEvent) -> None:
    with pytest.raises(InvalidTransition):
        next_state(current, event)


def test_recheck_unavailable_only_applies_to_unavailable_items() -> None:
    assert next_state(UNAVAILABLE, ItemEvent.RECHECK_UNAVAILABLE) is UNAVAILABLE
    for other in (None, READY, MISSING, RETRYABLE_FAILURE, LOCAL_FAILURE, LEGACY, TOMBSTONED):
        with pytest.raises(InvalidTransition):
            next_state(other, ItemEvent.RECHECK_UNAVAILABLE)


def test_enum_values_and_strings_are_accepted() -> None:
    assert next_state("ready", "file_missing") is MISSING
    assert next_state(TOMBSTONED, "requeue") is None
    assert next_state(None, ItemEvent.DOWNLOAD_SUCCEEDED) is READY
    with pytest.raises(InvalidTransition):
        next_state("not-a-state", ItemEvent.ADOPT_FILE)
    with pytest.raises(InvalidTransition):
        next_state(READY, "not-an-event")


# ---------------------------------------------------------------------------
# Representative workflows
# ---------------------------------------------------------------------------


def test_tombstone_workflow_sequence() -> None:
    state: ItemState | None = None
    state = next_state(state, ItemEvent.ADOPT_FILE)
    assert state is READY
    state = next_state(state, ItemEvent.FILE_MISSING)
    assert state is MISSING
    state = next_state(state, ItemEvent.DOWNLOAD_SUCCEEDED)
    assert state is READY
    state = next_state(state, ItemEvent.DELETE_ACKNOWLEDGED)
    assert state is TOMBSTONED
    # Every automatic event is now rejected; only a second delete ack or an
    # explicit requeue is accepted.
    for event in (
        ItemEvent.ADOPT_FILE,
        ItemEvent.FILE_MISSING,
        ItemEvent.DOWNLOAD_SUCCEEDED,
        ItemEvent.TRANSIENT_FAILURE,
        ItemEvent.LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE,
        ItemEvent.RECHECK_UNAVAILABLE,
    ):
        with pytest.raises(InvalidTransition):
            next_state(state, event)
    assert next_state(state, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED
    state = next_state(state, ItemEvent.REQUEUE)
    assert state is None
    assert next_state(state, ItemEvent.DOWNLOAD_SUCCEEDED) is READY


def test_retry_and_local_failure_workflow() -> None:
    state: ItemState | None = None
    state = next_state(state, ItemEvent.TRANSIENT_FAILURE)
    assert state is RETRYABLE_FAILURE
    state = next_state(state, ItemEvent.TRANSIENT_FAILURE)  # another retry also failed
    assert state is RETRYABLE_FAILURE
    # A later attempt hits a local problem: LOCAL_FAILURE is sticky.
    state = next_state(state, ItemEvent.LOCAL_FAILURE)
    assert state is LOCAL_FAILURE
    for event in (
        ItemEvent.TRANSIENT_FAILURE,
        ItemEvent.LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE,
        ItemEvent.FILE_MISSING,
        ItemEvent.RECHECK_UNAVAILABLE,
    ):
        with pytest.raises(InvalidTransition):
            next_state(state, event)
    # Explicit requeue is required before another attempt.
    state = next_state(state, ItemEvent.REQUEUE)
    assert state is None
    state = next_state(state, ItemEvent.DOWNLOAD_SUCCEEDED)
    assert state is READY
    # A ready item never accepts download failure events.
    for event in (ItemEvent.TRANSIENT_FAILURE, ItemEvent.LOCAL_FAILURE, ItemEvent.VIDEO_UNAVAILABLE):
        with pytest.raises(InvalidTransition):
            next_state(state, event)


def test_unavailable_recheck_workflow() -> None:
    state: ItemState | None = None
    state = next_state(state, ItemEvent.VIDEO_UNAVAILABLE)
    assert state is UNAVAILABLE
    state = next_state(state, ItemEvent.RECHECK_UNAVAILABLE)
    assert state is UNAVAILABLE
    # A recheck that hits a transient error becomes retryable; an existing
    # tagged file for the item can also be adopted straight to ready.
    assert next_state(state, ItemEvent.TRANSIENT_FAILURE) is RETRYABLE_FAILURE
    assert next_state(state, ItemEvent.ADOPT_FILE) is READY
    # Availability returning and a download succeeding makes it ready.
    state = next_state(state, ItemEvent.DOWNLOAD_SUCCEEDED)
    assert state is READY


def test_local_failure_can_still_be_resolved_by_adoption_or_delete() -> None:
    state = next_state(None, ItemEvent.LOCAL_FAILURE)
    assert state is LOCAL_FAILURE
    assert next_state(state, ItemEvent.ADOPT_FILE) is READY
    assert next_state(state, ItemEvent.DOWNLOAD_SUCCEEDED) is READY
    assert next_state(state, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED
    assert next_state(state, ItemEvent.REQUEUE) is None


def test_legacy_item_is_skipped_until_adopted_or_downloaded() -> None:
    # LEGACY has no incoming automatic transition; it is established by import.
    assert next_state(LEGACY, ItemEvent.ADOPT_FILE) is READY
    assert next_state(LEGACY, ItemEvent.DOWNLOAD_SUCCEEDED) is READY
    assert next_state(LEGACY, ItemEvent.DELETE_ACKNOWLEDGED) is TOMBSTONED
    assert next_state(LEGACY, ItemEvent.REQUEUE) is None
    for event in (
        ItemEvent.FILE_MISSING,
        ItemEvent.TRANSIENT_FAILURE,
        ItemEvent.LOCAL_FAILURE,
        ItemEvent.VIDEO_UNAVAILABLE,
        ItemEvent.RECHECK_UNAVAILABLE,
    ):
        with pytest.raises(InvalidTransition):
            next_state(LEGACY, event)


# ---------------------------------------------------------------------------
# plan_track
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "state, expected",
    [
        (None, PlannedAction.DOWNLOAD_NEW),
        (READY, PlannedAction.SKIP_PRESENT),
        (MISSING, PlannedAction.DOWNLOAD_REPAIR),
        (LOCAL_FAILURE, PlannedAction.SKIP_LOCAL_FAILURE),
        (TOMBSTONED, PlannedAction.SKIP_TOMBSTONED),
        (LEGACY, PlannedAction.SKIP_LEGACY),
    ],
    ids=["none", "ready", "missing", "local_failure", "tombstoned", "legacy"],
)
def test_plan_fixed_states_ignore_retry_and_unavailable_fields(
    state: ItemState | None, expected: PlannedAction
) -> None:
    variants = [
        {},
        {"next_retry_at": NOW - timedelta(hours=1)},
        {"next_retry_at": NOW + timedelta(hours=1)},
        {"unavailable_at": NOW - timedelta(days=30), "recheck_days": 7},
        {"unavailable_checked_at": NOW - timedelta(days=30), "recheck_days": 7},
        {"unavailable_at": NOW, "recheck_days": 7},
        {"unavailable_at": NOW - timedelta(days=30), "unavailable_checked_at": NOW, "recheck_days": 7},
    ]
    for kwargs in variants:
        decision = plan_track(state, now=NOW, **kwargs)
        assert decision.action is expected, (state, kwargs)
        assert isinstance(decision, PlanDecision)
        assert isinstance(decision.reason, str) and decision.reason


def test_plan_fixed_state_reasons_are_documented() -> None:
    assert plan_track(None, now=NOW).reason == "new track; no item exists yet"
    assert plan_track(READY, now=NOW).reason == "already present"
    assert plan_track(MISSING, now=NOW).reason == "local file missing; repair needed"
    assert plan_track(LOCAL_FAILURE, now=NOW).reason == "local failure; explicit requeue required"
    assert plan_track(TOMBSTONED, now=NOW).reason == "tombstoned; never downloaded"
    assert plan_track(LEGACY, now=NOW).reason == "legacy archive entry without a local path"


@pytest.mark.parametrize(
    "next_retry_at, expected",
    [
        (None, PlannedAction.DOWNLOAD_RETRY),
        (NOW - timedelta(seconds=1), PlannedAction.DOWNLOAD_RETRY),
        (NOW, PlannedAction.DOWNLOAD_RETRY),
        (NOW + timedelta(seconds=1), PlannedAction.SKIP_WAITING_RETRY),
        (NOW + timedelta(hours=1), PlannedAction.SKIP_WAITING_RETRY),
        (NOW + timedelta(days=3), PlannedAction.SKIP_WAITING_RETRY),
    ],
    ids=["no-retry-time", "past", "exactly-now", "in-1s", "in-1h", "in-3d"],
)
def test_plan_retryable_failure_waits_until_next_retry_at(
    next_retry_at: datetime | None, expected: PlannedAction
) -> None:
    decision = plan_track(RETRYABLE_FAILURE, now=NOW, next_retry_at=next_retry_at)
    assert decision.action is expected
    if expected is PlannedAction.DOWNLOAD_RETRY:
        assert decision.reason == "retry due"
    else:
        assert decision.reason == "retry not due"


def test_plan_retryable_failure_compares_instants_across_timezones() -> None:
    plus_five = timezone(timedelta(hours=5))
    future_in_other_zone = (NOW + timedelta(minutes=10)).astimezone(plus_five)
    assert future_in_other_zone.utcoffset() == timedelta(hours=5)
    assert plan_track(RETRYABLE_FAILURE, now=NOW, next_retry_at=future_in_other_zone).action is PlannedAction.SKIP_WAITING_RETRY
    now_in_other_zone = NOW.astimezone(plus_five)
    same_instant = NOW.astimezone(timezone(timedelta(hours=-4)))
    assert plan_track(RETRYABLE_FAILURE, now=now_in_other_zone, next_retry_at=same_instant).action is PlannedAction.DOWNLOAD_RETRY


def test_plan_retryable_failure_ignores_unavailable_fields() -> None:
    decision = plan_track(
        RETRYABLE_FAILURE,
        now=NOW,
        next_retry_at=NOW + timedelta(hours=1),
        unavailable_at=NOW - timedelta(days=30),
        unavailable_checked_at=NOW - timedelta(days=30),
        recheck_days=7,
    )
    assert decision.action is PlannedAction.SKIP_WAITING_RETRY


UNAVAILABLE_CASES = [
    # (recheck_days, unavailable_at, unavailable_checked_at, expected)
    # periodic recheck disabled: always skip, regardless of timestamps
    (0, NOW - timedelta(days=365), NOW - timedelta(days=365), PlannedAction.SKIP_UNAVAILABLE),
    (0, None, None, PlannedAction.SKIP_UNAVAILABLE),
    (-1, NOW - timedelta(days=365), None, PlannedAction.SKIP_UNAVAILABLE),
    # never checked at all -> due as soon as recheck is enabled
    (7, None, None, PlannedAction.DOWNLOAD_RECHECK),
    (1, None, None, PlannedAction.DOWNLOAD_RECHECK),
    # unavailable_checked_at absent -> interval measured from unavailable_at
    (7, NOW - timedelta(days=8), None, PlannedAction.DOWNLOAD_RECHECK),
    (7, NOW - timedelta(days=2), None, PlannedAction.SKIP_UNAVAILABLE),
    # unavailable_checked_at present decides
    (7, NOW - timedelta(days=30), NOW - timedelta(days=8), PlannedAction.DOWNLOAD_RECHECK),
    (7, NOW - timedelta(days=30), NOW - timedelta(days=2), PlannedAction.SKIP_UNAVAILABLE),
    # exactly at the interval -> due; one second short -> not due
    (7, NOW - timedelta(days=30), NOW - timedelta(days=7), PlannedAction.DOWNLOAD_RECHECK),
    (7, NOW - timedelta(days=30), NOW - timedelta(days=7) + timedelta(seconds=1), PlannedAction.SKIP_UNAVAILABLE),
    (7, NOW - timedelta(days=30), NOW - timedelta(hours=1), PlannedAction.SKIP_UNAVAILABLE),
    # the later of checked_at / unavailable_at is treated as the last check
    (7, NOW - timedelta(days=1), NOW - timedelta(days=10), PlannedAction.SKIP_UNAVAILABLE),
    (7, NOW - timedelta(days=10), NOW - timedelta(days=1), PlannedAction.SKIP_UNAVAILABLE),
    (7, NOW - timedelta(days=10), None, PlannedAction.DOWNLOAD_RECHECK),
    # single-day interval
    (1, None, NOW - timedelta(hours=25), PlannedAction.DOWNLOAD_RECHECK),
    (1, None, NOW - timedelta(hours=23), PlannedAction.SKIP_UNAVAILABLE),
    # 30-day interval
    (30, NOW - timedelta(days=29), None, PlannedAction.SKIP_UNAVAILABLE),
    (30, NOW - timedelta(days=30), None, PlannedAction.DOWNLOAD_RECHECK),
]


@pytest.mark.parametrize("recheck_days, unavailable_at, checked_at, expected", UNAVAILABLE_CASES)
def test_plan_unavailable_recheck_policy(
    recheck_days: int,
    unavailable_at: datetime | None,
    checked_at: datetime | None,
    expected: PlannedAction,
) -> None:
    decision = plan_track(
        UNAVAILABLE,
        now=NOW,
        unavailable_at=unavailable_at,
        unavailable_checked_at=checked_at,
        recheck_days=recheck_days,
    )
    assert decision.action is expected
    if expected is PlannedAction.SKIP_UNAVAILABLE:
        if recheck_days <= 0:
            assert decision.reason == "unavailable; periodic recheck disabled"
        else:
            assert decision.reason == "unavailable; recheck not due"
    else:
        assert decision.reason in {"unavailable; recheck due", "unavailable; recheck due (never checked)"}
        if checked_at is None and unavailable_at is None:
            assert decision.reason == "unavailable; recheck due (never checked)"


def test_plan_unavailable_never_downloads_normal_new_or_retry_actions() -> None:
    for recheck_days in (0, 1, 7, 30):
        for unavailable_at in (None, NOW - timedelta(days=60), NOW - timedelta(days=3)):
            for checked_at in (None, NOW - timedelta(days=60), NOW - timedelta(days=3), NOW):
                action = plan_track(
                    UNAVAILABLE,
                    now=NOW,
                    unavailable_at=unavailable_at,
                    unavailable_checked_at=checked_at,
                    recheck_days=recheck_days,
                ).action
                assert action in {PlannedAction.DOWNLOAD_RECHECK, PlannedAction.SKIP_UNAVAILABLE}


def test_plan_never_returns_skip_duplicate_and_covers_each_state() -> None:
    expected_actions: dict[ItemState | None, set[PlannedAction]] = {
        None: {PlannedAction.DOWNLOAD_NEW},
        READY: {PlannedAction.SKIP_PRESENT},
        MISSING: {PlannedAction.DOWNLOAD_REPAIR},
        UNAVAILABLE: {PlannedAction.DOWNLOAD_RECHECK, PlannedAction.SKIP_UNAVAILABLE},
        RETRYABLE_FAILURE: {PlannedAction.DOWNLOAD_RETRY, PlannedAction.SKIP_WAITING_RETRY},
        LOCAL_FAILURE: {PlannedAction.SKIP_LOCAL_FAILURE},
        TOMBSTONED: {PlannedAction.SKIP_TOMBSTONED},
        LEGACY: {PlannedAction.SKIP_LEGACY},
    }
    assert set(expected_actions) == set(ALL_CURRENTS)
    for state in ALL_CURRENTS:
        seen: set[PlannedAction] = set()
        for recheck_days in (0, 7):
            for checked_at in (None, NOW - timedelta(days=30), NOW):
                for retry_at in (None, NOW - timedelta(seconds=1), NOW + timedelta(hours=1)):
                    decision = plan_track(
                        state,
                        now=NOW,
                        next_retry_at=retry_at,
                        unavailable_at=NOW - timedelta(days=30),
                        unavailable_checked_at=checked_at,
                        recheck_days=recheck_days,
                    )
                    assert decision.action is not PlannedAction.SKIP_DUPLICATE
                    assert isinstance(decision.reason, str) and decision.reason
                    seen.add(decision.action)
        assert seen == expected_actions[state], state
        # TOMBSTONED and LOCAL_FAILURE never schedule any download.
        if state in (TOMBSTONED, LOCAL_FAILURE, READY, LEGACY):
            assert not any(action.value.startswith("download_") for action in seen)


def test_plan_tombstoned_never_downloads_even_with_stale_retry_and_recheck_due() -> None:
    decision = plan_track(
        TOMBSTONED,
        now=NOW,
        next_retry_at=NOW - timedelta(days=100),
        unavailable_at=NOW - timedelta(days=100),
        recheck_days=1,
    )
    assert decision.action is PlannedAction.SKIP_TOMBSTONED


def test_plan_naive_timestamps_are_treated_as_utc() -> None:
    naive_now = datetime(2026, 6, 1, 12, 0, 0)
    naive_retry = datetime(2026, 6, 1, 12, 0, 30)
    assert plan_track(RETRYABLE_FAILURE, now=naive_now, next_retry_at=naive_retry).action is PlannedAction.SKIP_WAITING_RETRY
    assert plan_track(RETRYABLE_FAILURE, now=NOW, next_retry_at=naive_retry).action is PlannedAction.SKIP_WAITING_RETRY
    assert plan_track(UNAVAILABLE, now=NOW, unavailable_checked_at=datetime(2026, 5, 1), recheck_days=7).action is PlannedAction.DOWNLOAD_RECHECK


def test_plan_retry_due_after_backoff_is_computed() -> None:
    next_retry = compute_next_retry(NOW, 2, base_seconds=30, max_seconds=900, jitter=0.0, random_value=0.5)
    assert next_retry == NOW + timedelta(seconds=60)
    assert plan_track(RETRYABLE_FAILURE, now=NOW, next_retry_at=next_retry).action is PlannedAction.SKIP_WAITING_RETRY
    assert (
        plan_track(RETRYABLE_FAILURE, now=NOW + timedelta(seconds=59), next_retry_at=next_retry).action
        is PlannedAction.SKIP_WAITING_RETRY
    )
    assert (
        plan_track(RETRYABLE_FAILURE, now=NOW + timedelta(seconds=60), next_retry_at=next_retry).action
        is PlannedAction.DOWNLOAD_RETRY
    )
    assert (
        plan_track(RETRYABLE_FAILURE, now=NOW + timedelta(seconds=61), next_retry_at=next_retry).action
        is PlannedAction.DOWNLOAD_RETRY
    )


# ---------------------------------------------------------------------------
# compute_next_retry
# ---------------------------------------------------------------------------


def _delay_seconds(now: datetime, attempt_count: int, **kwargs: object) -> float:
    result = compute_next_retry(now, attempt_count, **kwargs)  # type: ignore[arg-type]
    assert isinstance(result, datetime)
    assert result.utcoffset() == timedelta(0)
    return (result - now).total_seconds()


BACKOFF_CASES = [
    # (attempt, base, max, jitter, random_value, expected_delay_seconds)
    # exponential backoff, no jitter; attempt count starts at 1
    (1, 30, 900, 0.0, 0.5, 30),
    (2, 30, 900, 0.0, 0.5, 60),
    (3, 30, 900, 0.0, 0.5, 120),
    (4, 30, 900, 0.0, 0.5, 240),
    (5, 30, 900, 0.0, 0.5, 480),
    # capped at max_seconds: min(900, 30 * 2**5) = 900
    (6, 30, 900, 0.0, 0.5, 900),
    (7, 30, 900, 0.0, 0.5, 900),
    (1000000, 30, 900, 0.0, 0.5, 900),
    # jitter around base, attempt 1: factor = 1 + 0.2*(2r - 1)
    (1, 30, 900, 0.2, 0.0, 24),
    (1, 30, 900, 0.2, 0.25, 27),
    (1, 30, 900, 0.2, 0.5, 30),
    (1, 30, 900, 0.2, 0.75, 33),
    (1, 30, 900, 0.2, 1.0, 36),
    # the same factor applies on later attempts
    (2, 30, 900, 0.2, 0.0, 48),
    (2, 30, 900, 0.2, 1.0, 72),
    (3, 30, 900, 0.5, 0.0, 60),
    (3, 30, 900, 0.5, 1.0, 180),
    # raw backoff capped at max first, then jitter, then clamped to max again
    (2, 30, 50, 0.2, 0.0, 40),  # raw 50 * 0.8
    (2, 30, 50, 0.2, 0.25, 45),  # raw 50 * 0.9
    (2, 30, 50, 0.2, 0.5, 50),
    (2, 30, 50, 0.2, 0.75, 50),  # 55 -> clamped
    (2, 30, 50, 0.2, 1.0, 50),  # 60 -> clamped
    (2, 30, 50, 0.0, 1.0, 50),  # no jitter: clamped raw
    (10, 30, 50, 0.2, 0.75, 50),
    # full jitter range 0..1: factor in (1 - jitter) .. (1 + jitter)
    (1, 10, 100, 1.0, 0.0, 0),  # factor 0 -> immediate retry
    (1, 10, 100, 1.0, 0.25, 5),
    (1, 10, 100, 1.0, 0.5, 10),
    (1, 10, 100, 0.75, 0.75, 13.75),  # factor 1 + 0.75*0.5 = 1.375
    (1, 10, 100, 1.0, 1.0, 20),
    (3, 20, 1000, 0.3, 0.0, 56),  # raw 80 * 0.7
    (3, 20, 1000, 0.3, 0.5, 80),
    (3, 20, 1000, 0.3, 1.0, 104),
    # zero base or zero max -> no delay
    (1, 0, 900, 0.2, 1.0, 0),
    (3, 0, 0, 0.5, 1.0, 0),
    (1, 30, 0, 0.2, 1.0, 0),
    (1, 30, 0, 0.2, 0.0, 0),
]


@pytest.mark.parametrize("attempt, base, maximum, jitter, random_value, expected", BACKOFF_CASES)
def test_compute_next_retry_backoff_and_jitter(
    attempt: int, base: float, maximum: float, jitter: float, random_value: float, expected: float
) -> None:
    delay = _delay_seconds(
        NOW, attempt, base_seconds=base, max_seconds=maximum, jitter=jitter, random_value=random_value
    )
    assert delay == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("jitter", [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("attempt, base, maximum, expected", [(1, 30, 900, 30), (2, 30, 900, 60), (4, 30, 900, 240)])
def test_random_value_half_is_the_unjittered_backoff(
    jitter: float, attempt: int, base: float, maximum: float, expected: float
) -> None:
    delay = _delay_seconds(NOW, attempt, base_seconds=base, max_seconds=maximum, jitter=jitter, random_value=0.5)
    assert delay == pytest.approx(expected, abs=1e-6)


def test_jitter_bounds_are_respected_and_monotonic() -> None:
    delays = [
        _delay_seconds(NOW, 3, base_seconds=20, max_seconds=1000, jitter=0.3, random_value=i / 10)
        for i in range(11)
    ]
    assert delays[0] == pytest.approx(56.0, abs=1e-6)
    assert delays[-1] == pytest.approx(104.0, abs=1e-6)
    assert all(56.0 - 1e-6 <= delay <= 104.0 + 1e-6 for delay in delays)
    assert delays == sorted(delays)
    # symmetric around the unjittered backoff at r = 0.5
    assert delays[5] == pytest.approx(80.0, abs=1e-6)


def test_delay_never_negative_and_never_exceeds_max_seconds() -> None:
    for attempt in range(1, 25):
        for jitter in (0.0, 0.1, 0.5, 1.0):
            for random_value in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
                for base, maximum in ((30, 900), (30, 50), (10, 10), (1, 3)):
                    delay = _delay_seconds(
                        NOW,
                        attempt,
                        base_seconds=base,
                        max_seconds=maximum,
                        jitter=jitter,
                        random_value=random_value,
                    )
                    assert 0.0 <= delay <= maximum + 1e-9, (attempt, jitter, random_value, base, maximum, delay)


def test_random_default_is_used_when_random_value_is_omitted() -> None:
    # base 30, attempt 1, jitter 0.2 -> delay must lie within [24, 36]
    for _ in range(20):
        delay = _delay_seconds(NOW, 1, base_seconds=30, max_seconds=900, jitter=0.2)
        assert 24.0 - 1e-9 <= delay <= 36.0 + 1e-9
    # Capped raw 900 with jitter 0.2 -> delay within [720, 900]
    for _ in range(20):
        delay = _delay_seconds(NOW, 8, base_seconds=30, max_seconds=900, jitter=0.2)
        assert 720.0 - 1e-9 <= delay <= 900.0 + 1e-9


def test_compute_next_retry_handles_aware_non_utc_and_naive_now() -> None:
    plus_two = timezone(timedelta(hours=2))
    local_now = NOW.astimezone(plus_two)
    result = compute_next_retry(local_now, 1, base_seconds=30, max_seconds=900, jitter=0.0, random_value=0.5)
    assert result.utcoffset() == timedelta(0)
    assert result == NOW + timedelta(seconds=30)

    naive_now = datetime(2026, 6, 1, 12, 0, 0)
    naive_result = compute_next_retry(naive_now, 1, base_seconds=30, max_seconds=900, jitter=0.0, random_value=0.5)
    assert naive_result == NOW + timedelta(seconds=30)
    assert naive_result.utcoffset() == timedelta(0)


def test_compute_next_retry_is_deterministic_for_a_fixed_random_value() -> None:
    kwargs = {"base_seconds": 30, "max_seconds": 900, "jitter": 0.35, "random_value": 0.8}
    first = compute_next_retry(NOW, 4, **kwargs)
    for _ in range(5):
        assert compute_next_retry(NOW, 4, **kwargs) == first
    assert first > NOW


@pytest.mark.parametrize("bad_attempt", [0, -1, -100, True, False, 1.5, "1", None])
def test_compute_next_retry_rejects_invalid_attempt_counts(bad_attempt: object) -> None:
    with pytest.raises(ValueError):
        compute_next_retry(NOW, bad_attempt, base_seconds=30, max_seconds=900)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_seconds": -1, "max_seconds": 900},
        {"base_seconds": 30, "max_seconds": -1},
        {"base_seconds": float("nan"), "max_seconds": 900},
        {"base_seconds": 30, "max_seconds": float("nan")},
        {"base_seconds": float("inf"), "max_seconds": 900},
        {"base_seconds": 30, "max_seconds": float("inf")},
        {"base_seconds": 30, "max_seconds": 900, "jitter": -0.01},
        {"base_seconds": 30, "max_seconds": 900, "jitter": 1.01},
        {"base_seconds": 30, "max_seconds": 900, "jitter": float("nan")},
        {"base_seconds": 30, "max_seconds": 900, "random_value": -0.01},
        {"base_seconds": 30, "max_seconds": 900, "random_value": 1.01},
        {"base_seconds": 30, "max_seconds": 900, "random_value": float("nan")},
        {"base_seconds": 30, "max_seconds": 900, "random_value": float("inf")},
    ],
)
def test_compute_next_retry_rejects_invalid_numeric_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        compute_next_retry(NOW, 1, **kwargs)


def test_backoff_grows_monotonically_until_the_cap_without_jitter() -> None:
    delays = [
        _delay_seconds(NOW, attempt, base_seconds=15, max_seconds=200, jitter=0.0, random_value=0.5)
        for attempt in range(1, 10)
    ]
    assert delays == [15, 30, 60, 120, 200, 200, 200, 200, 200]
