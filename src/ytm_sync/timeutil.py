"""UTC clock helpers.  All persisted and compared timestamps are aware UTC."""

from __future__ import annotations

from datetime import datetime, timezone

UTC = timezone.utc


def utc_now() -> datetime:
    """Return the current time as an aware UTC datetime."""

    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    """Normalise a datetime to aware UTC (naive values are assumed UTC)."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_iso(value: datetime) -> str:
    """Serialise an aware datetime to a sortable ISO-8601 UTC string."""

    return ensure_utc(value).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_iso(text: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp stored in state; None/empty -> None."""

    if text is None:
        return None
    raw = text.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    return ensure_utc(datetime.fromisoformat(raw))


def format_local_timestamp(value: datetime) -> str:
    """Format a timestamp for human-readable session-log headers."""

    return ensure_utc(value).astimezone().strftime("%Y-%m-%d %H:%M:%S")
