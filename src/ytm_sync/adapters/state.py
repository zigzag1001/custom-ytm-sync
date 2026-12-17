"""SQLite-backed state store for one library root.

Design summary (see ``docs/ARCHITECTURE.md``):

* Persistent state lives in ``<root>/.ytm-sync/state.sqlite3``.  Read-write
  stores use WAL journaling, ``foreign_keys=ON``, a busy timeout and a
  versioned ``schema_migrations`` table.  :meth:`StateStore.close` runs
  ``PRAGMA wal_checkpoint(TRUNCATE)`` so an idle database can be snapshotted
  by a read-only run.  Schema version 2 adds the ReplayGain ledger
  ``replaygain_files`` (see :meth:`StateStore.update_replaygain_files`).
* **Every read-only store works on an in-memory database** and is
  ``read_only=True, in_memory=True, writable=True``: an existing database is
  snapshotted with ``mode=ro&immutable=1`` plus ``sqlite3.Connection.backup``
  into ``:memory:`` (the source connection is closed immediately), while an
  absent/empty database gets a fresh in-memory schema.  Mutations in
  read-only mode are therefore allowed for simulation, never raise
  :class:`ReadOnlyViolation`, and can never reach the disk.  Absent/empty
  persistent databases yield ``is_new=True``; an existing database yields
  ``is_new=False`` and its meta/rows are visible in the working copy.
  Read-only opening fails closed with :class:`StateError` when the existing
  database has a non-empty ``-wal`` sidecar, is not a ytm-sync database or
  has an unsupported schema version.
* Timestamps are stored as ISO-8601 UTC text (:mod:`ytm_sync.timeutil`) and
  read back as aware UTC datetimes.  Passing ``now`` is optional everywhere;
  when omitted the injected ``clock`` is used.
* Mutating state transitions run in one ``BEGIN IMMEDIATE`` transaction and
  roll back completely on any error.  Library-relative paths are validated
  and normalised to canonical POSIX form before storage; the schema repeats
  the essential checks as a backstop.
* Tombstones are durable: ``record_ready`` refuses a tombstoned item with
  :class:`StateError`; ``record_missing`` only transitions ``READY ->
  MISSING`` and never touches tombstones; only explicit removal
  (:meth:`delete_item` / :meth:`requeue_item`) clears one.

Helpers beyond the base contract: :meth:`record_legacy` (bare legacy IDs),
:meth:`record_missing_file` (migration "missing path" in one transaction),
:meth:`requeue_item`, :meth:`get_publish_journal`, :meth:`close` /
:meth:`open`, :attr:`db_path`, :attr:`connection` (diagnostics), and the
module-level :data:`UNSET` sentinel used by :meth:`update_pending_work`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
import threading
from collections.abc import Mapping as MappingABC
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ..errors import StateError
from ..models import (
    DEFAULT_LIBRARY_ID,
    ItemState,
    LibraryItem,
    LocalFile,
    PendingWork,
    PublishJournalEntry,
    ReplaygainRecord,
    ReplaygainStatus,
    SourceKind,
    SourceMember,
    SourceRecord,
    Tombstone,
    WorkKind,
    WorkStatus,
)
from ..state_paths import state_db_path
from ..state_copies import bootstrap_active_from_cold
from ..timeutil import ensure_utc, parse_iso, to_iso, utc_now
from .fs import CONTROL_DIR, normalize_relative_path

logger = logging.getLogger("ytm_sync.state")

__all__ = [
    "LEGACY_IMPORTED_META_KEY",
    "META_LEGACY_IMPORTED",
    "SCHEMA_VERSION",
    "STATE_DB_FILENAME",
    "SYNC_DEDUPE_KEY",
    "SYNC_REQUEST_DEDUPE_KEY",
    "UNSET",
    "StateStore",
]

STATE_DB_FILENAME = "state.sqlite3"
SCHEMA_VERSION = 2
SYNC_REQUEST_DEDUPE_KEY = "sync"
SYNC_DEDUPE_KEY = SYNC_REQUEST_DEDUPE_KEY
LEGACY_IMPORTED_META_KEY = "legacy_archive_imported_at"
META_LEGACY_IMPORTED = LEGACY_IMPORTED_META_KEY

_READY = ItemState.READY.value
_MISSING = ItemState.MISSING.value
_UNAVAILABLE = ItemState.UNAVAILABLE.value
_RETRYABLE = ItemState.RETRYABLE_FAILURE.value
_LOCAL_FAILURE = ItemState.LOCAL_FAILURE.value
_TOMBSTONED = ItemState.TOMBSTONED.value
_LEGACY = ItemState.LEGACY.value
_ALL_STATES = (_READY, _MISSING, _UNAVAILABLE, _RETRYABLE, _LOCAL_FAILURE, _TOMBSTONED, _LEGACY)

_WORK_KINDS = tuple(kind.value for kind in WorkKind)
_WORK_STATUSES = tuple(status.value for status in WorkStatus)
_SOURCE_KINDS = tuple(kind.value for kind in SourceKind)
_REPLAYGAIN_STATUSES = tuple(status.value for status in ReplaygainStatus)
_SQLITE_INT_MAX = 0x7FFFFFFFFFFFFFFF


class _UnsetType:
    """Sentinel type for :meth:`StateStore.update_pending_work` arguments."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Any = _UnsetType()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# Canonical relative-path shape: non-empty, no leading/trailing slash, no
# backslash, no drive prefix, no empty or '.'/'..' components.  This mirrors
# fs.normalize_relative_path for stored rows.
_REL_PATH_CHECK = (
    "("
    "length(trim(relative_path)) > 0 "
    "AND substr(relative_path, 1, 1) NOT IN ('/', '\\') "
    "AND instr(relative_path, '\\') = 0 "
    "AND relative_path NOT GLOB '[A-Za-z]:*' "
    "AND substr(relative_path, -1) <> '/' "
    "AND instr(relative_path, '//') = 0 "
    "AND ('/' || relative_path || '/') NOT LIKE '%/./%' "
    "AND ('/' || relative_path || '/') NOT LIKE '%/../%'"
    ")"
)

_MIGRATION_1 = f"""
CREATE TABLE library_items (
    library_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('ready', 'missing', 'unavailable', 'retryable_failure', 'local_failure', 'tombstoned', 'legacy')),
    unavailable_reason TEXT,
    retry_category TEXT,
    last_error TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    next_retry_at TEXT,
    unavailable_at TEXT,
    unavailable_checked_at TEXT,
    state_changed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (library_id, video_id)
);

CREATE TABLE local_files (
    library_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    relative_path TEXT NOT NULL CHECK {_REL_PATH_CHECK},
    format TEXT NOT NULL DEFAULT 'opus',
    size_bytes INTEGER CHECK (size_bytes IS NULL OR size_bytes >= 0),
    mtime_ns INTEGER,
    tagged_at TEXT,
    artwork_embedded INTEGER NOT NULL DEFAULT 0 CHECK (artwork_embedded IN (0, 1)),
    artwork_source TEXT,
    published_at TEXT,
    PRIMARY KEY (library_id, video_id),
    UNIQUE (library_id, relative_path),
    FOREIGN KEY (library_id, video_id) REFERENCES library_items (library_id, video_id) ON DELETE CASCADE
);

CREATE TABLE tombstones (
    library_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    relative_path TEXT CHECK (relative_path IS NULL OR {_REL_PATH_CHECK}),
    tombstoned_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (library_id, video_id),
    FOREIGN KEY (library_id, video_id) REFERENCES library_items (library_id, video_id) ON DELETE CASCADE
);

CREATE TABLE sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('playlist', 'album', 'track')),
    youtube_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT 'urls_txt',
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    config_json TEXT NOT NULL DEFAULT '{{}}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_refreshed_at TEXT,
    last_error TEXT,
    UNIQUE (library_id, kind, youtube_id)
);

CREATE INDEX idx_sources_url ON sources (library_id, url);

CREATE TABLE source_members (
    source_id INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    video_id TEXT NOT NULL,
    PRIMARY KEY (source_id, position),
    FOREIGN KEY (source_id) REFERENCES sources (id) ON DELETE CASCADE
);

CREATE TABLE pending_control_work (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    library_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('sync_request', 'delete')),
    dedupe_key TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{{}}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'server_removed', 'done')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    run_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_error TEXT,
    UNIQUE (library_id, kind, dedupe_key)
);

CREATE INDEX idx_pending_kind_status ON pending_control_work (library_id, kind, status);

CREATE TABLE publish_journal (
    video_id TEXT PRIMARY KEY NOT NULL,
    relative_path TEXT NOT NULL CHECK {_REL_PATH_CHECK},
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_library_items_state ON library_items (library_id, state);
"""

# Schema v2: incremental ReplayGain ledger.  It deliberately has no foreign
# key: the ledger also tracks external/legacy audio files that are not
# published library items, and it must survive item deletion/tombstoning as
# long as the file facts are unchanged.  PRIMARY KEY(library_id, relative_path)
# makes each path a single authoritative row; status 'ok' means "this file was
# scanned successfully and its facts were exactly (size_bytes, mtime_ns)".
_MIGRATION_2 = f"""
CREATE TABLE replaygain_files (
    library_id TEXT NOT NULL,
    relative_path TEXT NOT NULL CHECK {_REL_PATH_CHECK},
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    mtime_ns INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'failed')),
    scanned_at TEXT,
    last_error TEXT,
    PRIMARY KEY (library_id, relative_path)
);

CREATE INDEX idx_replaygain_status ON replaygain_files (library_id, status);
"""

_MIGRATIONS: tuple[tuple[int, str], ...] = ((1, _MIGRATION_1), (2, _MIGRATION_2))

_REQUIRED_TABLES = frozenset(
    {
        "schema_migrations",
        "library_items",
        "local_files",
        "tombstones",
        "sources",
        "source_members",
        "pending_control_work",
        "publish_journal",
        "meta",
        "replaygain_files",
    }
)


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_video_id(video_id: Any) -> str:
    if not isinstance(video_id, str):
        raise TypeError("video_id must be a string")
    if not video_id.strip():
        raise ValueError("video_id must be a non-empty string")
    return video_id


def _require_int_id(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _datetime_to_iso(value: datetime, field: str) -> str:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be an aware datetime")
    return to_iso(value)


def _optional_datetime_to_iso(value: datetime | None, field: str) -> str | None:
    if value is None:
        return None
    return _datetime_to_iso(value, field)


def _iso_to_datetime(text: Any, field: str) -> datetime | None:
    if text is None:
        return None
    try:
        return parse_iso(str(text))
    except (TypeError, ValueError) as exc:
        raise StateError(f"invalid timestamp stored in {field}: {text!r}") from exc


def _error_text(message: Any) -> str | None:
    """Normalise an error message for ``last_error``: empty -> NULL."""

    if message is None:
        return None
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    return message if message else None


def _encode_json(value: Any, label: str = "payload") -> str:
    if value is None:
        return "{}"
    if not isinstance(value, MappingABC):
        raise TypeError(f"{label} must be a JSON-serialisable mapping, got {type(value).__name__}")
    try:
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} is not JSON-serialisable: {exc}") from exc


def _decode_json(text: Any, label: str) -> dict[str, Any]:
    if text is None:
        return {}
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise StateError(f"corrupt JSON stored in {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise StateError(f"stored {label} is not a JSON object")
    return value


def _coerce_kind(kind: Any, enum_cls: type, label: str) -> str:
    if isinstance(kind, enum_cls):
        return kind.value
    if isinstance(kind, str):
        try:
            return enum_cls(kind).value
        except ValueError as exc:
            allowed = ", ".join(repr(member.value) for member in enum_cls)
            raise ValueError(f"invalid {label} {kind!r}; expected one of {allowed}") from exc
    raise TypeError(f"{label} must be a {enum_cls.__name__} or string, got {type(kind).__name__}")


def _coerce_work_kind(kind: Any) -> str:
    return _coerce_kind(kind, WorkKind, "work kind")


def _coerce_work_status(status: Any) -> str:
    return _coerce_kind(status, WorkStatus, "work status")


def _coerce_source_kind(kind: Any) -> str:
    return _coerce_kind(kind, SourceKind, "source kind")


# ---------------------------------------------------------------------------
# Row mapping
# ---------------------------------------------------------------------------


def _item_from_row(row: sqlite3.Row) -> LibraryItem:
    raw_state = row["state"]
    try:
        state = ItemState(raw_state)
    except ValueError as exc:
        raise StateError(
            f"library_items row for video {row['video_id']!r} has invalid state {raw_state!r}"
        ) from exc
    try:
        attempt_count = int(row["attempt_count"])
    except (TypeError, ValueError) as exc:
        raise StateError(f"library_items row for {row['video_id']!r} has invalid attempt_count") from exc
    return LibraryItem(
        video_id=row["video_id"],
        state=state,
        library_id=row["library_id"],
        unavailable_reason=row["unavailable_reason"],
        retry_category=row["retry_category"],
        last_error=row["last_error"],
        attempt_count=attempt_count,
        next_retry_at=_iso_to_datetime(row["next_retry_at"], "library_items.next_retry_at"),
        unavailable_at=_iso_to_datetime(row["unavailable_at"], "library_items.unavailable_at"),
        unavailable_checked_at=_iso_to_datetime(
            row["unavailable_checked_at"], "library_items.unavailable_checked_at"
        ),
        state_changed_at=_iso_to_datetime(row["state_changed_at"], "library_items.state_changed_at"),
        created_at=_iso_to_datetime(row["created_at"], "library_items.created_at"),
        updated_at=_iso_to_datetime(row["updated_at"], "library_items.updated_at"),
    )


def _local_file_from_row(row: sqlite3.Row) -> LocalFile:
    return LocalFile(
        video_id=row["video_id"],
        relative_path=row["relative_path"],
        library_id=row["library_id"],
        format=row["format"],
        size_bytes=row["size_bytes"],
        mtime_ns=row["mtime_ns"],
        tagged_at=_iso_to_datetime(row["tagged_at"], "local_files.tagged_at"),
        artwork_embedded=bool(row["artwork_embedded"]),
        artwork_source=row["artwork_source"],
        published_at=_iso_to_datetime(row["published_at"], "local_files.published_at"),
    )


def _tombstone_from_row(row: sqlite3.Row) -> Tombstone:
    tombstoned_at = _iso_to_datetime(row["tombstoned_at"], "tombstones.tombstoned_at")
    if tombstoned_at is None:
        raise StateError(f"tombstones row for {row['video_id']!r} has no tombstoned_at")
    return Tombstone(
        video_id=row["video_id"],
        tombstoned_at=tombstoned_at,
        reason=row["reason"],
        relative_path=row["relative_path"],
        library_id=row["library_id"],
    )


def _source_from_row(row: sqlite3.Row) -> SourceRecord:
    raw_kind = row["kind"]
    try:
        kind = SourceKind(raw_kind)
    except ValueError as exc:
        raise StateError(f"sources row {row['id']} has invalid kind {raw_kind!r}") from exc
    return SourceRecord(
        id=int(row["id"]),
        kind=kind,
        youtube_id=row["youtube_id"],
        url=row["url"],
        title=row["title"],
        active=bool(row["active"]),
        origin=row["origin"],
        config=_decode_json(row["config_json"], f"sources.config_json (id={row['id']})"),
        created_at=_iso_to_datetime(row["created_at"], "sources.created_at"),
        updated_at=_iso_to_datetime(row["updated_at"], "sources.updated_at"),
        last_refreshed_at=_iso_to_datetime(row["last_refreshed_at"], "sources.last_refreshed_at"),
        last_error=row["last_error"],
        library_id=row["library_id"],
    )


def _source_member_from_row(row: sqlite3.Row) -> SourceMember:
    return SourceMember(source_id=int(row["source_id"]), position=int(row["position"]), video_id=row["video_id"])


def _pending_from_row(row: sqlite3.Row) -> PendingWork:
    raw_kind = row["kind"]
    raw_status = row["status"]
    try:
        kind = WorkKind(raw_kind)
    except ValueError as exc:
        raise StateError(f"pending_control_work row {row['id']} has invalid kind {raw_kind!r}") from exc
    try:
        status = WorkStatus(raw_status)
    except ValueError as exc:
        raise StateError(f"pending_control_work row {row['id']} has invalid status {raw_status!r}") from exc
    return PendingWork(
        id=int(row["id"]),
        kind=kind,
        dedupe_key=row["dedupe_key"],
        payload=_decode_json(row["payload_json"], f"pending_control_work.payload_json (id={row['id']})"),
        status=status,
        attempts=int(row["attempts"]),
        run_id=row["run_id"],
        created_at=_iso_to_datetime(row["created_at"], "pending_control_work.created_at"),
        updated_at=_iso_to_datetime(row["updated_at"], "pending_control_work.updated_at"),
        last_error=row["last_error"],
        library_id=row["library_id"],
    )


def _journal_from_row(row: sqlite3.Row, library_id: str) -> PublishJournalEntry:
    return PublishJournalEntry(
        video_id=row["video_id"],
        relative_path=row["relative_path"],
        run_id=row["run_id"],
        created_at=_iso_to_datetime(row["created_at"], "publish_journal.created_at"),
        library_id=library_id,
    )


def _replaygain_from_row(row: sqlite3.Row) -> ReplaygainRecord:
    raw_status = row["status"]
    try:
        ReplaygainStatus(raw_status)
    except ValueError as exc:
        raise StateError(
            f"replaygain_files row for {row['relative_path']!r} has invalid status {raw_status!r}"
        ) from exc
    try:
        size_bytes = int(row["size_bytes"])
        mtime_ns = int(row["mtime_ns"])
    except (TypeError, ValueError) as exc:
        raise StateError(
            f"replaygain_files row for {row['relative_path']!r} has non-integer file facts"
        ) from exc
    return ReplaygainRecord(
        relative_path=row["relative_path"],
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        status=raw_status,
        library_id=row["library_id"],
        scanned_at=_iso_to_datetime(row["scanned_at"], "replaygain_files.scanned_at"),
        last_error=row["last_error"],
    )


# ---------------------------------------------------------------------------
# StateStore
# ---------------------------------------------------------------------------


class StateStore:
    """Per-root SQLite state store.  See module docstring for the model."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        read_only: bool = False,
        clock=utc_now,
        state_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.root: Path = Path(root)
        self.state_dir: Path | None = Path(state_dir).expanduser() if state_dir is not None else None
        self.read_only: bool = bool(read_only)
        self.library_id: str = DEFAULT_LIBRARY_ID
        self._clock = clock
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._closed = False
        self._db_path: Path | None = None
        self.in_memory: bool = False
        self.is_new: bool = False
        try:
            self._open()
        except BaseException:
            conn = self._conn
            self._conn = None
            self._closed = True
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            raise

    # -- construction --------------------------------------------------
    @classmethod
    def open(
        cls,
        root: str | os.PathLike[str],
        *,
        read_only: bool = False,
        clock=utc_now,
        state_dir: str | os.PathLike[str] | None = None,
    ) -> "StateStore":
        """Open (and for read-write, create/migrate) the state store for *root*."""

        return cls(root, read_only=read_only, clock=clock, state_dir=state_dir)

    @property
    def db_path(self) -> Path | None:
        """On-disk database path, or None for a pure in-memory store."""

        return self._db_path

    @property
    def control_dir(self) -> Path:
        return self.root / CONTROL_DIR

    @property
    def writable(self) -> bool:
        """True while the store accepts writes (always true for open stores).

        Read-only stores accept writes into their in-memory working copy;
        ``read_only``/``in_memory`` distinguish simulation from persistence.
        """

        return self._conn is not None and not self._closed

    @property
    def connection(self) -> sqlite3.Connection:
        """Raw connection (diagnostics/tests only; prefer public methods)."""

        with self._lock:
            return self._require_conn()

    @property
    def legacy_imported(self) -> str | None:
        """Value of meta ``legacy_archive_imported_at`` (None when not imported)."""

        return self.get_meta(LEGACY_IMPORTED_META_KEY)

    @property
    def legacy_imported_at(self) -> str | None:
        """Alias of :attr:`legacy_imported`."""

        return self.legacy_imported

    def _require_conn(self) -> sqlite3.Connection:
        conn = self._conn
        if conn is None or self._closed:
            raise StateError("state store is closed")
        return conn

    # Kept as an explicit name: mutators require an open (writable) store.
    # Read-only stores are in-memory working copies and are always allowed to
    # write there, so this never raises ReadOnlyViolation.
    def _ensure_writable(self) -> sqlite3.Connection:
        return self._require_conn()

    def _now(self, now: datetime | None) -> datetime:
        if now is None:
            value = self._clock()
            if not isinstance(value, datetime):
                raise StateError("injected clock must return a datetime")
            return ensure_utc(value)
        if not isinstance(now, datetime):
            raise TypeError("now must be an aware datetime")
        return ensure_utc(now)

    # -- low-level opening ---------------------------------------------
    @staticmethod
    def _inspect_db_file(db_path: Path) -> bool:
        """Return True when *db_path* is an existing non-empty regular file."""

        try:
            st = os.stat(db_path)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StateError(f"cannot inspect state database {db_path}: {exc}") from exc
        return stat.S_ISREG(st.st_mode) and st.st_size > 0

    @staticmethod
    def _wal_nonempty(db_path: Path) -> bool:
        wal_path = Path(str(db_path) + "-wal")
        try:
            st = os.stat(wal_path)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StateError(f"cannot inspect state WAL sidecar {wal_path}: {exc}") from exc
        return stat.S_ISREG(st.st_mode) and st.st_size > 0

    @staticmethod
    def _connect_memory() -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            if int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) != 1:
                raise StateError("could not enable SQLite foreign keys on in-memory state")
        except BaseException:
            conn.close()
            raise
        return conn

    @staticmethod
    def _connect_persistent(db_path: Path) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False, timeout=5.0)
        except sqlite3.Error as exc:
            raise StateError(f"cannot open state database {db_path}: {exc}") from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
        except BaseException:
            conn.close()
            raise
        return conn

    @staticmethod
    def _table_names(conn: sqlite3.Connection) -> set[str]:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {str(row[0]) for row in rows}

    @staticmethod
    def _schema_versions(conn: sqlite3.Connection) -> list[int]:
        rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        versions: list[int] = []
        for row in rows:
            try:
                versions.append(int(row[0]))
            except (TypeError, ValueError) as exc:
                raise StateError(f"schema_migrations contains a non-integer version: {row[0]!r}") from exc
        return versions

    def _validate_schema(self, conn: sqlite3.Connection, db_path: Path | None) -> None:
        tables = self._table_names(conn)
        if "schema_migrations" not in tables:
            raise StateError(f"not a ytm-sync state database (missing schema_migrations): {db_path}")
        versions = self._schema_versions(conn)
        if not versions:
            raise StateError(f"state database has no recorded schema version: {db_path}")
        current = max(versions)
        if current > SCHEMA_VERSION:
            raise StateError(
                f"state database schema version {current} is newer than supported version "
                f"{SCHEMA_VERSION}: {db_path}"
            )
        if current < SCHEMA_VERSION:
            raise StateError(
                f"state database schema version {current} is older than supported version "
                f"{SCHEMA_VERSION}: {db_path}"
            )
        missing = sorted(_REQUIRED_TABLES - tables)
        if missing:
            raise StateError(f"state database is missing required tables {missing}: {db_path}")

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        applied_at = to_iso(self._now(None))
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version INTEGER PRIMARY KEY NOT NULL, applied_at TEXT NOT NULL)"
            )
            applied = {int(row[0]) for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
            for version, script in _MIGRATIONS:
                if version in applied:
                    continue
                for statement in script.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)", (version, applied_at)
                )
                applied.add(version)
            conn.execute("COMMIT")
        except BaseException:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def _open(self) -> None:
        active_path = state_db_path(self.root, self.state_dir)
        cold_path = state_db_path(self.root, None)
        mirror = self.state_dir is not None and active_path != cold_path
        if self.read_only:
            # Read-only uses the active DB when present, otherwise the
            # in-library cold copy (without bootstrapping/writing anything).
            source_path = active_path
            exists = self._inspect_db_file(source_path)
            if not exists and mirror and self._inspect_db_file(cold_path):
                source_path = cold_path
                exists = True
                logger.info(
                    "State read-only: active DB missing at %s; reading cold copy %s (in-memory snapshot, nothing written)",
                    active_path,
                    cold_path,
                )
            elif exists:
                logger.debug("State read-only: snapshotting %s", source_path)
            else:
                if mirror:
                    logger.debug(
                        "State read-only: no existing state at %s or %s; using a new in-memory preview",
                        active_path,
                        cold_path,
                    )
                else:
                    logger.debug(
                        "State read-only: no existing state at %s; using a new in-memory preview",
                        active_path,
                    )
            wal_nonempty = self._wal_nonempty(source_path) if exists else False
            self._open_readonly(source_path, exists, wal_nonempty)
            return
        if mirror:
            # Fresh host state / moved library: seed the working DB from the
            # cold copy inside the library before opening it read-write.
            bootstrapped = bootstrap_active_from_cold(self.root, self.state_dir)
            if bootstrapped is not None:
                logger.info(
                    "State: bootstrapped active DB from cold copy %s -> %s",
                    cold_path,
                    bootstrapped,
                )
            elif self._inspect_db_file(active_path):
                logger.debug("State: opening existing active DB %s", active_path)
        self._open_readwrite(active_path, self._inspect_db_file(active_path))

    def _open_readonly(self, db_path: Path, db_exists_nonempty: bool, wal_nonempty: bool) -> None:
        if wal_nonempty:
            wal_path = Path(str(db_path) + "-wal")
            raise StateError(
                f"cannot open state database read-only: non-empty WAL sidecar exists at {wal_path}; "
                "run a normal sync once to checkpoint it, or do not run read-only against a live writer"
            )
        self.in_memory = True
        if not db_exists_nonempty:
            self._db_path = None
            self.is_new = True
            conn = self._connect_memory()
            try:
                self._apply_migrations(conn)
            except BaseException:
                conn.close()
                raise
            self._conn = conn
            return

        self._db_path = db_path
        self.is_new = False
        self._conn = self._snapshot_to_memory(db_path)

    def _snapshot_to_memory(self, db_path: Path) -> sqlite3.Connection:
        """Copy the on-disk database into a fresh in-memory connection.

        The source is opened strictly ``mode=ro&immutable=1`` and is closed
        before this method returns; no PRAGMA that writes and no writable
        disk connection is ever used.
        """

        try:
            uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
        except (OSError, ValueError) as exc:
            raise StateError(f"cannot build read-only URI for state database {db_path}: {exc}") from exc
        source: sqlite3.Connection | None = None
        memory: sqlite3.Connection | None = None
        try:
            source = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
            source.execute("PRAGMA query_only=ON")
            memory = self._connect_memory()
            source.backup(memory)
        except sqlite3.Error as exc:
            if memory is not None:
                try:
                    memory.close()
                except sqlite3.Error:
                    pass
            raise StateError(f"cannot snapshot state database {db_path} read-only: {exc}") from exc
        finally:
            if source is not None:
                try:
                    source.close()
                except sqlite3.Error:
                    pass
        assert memory is not None
        try:
            self._prepare_snapshot(memory, db_path)
        except BaseException:
            try:
                memory.close()
            except sqlite3.Error:
                pass
            raise
        return memory

    def _prepare_snapshot(self, conn: sqlite3.Connection, db_path: Path) -> None:
        """Validate a read-only snapshot, upgrading old schemas in memory only.

        The source connection is already closed and *conn* is the private
        in-memory copy, so applying missing migrations here never touches the
        on-disk database: a v1 database is snapshotted, migrated to v2 inside
        :memory:, and used for simulation; disk bytes and sidecars stay
        untouched.  Newer-than-supported versions and non-ytm-sync/corrupt
        databases still fail closed with :class:`StateError`.
        """

        try:
            tables = self._table_names(conn)
            if "schema_migrations" not in tables:
                raise StateError(f"not a ytm-sync state database (missing schema_migrations): {db_path}")
            versions = self._schema_versions(conn)
            if not versions:
                raise StateError(f"state database has no recorded schema version: {db_path}")
            current = max(versions)
            if current > SCHEMA_VERSION:
                raise StateError(
                    f"state database schema version {current} is newer than supported version "
                    f"{SCHEMA_VERSION}: {db_path}"
                )
            if current < SCHEMA_VERSION:
                # Older snapshot: apply only the missing migrations to the
                # in-memory working copy, then validate the upgraded schema.
                self._apply_migrations(conn)
            self._validate_schema(conn, db_path)
        except sqlite3.Error as exc:
            raise StateError(
                f"cannot upgrade state snapshot {db_path} to schema version {SCHEMA_VERSION}: {exc}"
            ) from exc

    def _open_readwrite(self, db_path: Path, db_exists_nonempty: bool) -> None:
        self.in_memory = False
        self._db_path = db_path
        step = "create state directory"
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StateError(f"cannot create state directory {db_path.parent}: {exc}") from exc
        conn = self._connect_persistent(db_path)
        try:
            step = "enable WAL journal mode"
            conn.execute("PRAGMA busy_timeout=5000")
            mode_row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row is not None else ""
            if mode != "wal":
                raise StateError(f"could not enable WAL journal mode for {db_path} (got {mode!r})")
            step = "enable foreign keys"
            conn.execute("PRAGMA foreign_keys=ON")
            if int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) != 1:
                raise StateError(f"could not enable SQLite foreign keys for {db_path}")
            step = "inspect schema"
            tables = self._table_names(conn)
            if "schema_migrations" not in tables:
                if tables:
                    raise StateError(
                        f"not a ytm-sync state database (unexpected tables {sorted(tables)}): {db_path}"
                    )
                step = "initialize schema"
                self._apply_migrations(conn)
                self.is_new = True
            else:
                step = "validate schema"
                versions = self._schema_versions(conn)
                if not versions:
                    raise StateError(f"state database has no recorded schema version: {db_path}")
                current = max(versions)
                if current > SCHEMA_VERSION:
                    raise StateError(
                        f"state database schema version {current} is newer than supported version "
                        f"{SCHEMA_VERSION}: {db_path}"
                    )
                if current < SCHEMA_VERSION:
                    self._apply_migrations(conn)
                self._validate_schema(conn, db_path)
                self.is_new = False
        except StateError:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise
        except sqlite3.Error as exc:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            message = f"cannot initialise state database {db_path} while trying to {step}: {exc}"
            locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
            if locked:
                message += (
                    ". The database or its -wal/-shm sidecars are held by another connection, "
                    "or this filesystem does not support SQLite WAL/shared-memory locking "
                    "(common on SMB/NFS, mergerfs/FUSE or some bind/overlay mounts). "
                    "First make sure no other ytm-sync sync/control/requeue process is running. "
                    "If it still fails, set YTM_SYNC_STATE_DIR to a directory on a local "
                    "filesystem (the Compose deployment uses a named volume at "
                    "/var/lib/ytm-sync) so state.sqlite3 and locks live outside the library mount, "
                    "then retry."
                )
            raise StateError(message) from exc
        except BaseException:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise
        self._conn = conn

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        """Close the store; read-write stores checkpoint the WAL first."""

        with self._lock:
            conn = self._conn
            self._conn = None
            self._closed = True
            if conn is None:
                return
            try:
                if not self.in_memory and not self.read_only:
                    try:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except sqlite3.Error:
                        pass
            finally:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "StateStore":
        if self._conn is None or self._closed:
            raise StateError("state store is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._ensure_writable()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def _fetch_item_row(self, conn: sqlite3.Connection, video_id: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM library_items WHERE library_id = ? AND video_id = ?", (self.library_id, video_id)
        ).fetchone()

    def _fetch_item(self, conn: sqlite3.Connection, video_id: str) -> LibraryItem:
        row = self._fetch_item_row(conn, video_id)
        if row is None:  # pragma: no cover - internal invariant
            raise StateError(f"library item {video_id!r} disappeared during a transaction")
        return _item_from_row(row)

    # -- meta ----------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        if not isinstance(key, str):
            raise TypeError("meta key must be a string")
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str, *, now: datetime | None = None) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("meta key must be a non-empty string")
        if not isinstance(value, str):
            raise TypeError("meta value must be a string")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO meta (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, now_iso),
            )

    # -- reads ---------------------------------------------------------
    def get_item(self, video_id: str) -> LibraryItem | None:
        vid = _require_video_id(video_id)
        with self._lock:
            conn = self._require_conn()
            row = self._fetch_item_row(conn, vid)
            return None if row is None else _item_from_row(row)

    def list_items(self) -> list[LibraryItem]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM library_items WHERE library_id = ? ORDER BY video_id ASC", (self.library_id,)
            ).fetchall()
            return [_item_from_row(row) for row in rows]

    def get_local_file(self, video_id: str) -> LocalFile | None:
        vid = _require_video_id(video_id)
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM local_files WHERE library_id = ? AND video_id = ?", (self.library_id, vid)
            ).fetchone()
            return None if row is None else _local_file_from_row(row)

    def get_local_file_by_path(self, relative_path: str) -> LocalFile | None:
        """Look up a local file by relative path.

        Valid paths are normalised to canonical POSIX before lookup; unsafe
        or empty input simply has no row and returns None (writes still
        reject such paths loudly).
        """

        try:
            rel = normalize_relative_path(relative_path)
        except (ValueError, TypeError):
            return None
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM local_files WHERE library_id = ? AND relative_path = ?", (self.library_id, rel)
            ).fetchone()
            return None if row is None else _local_file_from_row(row)

    def list_local_files(self) -> list[LocalFile]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM local_files WHERE library_id = ? ORDER BY video_id ASC", (self.library_id,)
            ).fetchall()
            return [_local_file_from_row(row) for row in rows]

    def get_tombstone(self, video_id: str) -> Tombstone | None:
        vid = _require_video_id(video_id)
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM tombstones WHERE library_id = ? AND video_id = ?", (self.library_id, vid)
            ).fetchone()
            return None if row is None else _tombstone_from_row(row)

    def list_tombstones(self) -> list[Tombstone]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM tombstones WHERE library_id = ? ORDER BY video_id ASC", (self.library_id,)
            ).fetchall()
            return [_tombstone_from_row(row) for row in rows]

    # -- local file validation -----------------------------------------
    def _prepare_local_file(self, video_id: str, local_file: LocalFile) -> dict[str, Any]:
        if not isinstance(local_file, LocalFile):
            raise TypeError("local_file must be a LocalFile instance")
        vid = _require_video_id(video_id)
        if local_file.video_id != vid:
            raise ValueError(
                f"local_file.video_id ({local_file.video_id!r}) does not match video_id ({vid!r})"
            )
        if local_file.library_id != self.library_id:
            raise ValueError(
                f"local_file.library_id ({local_file.library_id!r}) does not match store library "
                f"({self.library_id!r})"
            )
        rel = normalize_relative_path(local_file.relative_path)
        fmt = local_file.format if local_file.format not in (None, "") else "opus"
        if not isinstance(fmt, str):
            raise TypeError("local_file.format must be a string")
        size = local_file.size_bytes
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int):
                raise TypeError("local_file.size_bytes must be an int or None")
            if size < 0:
                raise ValueError("local_file.size_bytes must be >= 0")
        mtime = local_file.mtime_ns
        if mtime is not None and (isinstance(mtime, bool) or not isinstance(mtime, int)):
            raise TypeError("local_file.mtime_ns must be an int or None")
        artwork_source = local_file.artwork_source
        if artwork_source is not None and not isinstance(artwork_source, str):
            raise TypeError("local_file.artwork_source must be a string or None")
        return {
            "relative_path": rel,
            "format": fmt,
            "size_bytes": size,
            "mtime_ns": mtime,
            "tagged_at": _optional_datetime_to_iso(local_file.tagged_at, "local_file.tagged_at"),
            "artwork_embedded": 1 if local_file.artwork_embedded else 0,
            "artwork_source": artwork_source,
            "published_at": _optional_datetime_to_iso(local_file.published_at, "local_file.published_at"),
        }

    def _upsert_local_file(self, conn: sqlite3.Connection, video_id: str, fields: Mapping[str, Any]) -> None:
        conn.execute(
            "INSERT INTO local_files (library_id, video_id, relative_path, format, size_bytes, mtime_ns, "
            "tagged_at, artwork_embedded, artwork_source, published_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(library_id, video_id) DO UPDATE SET "
            "relative_path = excluded.relative_path, format = excluded.format, "
            "size_bytes = excluded.size_bytes, mtime_ns = excluded.mtime_ns, tagged_at = excluded.tagged_at, "
            "artwork_embedded = excluded.artwork_embedded, artwork_source = excluded.artwork_source, "
            "published_at = excluded.published_at",
            (
                self.library_id,
                video_id,
                fields["relative_path"],
                fields["format"],
                fields["size_bytes"],
                fields["mtime_ns"],
                fields["tagged_at"],
                fields["artwork_embedded"],
                fields["artwork_source"],
                fields["published_at"],
            ),
        )

    # -- transitions ---------------------------------------------------
    def record_ready(
        self,
        video_id: str,
        local_file: LocalFile,
        *,
        now: datetime | None = None,
        delete_journal: bool = True,
    ) -> LibraryItem:
        """Atomically mark *video_id* READY with its authoritative local file.

        Creates the item if absent, preserving ``created_at`` on updates.
        Clears all failure/availability fields (``attempt_count=0``, nulls).
        ``state_changed_at`` changes only when the state was not already
        READY.  ``local_files`` is upserted; a path already owned by another
        video raises :class:`sqlite3.IntegrityError` and rolls everything
        back.  With ``delete_journal=True`` the publish journal row for this
        video is removed in the same transaction.  Refuses a TOMBSTONED item
        with :class:`StateError`.
        """

        vid = _require_video_id(video_id)
        fields = self._prepare_local_file(vid, local_file)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, 0, NULL, NULL, NULL, ?, ?, ?)",
                    (self.library_id, vid, _READY, now_iso, now_iso, now_iso),
                )
            elif existing["state"] == _TOMBSTONED:
                raise StateError(
                    f"cannot mark tombstoned item {vid!r} as ready; clear the tombstone explicitly first"
                )
            else:
                state_changed_at = now_iso if existing["state"] != _READY else existing["state_changed_at"]
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = NULL, retry_category = NULL, "
                    "last_error = NULL, attempt_count = 0, next_retry_at = NULL, unavailable_at = NULL, "
                    "unavailable_checked_at = NULL, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (_READY, state_changed_at, now_iso, self.library_id, vid),
                )
            self._upsert_local_file(conn, vid, fields)
            if delete_journal:
                conn.execute("DELETE FROM publish_journal WHERE video_id = ?", (vid,))
            return self._fetch_item(conn, vid)

    def record_missing(self, video_id: str, *, now: datetime | None = None) -> LibraryItem | None:
        """Transition ``READY -> MISSING`` only; keep the local_files row.

        Returns ``None`` when no item exists.  For any non-READY state this
        is a true no-op returning the unchanged item (tombstones, ``missing``,
        ``legacy``, ``unavailable`` and failure states are never modified and
        their timestamps are not bumped).
        """

        vid = _require_video_id(video_id)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                return None
            if existing["state"] != _READY:
                return _item_from_row(existing)
            conn.execute(
                "UPDATE library_items SET state = ?, state_changed_at = ?, updated_at = ? "
                "WHERE library_id = ? AND video_id = ?",
                (_MISSING, now_iso, now_iso, self.library_id, vid),
            )
            return self._fetch_item(conn, vid)

    def record_unavailable(
        self,
        video_id: str,
        *,
        reason: str,
        message: str = "",
        now: datetime | None = None,
    ) -> LibraryItem:
        """Record a permanently unavailable video.

        Creates the item when absent.  Keeps any existing ``local_files``
        row untouched (so a frozen path can be repaired if availability
        returns).  ``unavailable_at`` is set when the item first enters
        UNAVAILABLE and preserved on re-records while already UNAVAILABLE;
        ``unavailable_checked_at`` is always refreshed to ``now``.
        ``state_changed_at`` changes only when the state changes.  Refuses a
        TOMBSTONED item with :class:`StateError`.
        """

        vid = _require_video_id(video_id)
        if not isinstance(reason, str):
            raise TypeError("reason must be a string")
        last_error = _error_text(message)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, NULL, ?, 0, NULL, ?, ?, ?, ?, ?)",
                    (self.library_id, vid, _UNAVAILABLE, reason, last_error, now_iso, now_iso, now_iso, now_iso, now_iso),
                )
            elif existing["state"] == _TOMBSTONED:
                raise StateError(
                    f"cannot change tombstoned item {vid!r} to unavailable; the tombstone is durable until explicitly cleared"
                )
            else:
                already = existing["state"] == _UNAVAILABLE
                unavailable_at = existing["unavailable_at"] if already and existing["unavailable_at"] is not None else now_iso
                state_changed_at = existing["state_changed_at"] if already else now_iso
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = ?, retry_category = NULL, "
                    "last_error = ?, attempt_count = 0, next_retry_at = NULL, unavailable_at = ?, "
                    "unavailable_checked_at = ?, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (
                        _UNAVAILABLE,
                        reason,
                        last_error,
                        unavailable_at,
                        now_iso,
                        state_changed_at,
                        now_iso,
                        self.library_id,
                        vid,
                    ),
                )
            return self._fetch_item(conn, vid)

    def record_retryable_failure(
        self,
        video_id: str,
        *,
        category: str,
        message: str,
        attempt_count: int,
        next_retry_at: datetime,
        now: datetime | None = None,
    ) -> LibraryItem:
        """Record a transient/external failure with retry bookkeeping.

        Clears availability fields, keeps any ``local_files`` row untouched
        and updates ``state_changed_at`` only when the state was not already
        ``retryable_failure``.  Refuses a TOMBSTONED item with
        :class:`StateError`.
        """

        vid = _require_video_id(video_id)
        if not isinstance(category, str):
            raise TypeError("category must be a string")
        if not category.strip():
            raise ValueError("category must be a non-empty string")
        last_error = _error_text(message)
        if isinstance(attempt_count, bool) or not isinstance(attempt_count, int):
            raise TypeError("attempt_count must be an integer")
        if attempt_count < 0:
            raise ValueError("attempt_count must be >= 0")
        next_retry_iso = _datetime_to_iso(next_retry_at, "next_retry_at")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)",
                    (
                        self.library_id,
                        vid,
                        _RETRYABLE,
                        category,
                        last_error,
                        attempt_count,
                        next_retry_iso,
                        now_iso,
                        now_iso,
                        now_iso,
                    ),
                )
            elif existing["state"] == _TOMBSTONED:
                raise StateError(
                    f"cannot change tombstoned item {vid!r} to retryable_failure; the tombstone is durable until explicitly cleared"
                )
            else:
                state_changed_at = now_iso if existing["state"] != _RETRYABLE else existing["state_changed_at"]
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = NULL, retry_category = ?, "
                    "last_error = ?, attempt_count = ?, next_retry_at = ?, unavailable_at = NULL, "
                    "unavailable_checked_at = NULL, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (
                        _RETRYABLE,
                        category,
                        last_error,
                        attempt_count,
                        next_retry_iso,
                        state_changed_at,
                        now_iso,
                        self.library_id,
                        vid,
                    ),
                )
            return self._fetch_item(conn, vid)

    def record_local_failure(self, video_id: str, *, message: str, now: datetime | None = None) -> LibraryItem:
        """Record a local failure (disk/tagging/publish); skipped until requeue.

        Clears retry/availability fields and resets ``attempt_count`` to 0.
        Updates ``state_changed_at`` only when the state was not already
        ``local_failure``.  Refuses a TOMBSTONED item with :class:`StateError`.
        """

        vid = _require_video_id(video_id)
        last_error = _error_text(message)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, NULL, NULL, ?, 0, NULL, NULL, NULL, ?, ?, ?)",
                    (self.library_id, vid, _LOCAL_FAILURE, last_error, now_iso, now_iso, now_iso),
                )
            elif existing["state"] == _TOMBSTONED:
                raise StateError(
                    f"cannot change tombstoned item {vid!r} to local_failure; the tombstone is durable until explicitly cleared"
                )
            else:
                state_changed_at = now_iso if existing["state"] != _LOCAL_FAILURE else existing["state_changed_at"]
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = NULL, retry_category = NULL, "
                    "last_error = ?, attempt_count = 0, next_retry_at = NULL, unavailable_at = NULL, "
                    "unavailable_checked_at = NULL, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (_LOCAL_FAILURE, last_error, state_changed_at, now_iso, self.library_id, vid),
                )
            return self._fetch_item(conn, vid)

    def record_tombstone(
        self,
        video_id: str,
        *,
        relative_path: str | None,
        reason: str,
        now: datetime | None = None,
    ) -> LibraryItem:
        """Atomically tombstone an item, write its tombstone and drop the local file.

        Creates the item in TOMBSTONED state when absent (so a deletion
        intent sticks even for a not-yet-downloaded track).  ``relative_path``
        is optional: when omitted, the path from an existing ``local_files``
        row is captured before that row is deleted.  Clears failure and
        availability fields.  Idempotent for an already TOMBSTONED item:
        keeps the original ``tombstoned_at`` and ``state_changed_at``, never
        overwrites a tombstone with ready/legacy, and ensures any stray
        local_files row is removed.  Refuses nothing except unusable
        arguments; in particular an existing READY/MISSING/UNAVAILABLE item
        transitions to TOMBSTONED.
        """

        vid = _require_video_id(video_id)
        rel: str | None
        if relative_path is None:
            rel = None
        else:
            rel = normalize_relative_path(relative_path)
        if reason is None:
            reason_text = "navidrome_delete"
        elif isinstance(reason, str):
            reason_text = reason if reason else "navidrome_delete"
        else:
            raise TypeError("reason must be a string")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            old_tombstone = conn.execute(
                "SELECT * FROM tombstones WHERE library_id = ? AND video_id = ?", (self.library_id, vid)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, 0, NULL, NULL, NULL, ?, ?, ?)",
                    (self.library_id, vid, _TOMBSTONED, now_iso, now_iso, now_iso),
                )
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (self.library_id, vid, rel, now_iso, reason_text),
                )
            elif existing["state"] == _TOMBSTONED:
                if old_tombstone is None:
                    conn.execute(
                        "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (self.library_id, vid, rel, now_iso, reason_text),
                    )
                else:
                    kept_rel = rel if rel is not None else old_tombstone["relative_path"]
                    conn.execute(
                        "UPDATE tombstones SET relative_path = ?, reason = ? WHERE library_id = ? AND video_id = ?",
                        (kept_rel, reason_text, self.library_id, vid),
                    )
                conn.execute(
                    "UPDATE library_items SET unavailable_reason = NULL, retry_category = NULL, last_error = NULL, "
                    "attempt_count = 0, next_retry_at = NULL, unavailable_at = NULL, unavailable_checked_at = NULL, "
                    "updated_at = ? WHERE library_id = ? AND video_id = ?",
                    (now_iso, self.library_id, vid),
                )
                conn.execute("DELETE FROM local_files WHERE library_id = ? AND video_id = ?", (self.library_id, vid))
            else:
                if rel is None:
                    local_row = conn.execute(
                        "SELECT relative_path FROM local_files WHERE library_id = ? AND video_id = ?",
                        (self.library_id, vid),
                    ).fetchone()
                    if local_row is not None:
                        rel = local_row["relative_path"]
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = NULL, retry_category = NULL, "
                    "last_error = NULL, attempt_count = 0, next_retry_at = NULL, unavailable_at = NULL, "
                    "unavailable_checked_at = NULL, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (_TOMBSTONED, now_iso, now_iso, self.library_id, vid),
                )
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(library_id, video_id) DO UPDATE SET "
                    "relative_path = excluded.relative_path, tombstoned_at = excluded.tombstoned_at, "
                    "reason = excluded.reason",
                    (self.library_id, vid, rel, now_iso, reason_text),
                )
                conn.execute("DELETE FROM local_files WHERE library_id = ? AND video_id = ?", (self.library_id, vid))
            return self._fetch_item(conn, vid)

    def delete_item(self, video_id: str) -> None:
        """Delete an item row; FK cascades remove its local file and tombstone.

        Idempotent.  The standalone publish journal is not touched (a
        journal entry may legitimately precede item creation); use
        :meth:`requeue_item` for an explicit state reset.
        """

        vid = _require_video_id(video_id)
        with self._transaction() as conn:
            conn.execute("DELETE FROM library_items WHERE library_id = ? AND video_id = ?", (self.library_id, vid))

    def requeue_item(self, video_id: str, *, now: datetime | None = None) -> bool:
        """Explicitly clear a tombstone/unavailable/failure state.

        Deletes the item row (FK cascade clears local_files and tombstones)
        and any publish journal entry, so the next plan treats the video as
        new.  READY and MISSING items are refused with :class:`StateError`
        to avoid silently discarding an authoritative local path; use
        :meth:`delete_item` for an explicit item deletion.  Returns True
        when a row was removed, False when the item did not exist.
        """

        vid = _require_video_id(video_id)
        self._now(now)  # validate an explicitly supplied clock value
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                return False
            state = existing["state"]
            if state in (_READY, _MISSING):
                raise StateError(
                    f"refusing to requeue item {vid!r} in state {state!r}; it has an authoritative local file "
                    "(use delete_item to explicitly remove it)"
                )
            conn.execute("DELETE FROM library_items WHERE library_id = ? AND video_id = ?", (self.library_id, vid))
            conn.execute("DELETE FROM publish_journal WHERE video_id = ?", (vid,))
            return True

    def record_legacy(self, video_id: str, *, now: datetime | None = None) -> LibraryItem:
        """Ensure a bare legacy ID exists as a LEGACY item without a local file.

        New item: created with state LEGACY, no ``local_files`` row and
        cleared failure fields.  Existing LEGACY: returned unchanged
        (idempotent, no timestamp bump).  Any existing other state
        (TOMBSTONED, READY, MISSING, UNAVAILABLE, failure states) is left
        completely untouched and returned as-is: legacy import never
        overrides durable/authoritative state and tombstones can never
        transition back to legacy through this path.
        """

        vid = _require_video_id(video_id)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is not None:
                return _item_from_row(existing)
            conn.execute(
                "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, retry_category, "
                "last_error, attempt_count, next_retry_at, unavailable_at, unavailable_checked_at, "
                "state_changed_at, created_at, updated_at) VALUES (?, ?, ?, NULL, NULL, NULL, 0, NULL, NULL, NULL, ?, ?, ?)",
                (self.library_id, vid, _LEGACY, now_iso, now_iso, now_iso),
            )
            return self._fetch_item(conn, vid)

    def record_missing_file(
        self,
        video_id: str,
        local_file: LocalFile,
        *,
        now: datetime | None = None,
    ) -> LibraryItem:
        """Atomically record an item as MISSING with its frozen local_files row.

        Helper for legacy migration of a path whose file is absent on disk:
        creates the item + ``local_files`` row in one transaction, or moves
        an existing non-tombstoned item to MISSING while retaining/replacing
        its local file row.  ``state_changed_at`` changes only when the
        state was not already MISSING.  Refuses a TOMBSTONED item with
        :class:`StateError` (tombstones never gain a local file).
        """

        vid = _require_video_id(video_id)
        fields = self._prepare_local_file(vid, local_file)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = self._fetch_item_row(conn, vid)
            if existing is None:
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, unavailable_reason, "
                    "retry_category, last_error, attempt_count, next_retry_at, unavailable_at, "
                    "unavailable_checked_at, state_changed_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, 0, NULL, NULL, NULL, ?, ?, ?)",
                    (self.library_id, vid, _MISSING, now_iso, now_iso, now_iso),
                )
            elif existing["state"] == _TOMBSTONED:
                raise StateError(
                    f"cannot record a local file for tombstoned item {vid!r}; tombstones never gain a local file"
                )
            else:
                state_changed_at = now_iso if existing["state"] != _MISSING else existing["state_changed_at"]
                conn.execute(
                    "UPDATE library_items SET state = ?, unavailable_reason = NULL, retry_category = NULL, "
                    "last_error = NULL, attempt_count = 0, next_retry_at = NULL, unavailable_at = NULL, "
                    "unavailable_checked_at = NULL, state_changed_at = ?, updated_at = ? "
                    "WHERE library_id = ? AND video_id = ?",
                    (_MISSING, state_changed_at, now_iso, self.library_id, vid),
                )
            self._upsert_local_file(conn, vid, fields)
            return self._fetch_item(conn, vid)

    # -- sources -------------------------------------------------------
    def upsert_source(
        self,
        *,
        kind: SourceKind | str,
        youtube_id: str,
        url: str,
        title: str,
        origin: str = "urls_txt",
        active: bool = True,
        config: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        refreshed: bool = True,
    ) -> SourceRecord:
        """Insert or update a source identified by ``(kind, youtube_id)``.

        Always refreshes ``url``/``origin``/``active``/``updated_at``.
        ``title`` overwrites the stored title when non-empty; an empty
        incoming title preserves an existing known title.  ``config=None``
        preserves existing config on update and stores ``{}`` for a new
        row; pass ``config={}`` to explicitly clear.  ``refreshed=True``
        (default) sets ``last_refreshed_at=now`` and clears ``last_error``;
        ``refreshed=False`` preserves both.
        """

        kind_value = _coerce_source_kind(kind)
        yt_id = _require_text(youtube_id, "youtube_id")
        url_text = _require_text(url, "url")
        if title is None:
            title_text = ""
        elif isinstance(title, str):
            title_text = title
        else:
            raise TypeError("title must be a string")
        if origin is None:
            origin_text = "urls_txt"
        elif isinstance(origin, str):
            origin_text = origin
        else:
            raise TypeError("origin must be a string")
        active_flag = 1 if bool(active) else 0
        config_json_new = None if config is None else _encode_json(config, "config")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM sources WHERE library_id = ? AND kind = ? AND youtube_id = ?",
                (self.library_id, kind_value, yt_id),
            ).fetchone()
            if existing is None:
                config_json = config_json_new if config_json_new is not None else "{}"
                last_refreshed = now_iso if refreshed else None
                cursor = conn.execute(
                    "INSERT INTO sources (library_id, kind, youtube_id, url, title, origin, active, config_json, "
                    "created_at, updated_at, last_refreshed_at, last_error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        self.library_id,
                        kind_value,
                        yt_id,
                        url_text,
                        title_text,
                        origin_text,
                        active_flag,
                        config_json,
                        now_iso,
                        now_iso,
                        last_refreshed,
                    ),
                )
                source_id = int(cursor.lastrowid)
            else:
                source_id = int(existing["id"])
                config_json = config_json_new if config_json_new is not None else existing["config_json"]
                merged_title = title_text if title_text != "" else existing["title"]
                last_refreshed = now_iso if refreshed else existing["last_refreshed_at"]
                last_error = None if refreshed else existing["last_error"]
                conn.execute(
                    "UPDATE sources SET url = ?, title = ?, origin = ?, active = ?, config_json = ?, "
                    "updated_at = ?, last_refreshed_at = ?, last_error = ? WHERE id = ?",
                    (
                        url_text,
                        merged_title,
                        origin_text,
                        active_flag,
                        config_json,
                        now_iso,
                        last_refreshed,
                        last_error,
                        source_id,
                    ),
                )
            row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
            if row is None:  # pragma: no cover - internal invariant
                raise StateError(f"source {source_id} disappeared during upsert")
            return _source_from_row(row)

    def _require_source_row(self, conn: sqlite3.Connection, source_id: int) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM sources WHERE id = ? AND library_id = ?", (source_id, self.library_id)
        ).fetchone()
        if row is None:
            raise StateError(f"source {source_id} not found in library {self.library_id!r}")
        return row

    def replace_source_members(
        self, source_id: int, video_ids: Sequence[str], *, now: datetime | None = None
    ) -> None:
        """Atomically replace a source's ordered snapshot membership.

        Deletes old members and inserts ``video_ids`` with positions
        ``0..n-1`` (order and duplicates preserved).  In the same
        transaction sets ``last_refreshed_at=now``, clears ``last_error``
        and bumps ``updated_at``.  Raises :class:`StateError` for an unknown
        source id; any failure rolls the whole replacement back.
        """

        sid = _require_int_id(source_id, "source_id")
        if isinstance(video_ids, (str, bytes)):
            raise TypeError("video_ids must be a sequence of video IDs, not a string")
        ids = [_require_video_id(video_id) for video_id in list(video_ids)]
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            self._require_source_row(conn, sid)
            conn.execute("DELETE FROM source_members WHERE source_id = ?", (sid,))
            conn.executemany(
                "INSERT INTO source_members (source_id, position, video_id) VALUES (?, ?, ?)",
                [(sid, position, video_id) for position, video_id in enumerate(ids)],
            )
            conn.execute(
                "UPDATE sources SET last_refreshed_at = ?, last_error = NULL, updated_at = ? WHERE id = ?",
                (now_iso, now_iso, sid),
            )

    def set_source_error(self, source_id: int, message: str | None, *, now: datetime | None = None) -> None:
        """Record an inspection/refresh error for a source (does not mark refreshed)."""

        sid = _require_int_id(source_id, "source_id")
        if message is not None and not isinstance(message, str):
            raise TypeError("message must be a string or None")
        error_value = message if message else None
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            self._require_source_row(conn, sid)
            conn.execute(
                "UPDATE sources SET last_error = ?, updated_at = ? WHERE id = ?", (error_value, now_iso, sid)
            )

    def set_source_active(self, source_id: int, active: bool, *, now: datetime | None = None) -> None:
        """Activate/deactivate a source without changing its snapshot or refresh time."""

        sid = _require_int_id(source_id, "source_id")
        active_flag = 1 if bool(active) else 0
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            self._require_source_row(conn, sid)
            conn.execute("UPDATE sources SET active = ?, updated_at = ? WHERE id = ?", (active_flag, now_iso, sid))

    def get_source(self, source_id: int) -> SourceRecord | None:
        sid = _require_int_id(source_id, "source_id")
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM sources WHERE id = ? AND library_id = ?", (sid, self.library_id)
            ).fetchone()
            return None if row is None else _source_from_row(row)

    def find_source_by_url(self, url: str) -> SourceRecord | None:
        if not isinstance(url, str):
            raise TypeError("url must be a string")
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM sources WHERE library_id = ? AND url = ? ORDER BY id ASC LIMIT 1",
                (self.library_id, url),
            ).fetchone()
            return None if row is None else _source_from_row(row)

    def list_sources(self, active_only: bool = False) -> list[SourceRecord]:
        with self._lock:
            conn = self._require_conn()
            if active_only:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE library_id = ? AND active = 1 ORDER BY id ASC", (self.library_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE library_id = ? ORDER BY id ASC", (self.library_id,)
                ).fetchall()
            return [_source_from_row(row) for row in rows]

    def get_source_members(self, source_id: int) -> list[SourceMember]:
        sid = _require_int_id(source_id, "source_id")
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT m.source_id, m.position, m.video_id FROM source_members AS m "
                "JOIN sources AS s ON s.id = m.source_id "
                "WHERE m.source_id = ? AND s.library_id = ? ORDER BY m.position ASC",
                (sid, self.library_id),
            ).fetchall()
            return [_source_member_from_row(row) for row in rows]

    # -- pending control work -----------------------------------------
    def request_sync(self, *, requested_by: str, now: datetime | None = None) -> PendingWork:
        """Durably coalesce a sync request for this root into one pending row.

        A single ``sync_request`` row per library is reused (dedupe key
        :data:`SYNC_REQUEST_DEDUPE_KEY`).  It is set to ``pending`` with
        ``run_id=None``, ``last_error=None`` and payload
        ``{"requested_by": requested_by}``; ``created_at`` is preserved.
        ``attempts`` is reset to 0 only when re-arming a row that was not
        already pending (already-pending coalescing keeps the counter).
        """

        if not isinstance(requested_by, str):
            raise TypeError("requested_by must be a string")
        if not requested_by.strip():
            raise ValueError("requested_by must be a non-empty string")
        now_iso = to_iso(self._now(now))
        payload_json = _encode_json({"requested_by": requested_by})
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM pending_control_work WHERE library_id = ? AND kind = ? AND dedupe_key = ?",
                (self.library_id, WorkKind.SYNC_REQUEST.value, SYNC_REQUEST_DEDUPE_KEY),
            ).fetchone()
            if existing is None:
                cursor = conn.execute(
                    "INSERT INTO pending_control_work (library_id, kind, dedupe_key, payload_json, status, "
                    "attempts, run_id, created_at, updated_at, last_error) VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?, NULL)",
                    (
                        self.library_id,
                        WorkKind.SYNC_REQUEST.value,
                        SYNC_REQUEST_DEDUPE_KEY,
                        payload_json,
                        WorkStatus.PENDING.value,
                        now_iso,
                        now_iso,
                    ),
                )
                work_id = int(cursor.lastrowid)
            else:
                work_id = int(existing["id"])
                was_pending = existing["status"] == WorkStatus.PENDING.value
                attempts = int(existing["attempts"]) if was_pending else 0
                conn.execute(
                    "UPDATE pending_control_work SET payload_json = ?, status = ?, attempts = ?, run_id = NULL, "
                    "last_error = NULL, updated_at = ? WHERE id = ?",
                    (payload_json, WorkStatus.PENDING.value, attempts, now_iso, work_id),
                )
            row = conn.execute("SELECT * FROM pending_control_work WHERE id = ?", (work_id,)).fetchone()
            if row is None:  # pragma: no cover - internal invariant
                raise StateError(f"pending work {work_id} disappeared during request_sync")
            return _pending_from_row(row)

    def consume_pending_sync_requests(self, *, run_id: str, now: datetime | None = None) -> int:
        """Mark all pending sync requests DONE for *run_id*; return the count.

        Each consumed row gets ``status='done'``, ``run_id``,
        ``attempts = attempts + 1`` and ``updated_at=now``; ``created_at``
        is preserved.  Requests arriving while a run is in progress (still
        pending) are therefore consumed by that run's end-of-run call.
        """

        if not isinstance(run_id, str):
            raise TypeError("run_id must be a string")
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            cursor = conn.execute(
                "UPDATE pending_control_work SET status = ?, run_id = ?, attempts = attempts + 1, updated_at = ? "
                "WHERE library_id = ? AND kind = ? AND status = ?",
                (
                    WorkStatus.DONE.value,
                    run_id,
                    now_iso,
                    self.library_id,
                    WorkKind.SYNC_REQUEST.value,
                    WorkStatus.PENDING.value,
                ),
            )
            return int(cursor.rowcount)

    def count_pending_sync_requests(self) -> int:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM pending_control_work WHERE library_id = ? AND kind = ? AND status = ?",
                (self.library_id, WorkKind.SYNC_REQUEST.value, WorkStatus.PENDING.value),
            ).fetchone()
            return int(row["n"]) if row is not None else 0

    def create_pending_work(
        self,
        kind: WorkKind | str,
        dedupe_key: str,
        payload: Mapping[str, Any] | None,
        *,
        status: WorkStatus | str = WorkStatus.PENDING,
        now: datetime | None = None,
    ) -> tuple[PendingWork, bool]:
        """Insert pending work unless ``(kind, dedupe_key)`` already exists.

        Returns ``(row, created)``.  When a row for the same key exists it
        is returned completely unchanged (payload/status/timestamps are not
        touched) and ``created`` is False.  New rows start with
        ``attempts=0`` and ``run_id=None``.
        """

        kind_value = _coerce_work_kind(kind)
        status_value = _coerce_work_status(status)
        key = _require_text(dedupe_key, "dedupe_key")
        payload_json = _encode_json(payload)
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO pending_control_work (library_id, kind, dedupe_key, payload_json, status, attempts, "
                "run_id, created_at, updated_at, last_error) VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?, NULL) "
                "ON CONFLICT(library_id, kind, dedupe_key) DO NOTHING",
                (self.library_id, kind_value, key, payload_json, status_value, now_iso, now_iso),
            )
            created = int(cursor.rowcount) == 1
            row = conn.execute(
                "SELECT * FROM pending_control_work WHERE library_id = ? AND kind = ? AND dedupe_key = ?",
                (self.library_id, kind_value, key),
            ).fetchone()
            if row is None:  # pragma: no cover - internal invariant
                raise StateError(f"pending work {kind_value}/{key!r} disappeared during creation")
            return _pending_from_row(row), created

    def get_pending_work(self, kind: WorkKind | str, dedupe_key: str) -> PendingWork | None:
        kind_value = _coerce_work_kind(kind)
        if not isinstance(dedupe_key, str):
            raise TypeError("dedupe_key must be a string")
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM pending_control_work WHERE library_id = ? AND kind = ? AND dedupe_key = ?",
                (self.library_id, kind_value, dedupe_key),
            ).fetchone()
            return None if row is None else _pending_from_row(row)

    def list_pending_work(self, kind: WorkKind | str | None = None) -> list[PendingWork]:
        with self._lock:
            conn = self._require_conn()
            if kind is None:
                rows = conn.execute(
                    "SELECT * FROM pending_control_work WHERE library_id = ? ORDER BY id ASC", (self.library_id,)
                ).fetchall()
            else:
                kind_value = _coerce_work_kind(kind)
                rows = conn.execute(
                    "SELECT * FROM pending_control_work WHERE library_id = ? AND kind = ? ORDER BY id ASC",
                    (self.library_id, kind_value),
                ).fetchall()
            return [_pending_from_row(row) for row in rows]

    def update_pending_work(
        self,
        work_id: int,
        *,
        now: datetime | None = None,
        payload: Any = UNSET,
        status: Any = UNSET,
        last_error: Any = UNSET,
        bump_attempts: bool = False,
        run_id: Any = UNSET,
    ) -> PendingWork:
        """Update selected fields of a pending-work row; return the fresh row.

        Explicit sentinel semantics (module-level :data:`UNSET`):

        * omitted arguments are left unchanged (SQL column not touched);
        * ``payload=None`` clears the payload to ``{}``; a mapping replaces
          it (JSON-serialised, sorted keys);
        * ``status`` must be a :class:`WorkStatus`/string when provided;
        * ``last_error=None`` clears it to SQL NULL; ``last_error=""`` stores
          the empty string; any other string replaces it;
        * ``run_id=None`` clears it; a string replaces it;
        * ``bump_attempts=True`` increments ``attempts`` by 1;
        * ``updated_at`` is always set to ``now``.

        Raises :class:`StateError` when *work_id* does not exist.
        """

        wid = _require_int_id(work_id, "work_id")
        now_iso = to_iso(self._now(now))
        assignments: list[str] = []
        params: list[Any] = []
        if payload is not UNSET:
            payload_json = _encode_json(None if payload is None else payload)
            assignments.append("payload_json = ?")
            params.append(payload_json)
        if status is not UNSET:
            if status is None:
                raise ValueError("status cannot be None")
            assignments.append("status = ?")
            params.append(_coerce_work_status(status))
        if last_error is not UNSET:
            if last_error is None:
                error_value: str | None = None
            elif isinstance(last_error, str):
                error_value = last_error
            else:
                raise TypeError("last_error must be a string or None")
            assignments.append("last_error = ?")
            params.append(error_value)
        if run_id is not UNSET:
            if run_id is None:
                run_value: str | None = None
            elif isinstance(run_id, str):
                run_value = run_id
            else:
                raise TypeError("run_id must be a string or None")
            assignments.append("run_id = ?")
            params.append(run_value)
        if bump_attempts:
            assignments.append("attempts = attempts + 1")
        assignments.append("updated_at = ?")
        params.append(now_iso)
        with self._transaction() as conn:
            cursor = conn.execute(
                f"UPDATE pending_control_work SET {', '.join(assignments)} WHERE id = ? AND library_id = ?",
                (*params, wid, self.library_id),
            )
            if int(cursor.rowcount) == 0:
                raise StateError(f"pending work {wid} not found in library {self.library_id!r}")
            row = conn.execute("SELECT * FROM pending_control_work WHERE id = ?", (wid,)).fetchone()
            if row is None:  # pragma: no cover - internal invariant
                raise StateError(f"pending work {wid} disappeared during update")
            return _pending_from_row(row)

    def delete_pending_work(self, work_id: int) -> None:
        """Delete a pending-work row by id; idempotent for missing rows."""

        wid = _require_int_id(work_id, "work_id")
        with self._transaction() as conn:
            conn.execute(
                "DELETE FROM pending_control_work WHERE id = ? AND library_id = ?", (wid, self.library_id)
            )

    # -- publish journal ----------------------------------------------
    def record_publish_journal(
        self, video_id: str, relative_path: str, run_id: str, *, now: datetime | None = None
    ) -> None:
        """Write/replace the write-ahead publish journal entry for a video.

        May be recorded before the library item exists (the table is
        standalone, no FK).  A later record for the same video replaces the
        path/run/created_at.
        """

        vid = _require_video_id(video_id)
        rel = normalize_relative_path(relative_path)
        if not isinstance(run_id, str):
            raise TypeError("run_id must be a string")
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        now_iso = to_iso(self._now(now))
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(video_id) DO UPDATE SET relative_path = excluded.relative_path, "
                "run_id = excluded.run_id, created_at = excluded.created_at",
                (vid, rel, run_id, now_iso),
            )

    def get_publish_journal(self, video_id: str) -> PublishJournalEntry | None:
        """Return the journal entry for *video_id*, if any."""

        vid = _require_video_id(video_id)
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT * FROM publish_journal WHERE video_id = ?", (vid,)).fetchone()
            return None if row is None else _journal_from_row(row, self.library_id)

    def list_publish_journal(self) -> list[PublishJournalEntry]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM publish_journal ORDER BY created_at ASC, video_id ASC"
            ).fetchall()
            return [_journal_from_row(row, self.library_id) for row in rows]

    def delete_publish_journal(self, video_id: str) -> None:
        """Delete the journal entry for *video_id*; idempotent."""

        vid = _require_video_id(video_id)
        with self._transaction() as conn:
            conn.execute("DELETE FROM publish_journal WHERE video_id = ?", (vid,))

    # -- ReplayGain ledger (schema v2) ---------------------------------
    def list_replaygain_files(self) -> list[ReplaygainRecord]:
        """Return the ReplayGain ledger for this library ordered by relative_path.

        Independent of ``library_items``/``local_files``: rows may cover
        external or not-yet-published audio files that have no library item.
        """

        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM replaygain_files WHERE library_id = ? ORDER BY relative_path ASC",
                (self.library_id,),
            ).fetchall()
            return [_replaygain_from_row(row) for row in rows]

    def get_replaygain_file(self, relative_path: str) -> ReplaygainRecord | None:
        """Return the ledger row for *relative_path*, or None when absent.

        Valid paths are normalised to canonical POSIX before lookup, so a
        Windows-style input matches the stored row; unsafe/empty/non-string
        input has no row and returns None (writes still reject such paths).
        """

        try:
            rel = normalize_relative_path(relative_path)
        except (ValueError, TypeError):
            return None
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM replaygain_files WHERE library_id = ? AND relative_path = ?",
                (self.library_id, rel),
            ).fetchone()
            return None if row is None else _replaygain_from_row(row)

    def _prepare_replaygain_record(
        self, record: Any, now_iso: str
    ) -> tuple[str, int, int, str, str, str | None]:
        """Validate one upsert and return the canonical column tuple."""

        if not isinstance(record, ReplaygainRecord):
            raise TypeError("upserts must contain ReplaygainRecord instances")
        if record.library_id != self.library_id:
            raise ValueError(
                f"ReplaygainRecord.library_id ({record.library_id!r}) does not match store library "
                f"({self.library_id!r})"
            )
        rel = normalize_relative_path(record.relative_path)
        label = f"ReplaygainRecord({rel!r})"
        size = record.size_bytes
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"{label}.size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"{label}.size_bytes must be >= 0")
        if size > _SQLITE_INT_MAX:
            raise ValueError(f"{label}.size_bytes is too large for a SQLite INTEGER")
        mtime = record.mtime_ns
        if isinstance(mtime, bool) or not isinstance(mtime, int):
            raise TypeError(f"{label}.mtime_ns must be an integer")
        if mtime < 0:
            raise ValueError(f"{label}.mtime_ns must be >= 0")
        if mtime > _SQLITE_INT_MAX:
            raise ValueError(f"{label}.mtime_ns is too large for a SQLite INTEGER")
        raw_status = record.status
        if isinstance(raw_status, ReplaygainStatus):
            status_value = raw_status.value
        elif isinstance(raw_status, str):
            try:
                status_value = ReplaygainStatus(raw_status).value
            except ValueError as exc:
                raise ValueError(
                    f"{label}.status must be 'ok' or 'failed', got {raw_status!r}"
                ) from exc
        else:
            raise TypeError(f"{label}.status must be a ReplaygainStatus or string")
        if record.scanned_at is None:
            scanned_iso = now_iso  # default for upserts: the call's 'now'
        else:
            scanned_iso = _datetime_to_iso(record.scanned_at, f"{label}.scanned_at")
        last_error = record.last_error
        if last_error is not None and not isinstance(last_error, str):
            raise TypeError(f"{label}.last_error must be a string or None")
        if status_value == ReplaygainStatus.OK.value:
            # An 'ok' row is a clean scan; never persist a stale error with it.
            error_value: str | None = None
        else:
            error_value = last_error if last_error else None
        return (rel, size, mtime, status_value, scanned_iso, error_value)

    def update_replaygain_files(
        self,
        upserts: Sequence[ReplaygainRecord] = (),
        *,
        delete_paths: Sequence[str] = (),
        now: datetime | None = None,
    ) -> None:
        """Atomically upsert and prune ReplayGain ledger rows for this library.

        * ``upserts``: sequence of :class:`ReplaygainRecord`.  Relative paths
          are validated and normalised to canonical POSIX; ``status`` must be
          ``ok``/``failed`` (string or :class:`ReplaygainStatus`); ``size_bytes``
          and ``mtime_ns`` must be non-negative integers (``bool`` rejected);
          ``scanned_at`` defaults to the call's ``now`` when the record's
          value is None; an explicit aware datetime is stored as UTC ISO.
          ``status='ok'`` always forces ``last_error`` to NULL; for
          ``'failed'`` an empty error string is stored as NULL.
        * ``delete_paths``: relative paths to remove (validated/normalised);
          deleting a path that has no row is an idempotent no-op.
        * Order: all upserts are applied in sequence, then all deletes.  A
          path that appears in both therefore ends up **deleted**.  Duplicate
          upsert paths are allowed and applied in order, so the **last**
          record for a (normalised) path wins.
        * Persistence: conflict on ``(library_id, relative_path)`` replaces
          every fact column (``size_bytes``, ``mtime_ns``, ``status``,
          ``scanned_at``, ``last_error``).
        * Everything is validated before the transaction starts and all
          writes commit in one ``BEGIN IMMEDIATE`` transaction, so invalid
          input or a mid-batch failure leaves the ledger unchanged.  Works on
          read-only stores (in-memory working copy); never raises
          :class:`~ytm_sync.errors.ReadOnlyViolation`.
        """

        # -- validate inputs (no database writes yet) ------------------
        if upserts is None:
            upsert_items: list[Any] = []
        elif isinstance(upserts, (str, bytes, bytearray)) or isinstance(upserts, MappingABC):
            raise TypeError("upserts must be a sequence of ReplaygainRecord instances")
        else:
            try:
                upsert_items = list(upserts)
            except TypeError as exc:
                raise TypeError("upserts must be a sequence of ReplaygainRecord instances") from exc
        if delete_paths is None:
            raw_deletes: list[Any] = []
        elif isinstance(delete_paths, (str, bytes, bytearray, MappingABC)):
            raise TypeError("delete_paths must be a sequence of relative path strings, not a single string or mapping")
        else:
            try:
                raw_deletes = list(delete_paths)
            except TypeError as exc:
                raise TypeError("delete_paths must be a sequence of relative path strings") from exc
        now_iso = to_iso(self._now(now))
        prepared = [self._prepare_replaygain_record(record, now_iso) for record in upsert_items]
        delete_rel: list[str] = []
        for raw_path in raw_deletes:
            if not isinstance(raw_path, str):
                raise TypeError("delete_paths must contain relative path strings")
            delete_rel.append(normalize_relative_path(raw_path))

        # -- apply atomically ------------------------------------------
        with self._transaction() as conn:
            for rel, size, mtime, status_value, scanned_iso, error_value in prepared:
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, "
                    "status, scanned_at, last_error) VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(library_id, relative_path) DO UPDATE SET "
                    "size_bytes = excluded.size_bytes, mtime_ns = excluded.mtime_ns, "
                    "status = excluded.status, scanned_at = excluded.scanned_at, "
                    "last_error = excluded.last_error",
                    (self.library_id, rel, size, mtime, status_value, scanned_iso, error_value),
                )
            for rel in delete_rel:
                conn.execute(
                    "DELETE FROM replaygain_files WHERE library_id = ? AND relative_path = ?",
                    (self.library_id, rel),
                )

    # -- integrity -----------------------------------------------------
    def _constraint_violations(self, conn: sqlite3.Connection) -> list[str]:
        """Rows that violate the schema CHECK constraints.

        SQLite's ``integrity_check`` verifies btree/index structure but not
        CHECK constraints; if someone injects a bad row with
        ``PRAGMA ignore_check_constraints=ON`` these queries still surface
        it.  Healthy stores return an empty list.
        """

        states = ", ".join(f"'{value}'" for value in _ALL_STATES)
        work_kinds = ", ".join(f"'{value}'" for value in _WORK_KINDS)
        work_statuses = ", ".join(f"'{value}'" for value in _WORK_STATUSES)
        source_kinds = ", ".join(f"'{value}'" for value in _SOURCE_KINDS)
        replaygain_statuses = ", ".join(f"'{value}'" for value in _REPLAYGAIN_STATUSES)
        checks: list[tuple[str, str]] = [
            (
                "library_items.state",
                f"SELECT library_id, video_id, state FROM library_items WHERE state NOT IN ({states})",
            ),
            (
                "library_items.attempt_count",
                "SELECT library_id, video_id, attempt_count FROM library_items WHERE attempt_count < 0",
            ),
            (
                "local_files.size_bytes",
                "SELECT library_id, video_id, size_bytes FROM local_files WHERE size_bytes IS NOT NULL AND size_bytes < 0",
            ),
            (
                "local_files.artwork_embedded",
                "SELECT library_id, video_id, artwork_embedded FROM local_files WHERE artwork_embedded NOT IN (0, 1)",
            ),
            (
                "local_files.relative_path",
                f"SELECT library_id, video_id, relative_path FROM local_files WHERE NOT {_REL_PATH_CHECK}",
            ),
            (
                "tombstones.relative_path",
                f"SELECT library_id, video_id, relative_path FROM tombstones "
                f"WHERE relative_path IS NOT NULL AND NOT {_REL_PATH_CHECK}",
            ),
            (
                "sources.kind",
                f"SELECT id, kind FROM sources WHERE kind NOT IN ({source_kinds})",
            ),
            (
                "sources.active",
                "SELECT id, active FROM sources WHERE active NOT IN (0, 1)",
            ),
            (
                "source_members.position",
                "SELECT source_id, position FROM source_members WHERE position < 0",
            ),
            (
                "pending_control_work.kind",
                f"SELECT id, kind FROM pending_control_work WHERE kind NOT IN ({work_kinds})",
            ),
            (
                "pending_control_work.status",
                f"SELECT id, status FROM pending_control_work WHERE status NOT IN ({work_statuses})",
            ),
            (
                "pending_control_work.attempts",
                "SELECT id, attempts FROM pending_control_work WHERE attempts < 0",
            ),
            (
                "replaygain_files.status",
                f"SELECT library_id, relative_path, status FROM replaygain_files "
                f"WHERE status NOT IN ({replaygain_statuses})",
            ),
            (
                "replaygain_files.size_bytes",
                "SELECT library_id, relative_path, size_bytes FROM replaygain_files WHERE size_bytes < 0",
            ),
            (
                "replaygain_files.mtime_ns",
                "SELECT library_id, relative_path, mtime_ns FROM replaygain_files WHERE mtime_ns < 0",
            ),
            (
                "replaygain_files.relative_path",
                f"SELECT library_id, relative_path, relative_path FROM replaygain_files "
                f"WHERE NOT {_REL_PATH_CHECK}",
            ),
        ]
        issues: list[str] = []
        for label, query in checks:
            try:
                rows = conn.execute(query).fetchall()
            except sqlite3.DatabaseError as exc:
                issues.append(f"constraint check {label} failed: {exc}")
                continue
            for row in rows:
                values = tuple(row[index] for index in range(len(row)))
                issues.append(f"constraint violation {label}: {values!r}")
        return issues

    def integrity_check(self) -> list[str]:
        """Return a list of integrity problems; empty list means healthy.

        Runs ``PRAGMA integrity_check``, ``PRAGMA foreign_key_check`` and
        semantic CHECK-constraint scans.  Works in read-only (in-memory)
        stores too, so read-only runs can audit the snapshotted state.
        """

        with self._lock:
            conn = self._require_conn()
            issues: list[str] = []
            try:
                rows = conn.execute("PRAGMA integrity_check").fetchall()
            except sqlite3.DatabaseError as exc:
                rows = []
                issues.append(f"integrity_check failed: {exc}")
            for row in rows:
                value = row[0]
                if str(value).strip().lower() != "ok":
                    issues.append(f"integrity_check: {value}")
            try:
                fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
            except sqlite3.DatabaseError as exc:
                fk_rows = []
                issues.append(f"foreign_key_check failed: {exc}")
            for row in fk_rows:
                table = row[0] if len(row) > 0 else "?"
                rowid = row[1] if len(row) > 1 else "?"
                parent = row[2] if len(row) > 2 else "?"
                fkid = row[3] if len(row) > 3 else "?"
                issues.append(
                    f"foreign_key_check: table={table} rowid={rowid} parent={parent} fkid={fkid}"
                )
            issues.extend(self._constraint_violations(conn))
            return issues
