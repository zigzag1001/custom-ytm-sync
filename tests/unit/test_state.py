"""Tests for the SQLite StateStore: schema constraints, atomic transitions,
sources, pending work, publish journal, integrity checks and read-only
snapshot/simulation semantics.

All databases live under pytest's temporary directories; no test touches the
network or a real library root.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters import state as state_mod
from ytm_sync.adapters.fs import UnsafePathError
from ytm_sync.adapters.state import (
    LEGACY_IMPORTED_META_KEY,
    SCHEMA_VERSION,
    STATE_DB_FILENAME,
    SYNC_REQUEST_DEDUPE_KEY,
    UNSET,
    StateStore,
)
from ytm_sync.errors import StateError
from ytm_sync.models import (
    ItemState,
    LibraryItem,
    LocalFile,
    PendingWork,
    PublishJournalEntry,
    ReplaygainRecord,
    ReplaygainStatus,
    SourceKind,
    SourceRecord,
    Tombstone,
    WorkKind,
    WorkStatus,
)
from ytm_sync.timeutil import to_iso

T0 = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)


def at(seconds: float = 0.0) -> datetime:
    return T0 + timedelta(seconds=seconds)


def db_path(root: Path) -> Path:
    return root / ".ytm-sync" / STATE_DB_FILENAME


def local(video_id: str, relative_path: str | None = None, **kwargs) -> LocalFile:
    if relative_path is None:
        relative_path = f"Artist/Album/{video_id}.opus"
    return LocalFile(video_id=video_id, relative_path=relative_path, **kwargs)


def raw_conn(path: Path, *, foreign_keys: bool = True, ignore_checks: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
    if ignore_checks:
        conn.execute("PRAGMA ignore_check_constraints=ON")
    return conn


def raw_item(
    conn: sqlite3.Connection,
    video_id: str,
    state: str = "ready",
    *,
    library_id: str = "default",
    attempt_count: int = 0,
    now_iso: str = to_iso(T0),
) -> None:
    conn.execute(
        "INSERT INTO library_items (library_id, video_id, state, attempt_count, state_changed_at, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (library_id, video_id, state, attempt_count, now_iso, now_iso, now_iso),
    )


def raw_local(
    conn: sqlite3.Connection,
    video_id: str,
    relative_path: str,
    *,
    library_id: str = "default",
    size_bytes: int | None = None,
    artwork_embedded: int = 0,
) -> None:
    conn.execute(
        "INSERT INTO local_files (library_id, video_id, relative_path, format, size_bytes, artwork_embedded) "
        "VALUES (?, ?, ?, 'opus', ?, ?)",
        (library_id, video_id, relative_path, size_bytes, artwork_embedded),
    )


def fresh_db(tmp_path: Path, name: str = "root") -> tuple[Path, Path]:
    root = tmp_path / name
    root.mkdir(parents=True)
    with StateStore.open(root, clock=lambda: T0):
        pass
    return root, db_path(root)


def make_v1_db(tmp_path: Path, name: str = "v1root") -> Path:
    """Build an explicit schema-v1 database (migration 1 only) with sample rows.

    This is the on-disk shape a previous release left behind: full v1 schema,
    ``schema_migrations`` containing only version 1, no ``replaygain_files``.
    """

    root = tmp_path / name
    root.mkdir(parents=True)
    control = root / ".ytm-sync"
    control.mkdir()
    path = control / STATE_DB_FILENAME
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY NOT NULL, applied_at TEXT NOT NULL)"
        )
        for statement in state_mod._MIGRATION_1.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?)", (to_iso(T0),))
        # v1 data that must survive the upgrade untouched.
        conn.execute(
            "INSERT INTO meta (key, value, updated_at) VALUES (?, ?, ?)",
            (LEGACY_IMPORTED_META_KEY, to_iso(T0), to_iso(T0)),
        )
        raw_item(conn, "v1", "ready", now_iso=to_iso(T0))
        raw_local(conn, "v1", "Artist/Album/Track.opus", size_bytes=10)
        conn.execute(
            "INSERT INTO sources (library_id, kind, youtube_id, url, title, origin, active, created_at, updated_at) "
            "VALUES ('default','playlist','PL1','https://music.youtube.com/playlist?list=PL1','Road Trip','urls_txt',1,?,?)",
            (to_iso(T0), to_iso(T0)),
        )
        conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (1, 0, 'v1')")
        conn.execute(
            "INSERT INTO pending_control_work (library_id, kind, dedupe_key, payload_json, status, attempts, "
            "created_at, updated_at) VALUES ('default','sync_request',?,'{\"requested_by\":\"spoticheck\"}','pending',0,?,?)",
            (SYNC_REQUEST_DEDUPE_KEY, to_iso(T0), to_iso(T0)),
        )
        conn.execute(
            "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) "
            "VALUES ('inline','Artist/Album/Inline.opus','run-1',?)",
            (to_iso(T0),),
        )
    finally:
        conn.close()
    return root


def db_versions(path: Path) -> list[int]:
    conn = sqlite3.connect(str(path))
    try:
        return [int(row[0]) for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
    finally:
        conn.close()


def db_table_names(path: Path) -> set[str]:
    conn = sqlite3.connect(str(path))
    try:
        return {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        }
    finally:
        conn.close()


def snapshot(root: Path) -> dict[str, object]:
    if not root.exists():
        return {}
    out: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            out[rel] = ("dir",)
        else:
            st = path.stat()
            out[rel] = ("file", path.read_bytes(), st.st_size, st.st_mtime_ns)
    return out


# ===========================================================================
# Opening, layout, lifecycle
# ===========================================================================


class TestOpenReadWrite:
    def test_fresh_store_attributes_pragmas_schema_and_layout(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        store = StateStore.open(root, clock=lambda: T0)
        try:
            assert store.root == root
            assert store.read_only is False
            assert store.in_memory is False
            assert store.writable is True
            assert store.is_new is True
            assert store.library_id == "default"
            assert store.db_path == db_path(root)
            assert db_path(root).is_file()
            assert store.control_dir == root / ".ytm-sync"
            conn = store.connection
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            }
            assert tables == {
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
            versions = conn.execute("SELECT version, applied_at FROM schema_migrations ORDER BY version").fetchall()
            assert [row[0] for row in versions] == [1, 2]
            assert SCHEMA_VERSION == 2
            assert all(row[1] == to_iso(T0) for row in versions)
            # v2 ledger table has an index on (library_id, status).
            indexes = {
                row[1]: [info[2] for info in conn.execute(f"PRAGMA index_info('{row[1]}')").fetchall()]
                for row in conn.execute("PRAGMA index_list('replaygain_files')").fetchall()
            }
            assert indexes.get("idx_replaygain_status") == ["library_id", "status"]
            assert indexes.get("sqlite_autoindex_replaygain_files_1") == ["library_id", "relative_path"]
            # The ledger is intentionally standalone: no FK to library_items/local_files.
            fks = conn.execute("PRAGMA foreign_key_list('replaygain_files')").fetchall()
            assert list(fks) == []
            assert store.integrity_check() == []
        finally:
            store.close()

    def test_constructor_and_open_alias(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore(root, clock=lambda: T0) as via_ctor:
            assert via_ctor.is_new is True
        with StateStore.open(root, clock=lambda: T0) as via_open:
            assert via_open.is_new is False

    def test_reopen_rw_is_not_new_and_keeps_data(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1"), now=T0)
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.is_new is False
            assert store.in_memory is False
            assert store.writable is True
            assert store.get_item("v1").state is ItemState.READY

    def test_closed_store_refuses_operations_and_close_is_idempotent(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        store = StateStore.open(root, clock=lambda: T0)
        store.record_ready("v1", local("v1"), now=T0)
        store.close()
        store.close()
        assert store.closed is True
        assert store.writable is False
        with pytest.raises(StateError):
            store.get_item("v1")
        with pytest.raises(StateError):
            store.set_meta("k", "v")
        with pytest.raises(StateError):
            store.record_ready("v2", local("v2"), now=T0)
        with pytest.raises(StateError):
            store.integrity_check()
        with pytest.raises(StateError):
            store.connection
        with pytest.raises(StateError):
            with store:
                pass

    def test_clock_used_when_now_omitted(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        current = {"now": T0}
        with StateStore.open(root, clock=lambda: current["now"]) as store:
            item = store.record_ready("v1", local("v1"))
            assert item.created_at == T0
            current["now"] = at(10)
            item = store.record_missing("v1")
            assert item.state is ItemState.MISSING
            assert item.state_changed_at == at(10)
            assert item.created_at == T0
            assert store.get_meta("never-set") is None

    def test_now_in_other_timezone_is_normalised_to_utc(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        plus_two = timezone(timedelta(hours=2))
        aware = datetime(2026, 1, 2, 5, 4, 5, 123456, tzinfo=plus_two)
        with StateStore.open(root) as store:
            item = store.record_ready("v1", local("v1"), now=aware)
            assert item.created_at == T0
            assert item.created_at.tzinfo is timezone.utc
            assert item.state_changed_at == T0
            assert item.updated_at == T0
            stored = store.connection.execute(
                "SELECT created_at FROM library_items WHERE video_id='v1'"
            ).fetchone()[0]
            assert stored == "2026-01-02T03:04:05.123456Z"

    def test_naive_now_treated_as_utc(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root) as store:
            item = store.record_ready("v1", local("v1"), now=datetime(2026, 1, 2, 3, 4, 5, 123456))
            assert item.created_at == T0
            assert item.created_at.tzinfo is timezone.utc


# ===========================================================================
# Raw SQLite schema constraints
# ===========================================================================


class TestSchemaConstraints:
    def test_valid_states_accepted_and_invalid_rejected(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            for index, state in enumerate(["ready", "missing", "unavailable", "retryable_failure", "local_failure", "tombstoned", "legacy"]):
                raw_item(conn, f"ok{index}", state)
            with pytest.raises(sqlite3.IntegrityError):
                raw_item(conn, "bad", "bogus")
            with pytest.raises(sqlite3.IntegrityError):
                raw_item(conn, "bad2", "READY")  # case-sensitive values
            with pytest.raises(sqlite3.IntegrityError):
                raw_item(conn, "bad3", "")
        finally:
            conn.close()

    def test_attempt_count_must_be_nonnegative(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "zero", "retryable_failure", attempt_count=0)
            raw_item(conn, "two", "retryable_failure", attempt_count=2)
            with pytest.raises(sqlite3.IntegrityError):
                raw_item(conn, "neg", "retryable_failure", attempt_count=-1)
        finally:
            conn.close()

    def test_primary_keys_and_item_uniqueness(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1", library_id="default")
            with pytest.raises(sqlite3.IntegrityError):
                raw_item(conn, "v1", library_id="default")
            raw_item(conn, "v1", library_id="other")  # scoped per library
            raw_item(conn, "v2", "legacy")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO library_items (library_id, video_id, state, created_at, updated_at) VALUES ('default', 'v2', 'legacy', ?, ?)",
                    (to_iso(T0), to_iso(T0)),
                )
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            "/abs/Track.opus",
            "/abs",
            "../escape.opus",
            "Artist/../../escape.opus",
            "a/..",
            "..",
            ".",
            "C:\\Music\\Track.opus",
            "C:/Music/Track.opus",
            "c:Track.opus",
            "Artist\\Album\\Track.opus",
            "./Artist/Track.opus",
            "Artist/./Track.opus",
            "Artist//Album/Track.opus",
            "Artist/Album/Track.opus/",
            ".ytm-sync\\state.sqlite3",
        ],
    )
    def test_local_files_relative_path_check_rejects_unsafe(self, tmp_path: Path, bad_path: str) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1")
            with pytest.raises(sqlite3.IntegrityError):
                raw_local(conn, "v1", bad_path)
            assert conn.execute("SELECT COUNT(*) FROM local_files").fetchone()[0] == 0
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "good_path",
        [
            "Track.opus",
            "Artist/Album/Artist - Title.opus",
            "...",
            ".hidden/Track.opus",
            "Artist/..hidden/Track.opus",
            "Artist/Album/Track (2).opus",
            "Artist/Album/Track..opus",
        ],
    )
    def test_local_files_valid_paths_accepted(self, tmp_path: Path, good_path: str) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1")
            raw_local(conn, "v1", good_path)
            assert conn.execute("SELECT relative_path FROM local_files WHERE video_id='v1'").fetchone()[0] == good_path
        finally:
            conn.close()

    def test_local_files_duplicate_path_rejected_per_library(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1")
            raw_item(conn, "v2")
            raw_local(conn, "v1", "Artist/Album/Track.opus")
            with pytest.raises(sqlite3.IntegrityError):
                raw_local(conn, "v2", "Artist/Album/Track.opus")
            # Same path in another library is fine.
            raw_item(conn, "v1", library_id="other")
            raw_local(conn, "v1", "Artist/Album/Track.opus", library_id="other")
            assert conn.execute("SELECT COUNT(*) FROM local_files").fetchone()[0] == 2
            # One local file per (library, video).
            with pytest.raises(sqlite3.IntegrityError):
                raw_local(conn, "v1", "Artist/Album/Other.opus")
        finally:
            conn.close()

    def test_local_files_facts_checks_and_nullability(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1")
            raw_item(conn, "v2")
            raw_item(conn, "v3")
            # Explicit nullable facts are allowed to be NULL.
            raw_local(conn, "v1", "A/one.opus", size_bytes=None)
            raw_local(conn, "v2", "A/two.opus", size_bytes=0)
            assert conn.execute("SELECT size_bytes FROM local_files WHERE video_id='v1'").fetchone()[0] is None
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO local_files (library_id, video_id, relative_path, format, size_bytes) VALUES ('default','v2','A/neg.opus','opus',-1)"
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO local_files (library_id, video_id, relative_path, format, artwork_embedded) VALUES ('default','v3','A/art.opus','opus',2)"
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO local_files (library_id, video_id, relative_path, format) VALUES ('default','v3','A/fmt.opus',NULL)"
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO local_files (library_id, video_id, relative_path, format) VALUES ('other','v3','A/fk.opus','opus')"
                )
        finally:
            conn.close()

    def test_foreign_keys_enforced_for_local_files_tombstones_and_members(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                raw_local(conn, "ghost", "Ghost/Track.opus")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','ghost','Ghost/Track.opus',?, 'navidrome_delete')",
                    (to_iso(T0),),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO source_members (source_id, position, video_id) VALUES (999, 0, 'v1')"
                )
            raw_item(conn, "v1")
            conn.execute(
                "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','v1',NULL,?, 'navidrome_delete')",
                (to_iso(T0),),
            )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','v1','A/x.opus',?, 'again')",
                    (to_iso(T0),),
                )
        finally:
            conn.close()

    def test_foreign_key_off_allows_orphan_as_injection_path(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path, foreign_keys=False)
        try:
            raw_local(conn, "ghost", "Ghost/Track.opus")
            assert conn.execute("SELECT COUNT(*) FROM local_files").fetchone()[0] == 1
        finally:
            conn.close()

    def test_tombstone_relative_path_optional_and_validated(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            for vid in ("a", "b", "c"):
                raw_item(conn, vid, "tombstoned")
            conn.execute(
                "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','a',NULL,?, 'r')",
                (to_iso(T0),),
            )
            conn.execute(
                "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','b','Artist/Album/Track.opus',?, 'r')",
                (to_iso(T0),),
            )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','c','../escape.opus',?, 'r')",
                    (to_iso(T0),),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','c','',?, 'r')",
                    (to_iso(T0),),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','c',NULL,NULL, 'r')"
                )
        finally:
            conn.close()

    def test_cascades_delete_children(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            raw_item(conn, "v1")
            raw_local(conn, "v1", "A/Track.opus")
            conn.execute(
                "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','v1','A/Track.opus',?, 'r')",
                (to_iso(T0),),
            )
            conn.execute("DELETE FROM library_items WHERE library_id='default' AND video_id='v1'")
            assert conn.execute("SELECT COUNT(*) FROM local_files").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM tombstones").fetchone()[0] == 0

            conn.execute(
                "INSERT INTO sources (library_id, kind, youtube_id, url, title, created_at, updated_at) VALUES ('default','playlist','PL1','https://music.youtube.com/playlist?list=PL1','','t','t')"
            )
            sid = conn.execute("SELECT id FROM sources").fetchone()[0]
            conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 0, 'v1')", (sid,))
            conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 1, 'v2')", (sid,))
            conn.execute("DELETE FROM sources WHERE id = ?", (sid,))
            assert conn.execute("SELECT COUNT(*) FROM source_members").fetchone()[0] == 0
        finally:
            conn.close()

    def test_sources_constraints(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        sql = (
            "INSERT INTO sources (library_id, kind, youtube_id, url, title, active, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, '', ?, ?, ?)"
        )
        try:
            for kind in ("playlist", "album", "track"):
                conn.execute(sql, ("default", kind, f"id-{kind}", f"https://x/{kind}", 1, "t", "t"))
            # Same youtube_id may exist under another kind; same (library, kind, youtube_id) may not.
            conn.execute(sql, ("default", "playlist", "id-track", "https://x/dup", 0, "t", "t"))
            for kind, yid in (("playlist", "id-playlist"), ("playlist", "id-track"), ("album", "id-album")):
                with pytest.raises(sqlite3.IntegrityError):
                    conn.execute(sql, ("default", kind, yid, "https://x/dup2", 1, "t", "t"))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, ("default", "video", "new-id", "https://x", 1, "t", "t"))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, ("default", "track", "active-bad", "https://x", 2, "t", "t"))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO sources (library_id, kind, youtube_id, url, title, config_json, created_at, updated_at) VALUES ('default','track','nullcfg','https://x','',NULL,'t','t')"
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO sources (library_id, kind, youtube_id, created_at, updated_at) VALUES ('default','track','nourl','t','t')"
                )
        finally:
            conn.close()

    def test_source_members_constraints(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            conn.execute(
                "INSERT INTO sources (library_id, kind, youtube_id, url, title, created_at, updated_at) VALUES ('default','playlist','PL1','https://x','','t','t')"
            )
            sid = conn.execute("SELECT id FROM sources").fetchone()[0]
            conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 0, 'v1')", (sid,))
            conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 1, 'v1')", (sid,))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 0, 'v2')", (sid,))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, -1, 'v3')", (sid,))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (?, 2, NULL)", (sid,))
        finally:
            conn.close()

    def test_pending_control_work_constraints(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        base = (
            "INSERT INTO pending_control_work (library_id, kind, dedupe_key, payload_json, status, attempts, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 't', 't')"
        )
        try:
            conn.execute(base, ("default", "sync_request", "sync", "{}", "pending", 0))
            conn.execute(base, ("default", "delete", "d1", "{}", "server_removed", 1))
            conn.execute(base, ("default", "delete", "d2", "{}", "done", 2))
            # Same dedupe_key may be reused by a different kind...
            conn.execute(base, ("default", "sync_request", "d1", "{}", "pending", 0))
            # ...but not within the same (library, kind).
            for kind, key in (("sync_request", "sync"), ("delete", "d1"), ("delete", "d2")):
                with pytest.raises(sqlite3.IntegrityError):
                    conn.execute(base, ("default", kind, key, "{}", "pending", 0))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(base, ("default", "bogus_kind", "k", "{}", "pending", 0))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(base, ("default", "delete", "bad-status", "{}", "queued", 0))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(base, ("default", "delete", "neg-attempts", "{}", "pending", -1))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(base, ("default", "delete", "null-payload", None, "pending", 0))
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO pending_control_work (library_id, kind, dedupe_key, payload_json, status, created_at, updated_at) VALUES ('default','delete','no-status','{}',NULL,'t','t')"
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO pending_control_work (library_id, kind, payload_json, status, created_at, updated_at) VALUES ('default','delete','{}','pending','t','t')"
                )
        finally:
            conn.close()

    def test_publish_journal_constraints_and_standalone(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            # Standalone: may precede library_items creation, no FK.
            conn.execute(
                "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) VALUES ('v1','Artist/Album/Track.opus','run-1',?)",
                (to_iso(T0),),
            )
            assert conn.execute("SELECT COUNT(*) FROM library_items").fetchone()[0] == 0
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) VALUES ('v1','Other/Track.opus','run-2',?)",
                    (to_iso(T0),),
                )
            for vid, bad in [("v2", ""), ("v2", "/abs/x.opus"), ("v2", "../x.opus"), ("v2", "C:\\x.opus"), ("v2", "a\\b.opus")]:
                with pytest.raises(sqlite3.IntegrityError):
                    conn.execute(
                        "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) VALUES (?,?,?,?)",
                        (vid, bad, "run", to_iso(T0)),
                    )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO publish_journal (video_id, relative_path, run_id, created_at) VALUES ('v3','A/x.opus',NULL,?)",
                    (to_iso(T0),),
                )
        finally:
            conn.close()

    def test_meta_constraints(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            conn.execute("INSERT INTO meta (key, value, updated_at) VALUES ('a', '1', 't')")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO meta (key, value, updated_at) VALUES ('a', '2', 't')")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO meta (key, value, updated_at) VALUES ('b', NULL, 't')")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO meta (key, value, updated_at) VALUES (NULL, 'x', 't')")
        finally:
            conn.close()


# ===========================================================================
# Meta / reads
# ===========================================================================


class TestMetaAndReads:
    def test_meta_get_set_and_legacy_imported(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.get_meta("missing") is None
            assert store.legacy_imported is None
            assert store.legacy_imported_at is None
            store.set_meta(LEGACY_IMPORTED_META_KEY, "2026-01-02T03:04:05.123456Z", now=T0)
            assert store.get_meta("legacy_archive_imported_at") == to_iso(T0)
            assert store.legacy_imported == to_iso(T0)
            assert store.legacy_imported_at == to_iso(T0)
            store.set_meta("legacy_archive_imported_at", "second", now=at(5))
            assert store.legacy_imported == "second"
            assert store.get_meta("other") is None
            with pytest.raises(ValueError):
                store.set_meta("", "x")
            with pytest.raises(TypeError):
                store.set_meta("x", 123)  # type: ignore[arg-type]
            assert store.integrity_check() == []

    def test_list_ordering_is_deterministic(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            for vid in ("v3", "v1", "v2"):
                store.record_ready(vid, local(vid), now=T0)
            store.record_tombstone("v2", relative_path=None, reason="del", now=at(1))
            store.set_meta("k", "v", now=T0)
            assert [i.video_id for i in store.list_items()] == ["v1", "v2", "v3"]
            assert [f.video_id for f in store.list_local_files()] == ["v1", "v3"]
            assert [t.video_id for t in store.list_tombstones()] == ["v2"]
            s1 = store.upsert_source(kind="track", youtube_id="y1", url="https://x/1", title="one", now=T0)
            s2 = store.upsert_source(kind="track", youtube_id="y2", url="https://x/2", title="two", now=T0)
            assert s2.id > s1.id
            assert [s.youtube_id for s in store.list_sources()] == ["y1", "y2"]
            w1, _ = store.create_pending_work("delete", "d1", {}, now=T0)
            w2, _ = store.create_pending_work("delete", "d2", {}, now=T0)
            assert w2.id > w1.id
            assert [w.dedupe_key for w in store.list_pending_work()] == ["d1", "d2"]
            assert [w.dedupe_key for w in store.list_pending_work(kind="delete")] == ["d1", "d2"]

    def test_get_local_file_by_path_normalises_and_returns_none_for_unsafe(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "Artist/Album/Track.opus"), now=T0)
            assert store.get_local_file_by_path("Artist/Album/Track.opus").video_id == "v1"
            assert store.get_local_file_by_path("Artist\\Album\\Track.opus").video_id == "v1"
            assert store.get_local_file_by_path("artist/album/track.opus") is None
            for bad in ("", "/abs/Track.opus", "../Track.opus", "C:\\Track.opus", "Artist/../Track.opus"):
                assert store.get_local_file_by_path(bad) is None

    def test_item_and_local_file_mapping_roundtrip_aware_utc(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            lf = local(
                "v1",
                "Artist/Album/Artist - Title.opus",
                format="opus",
                size_bytes=1234,
                mtime_ns=987654321,
                tagged_at=at(2),
                artwork_embedded=True,
                artwork_source="cover_art_archive",
                published_at=at(3),
            )
            store.record_ready("v1", lf, now=T0)
            found = store.get_local_file_by_path(lf.relative_path)
            assert found == lf
            assert found.tagged_at.tzinfo is timezone.utc
            assert found.published_at == at(3)
            item = store.get_item("v1")
            assert isinstance(item, LibraryItem)
            assert item.created_at.tzinfo is timezone.utc
            assert item.state_changed_at == T0 and item.updated_at == T0


# ===========================================================================
# record_ready / record_missing
# ===========================================================================


class TestRecordReady:
    def test_creates_ready_item_and_all_local_file_facts(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            lf = local(
                "v1",
                "Artist/Album/Artist - Title.opus",
                format="opus",
                size_bytes=4096,
                mtime_ns=111222333,
                tagged_at=at(1),
                artwork_embedded=True,
                artwork_source="youtube_thumbnail",
                published_at=at(2),
            )
            item = store.record_ready("v1", lf, now=T0)
            assert item == LibraryItem(
                video_id="v1",
                state=ItemState.READY,
                library_id="default",
                created_at=T0,
                state_changed_at=T0,
                updated_at=T0,
            )
            assert store.get_local_file("v1") == lf
            assert store.list_local_files() == [lf]
            assert store.integrity_check() == []

    def test_relative_path_normalised_and_unsafe_paths_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_ready("v1", local("v1", "Artist\\Album\\.\\Track.opus"), now=T0)
            assert item.state is ItemState.READY
            assert store.get_local_file("v1").relative_path == "Artist/Album/Track.opus"
            bad_paths = ("", "   ", "/abs/Track.opus", "../escape.opus", "Artist/../../escape.opus", "C:\\x.opus", "Artist/Track\n.opus", "a/..")
            for index, bad in enumerate(bad_paths):
                vid = f"bad-path-{index}"
                with pytest.raises(UnsafePathError):
                    store.record_ready(vid, local(vid, bad), now=at(1))
            assert [i.video_id for i in store.list_items()] == ["v1"]

    def test_invalid_local_file_arguments(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            with pytest.raises(TypeError):
                store.record_ready("v1", "not-a-local-file", now=T0)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                store.record_ready("v2", local("different"), now=T0)
            with pytest.raises(ValueError):
                store.record_ready("v1", LocalFile(video_id="v1", relative_path="A/x.opus", library_id="other"), now=T0)
            with pytest.raises(ValueError):
                store.record_ready("v1", local("v1", size_bytes=-1), now=T0)
            with pytest.raises(TypeError):
                store.record_ready("v1", local("v1", size_bytes="12"), now=T0)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.record_ready("v1", local("v1", mtime_ns="x"), now=T0)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="video_id"):
                store.record_ready("", local("v1"), now=T0)
            with pytest.raises(ValueError, match="video_id"):
                store.record_ready("   ", local("v1"), now=T0)
            assert store.list_items() == []
            assert store.list_local_files() == []

    def test_record_ready_again_preserves_created_and_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", size_bytes=10, artwork_embedded=False), now=T0)
            updated_lf = local(
                "v1",
                "Artist/Album/v1.opus",
                size_bytes=20,
                mtime_ns=7,
                tagged_at=at(1),
                artwork_embedded=True,
                artwork_source="cover_art_archive",
                published_at=at(1),
            )
            item = store.record_ready("v1", updated_lf, now=at(5))
            assert item.created_at == T0
            assert item.state_changed_at == T0  # state did not change (ready -> ready)
            assert item.updated_at == at(5)
            assert store.get_local_file("v1") == updated_lf

    def test_record_ready_from_missing_updates_state_changed_and_replaces_path(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/old.opus"), now=T0)
            missing = store.record_missing("v1", now=at(1))
            assert missing.state is ItemState.MISSING
            repaired = store.record_ready("v1", local("v1", "A/new.opus", size_bytes=9), now=at(2))
            assert repaired.state is ItemState.READY
            assert repaired.created_at == T0
            assert repaired.state_changed_at == at(2)
            assert repaired.updated_at == at(2)
            assert store.get_local_file("v1").relative_path == "A/new.opus"
            assert store.get_local_file("v1").size_bytes == 9
            assert store.get_local_file_by_path("A/old.opus") is None

    def test_record_ready_adopts_legacy_and_updates_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            legacy = store.record_legacy("v1", now=T0)
            assert legacy.state is ItemState.LEGACY
            assert store.get_local_file("v1") is None
            adopted = store.record_ready("v1", local("v1", "A/adopted.opus"), now=at(3))
            assert adopted.state is ItemState.READY
            assert adopted.created_at == T0
            assert adopted.state_changed_at == at(3)
            assert adopted.updated_at == at(3)
            assert store.get_local_file("v1").relative_path == "A/adopted.opus"

    @pytest.mark.parametrize("failure_kind", ["unavailable", "retryable", "local"])
    def test_record_ready_clears_all_failure_and_availability_fields(self, tmp_path: Path, failure_kind: str) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            if failure_kind == "unavailable":
                store.record_unavailable("v1", reason="private", message="gone", now=T0)
            elif failure_kind == "retryable":
                store.record_retryable_failure(
                    "v1", category="transient", message="timeout", attempt_count=3, next_retry_at=at(60), now=T0
                )
            else:
                store.record_local_failure("v1", message="disk full", now=T0)
            ready = store.record_ready("v1", local("v1"), now=at(5))
            assert ready.state is ItemState.READY
            assert ready.unavailable_reason is None
            assert ready.retry_category is None
            assert ready.last_error is None
            assert ready.attempt_count == 0
            assert ready.next_retry_at is None
            assert ready.unavailable_at is None
            assert ready.unavailable_checked_at is None
            assert ready.created_at == T0
            assert ready.state_changed_at == at(5)
            assert store.integrity_check() == []

    def test_record_ready_refuses_tombstoned_item(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            tomb = store.record_tombstone("v1", relative_path="A/Track.opus", reason="navidrome_delete", now=T0)
            store.record_publish_journal("v1", "A/Track.opus", "run-1", now=T0)
            before = store.get_item("v1")
            before_tomb = store.get_tombstone("v1")
            with pytest.raises(StateError, match="tombstoned"):
                store.record_ready("v1", local("v1", "A/Track.opus"), now=at(10), delete_journal=True)
            assert store.get_item("v1") == before == tomb
            assert store.get_tombstone("v1") == before_tomb
            assert store.get_local_file("v1") is None
            # Rolled back / refused before any journal deletion.
            assert store.get_publish_journal("v1") is not None
            assert store.integrity_check() == []

    def test_record_ready_duplicate_path_rolls_back_all_changes(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("a", local("a", "Artist/Album/shared.opus"), now=T0)
            store.record_ready("b", local("b", "Artist/Album/b.opus", size_bytes=2), now=T0)
            before_b = store.get_item("b")
            before_lf = store.get_local_file("b")
            before_a = store.get_item("a")
            # Existing item b attempts to claim a's path -> constraint error, full rollback.
            with pytest.raises(sqlite3.IntegrityError):
                store.record_ready("b", local("b", "Artist/Album/shared.opus", size_bytes=99), now=at(5))
            assert store.get_item("b") == before_b
            assert store.get_local_file("b") == before_lf
            assert store.get_item("a") == before_a
            assert store.get_local_file("a").relative_path == "Artist/Album/shared.opus"
            # New item c with a colliding path: no partial item/local-file/journal deletion.
            store.record_publish_journal("c", "Artist/Album/c.opus", "run-1", now=T0)
            with pytest.raises(sqlite3.IntegrityError):
                store.record_ready("c", local("c", "Artist/Album/shared.opus"), now=at(6))
            assert store.get_item("c") is None
            assert store.get_local_file("c") is None
            assert store.get_publish_journal("c") is not None
            # Repair of missing item b with a colliding path also rolls back to missing.
            store.record_missing("b", now=at(7))
            before_b_missing = store.get_item("b")
            with pytest.raises(sqlite3.IntegrityError):
                store.record_ready("b", local("b", "Artist/Album/shared.opus"), now=at(8))
            assert store.get_item("b") == before_b_missing
            assert store.get_item("b").state is ItemState.MISSING
            assert store.get_local_file("b").relative_path == "Artist/Album/b.opus"
            assert store.integrity_check() == []

    def test_delete_journal_flag(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_publish_journal("v1", "A/v1.opus", "run-1", now=T0)
            store.record_publish_journal("v2", "A/v2.opus", "run-1", now=T0)
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0, delete_journal=False)
            assert store.get_publish_journal("v1") is not None
            assert store.get_publish_journal("v2") is not None
            store.record_ready("v1", local("v1", "A/v1.opus"), now=at(1), delete_journal=True)
            assert store.get_publish_journal("v1") is None
            assert store.get_publish_journal("v2") is not None  # only this video's entry


class TestRecordMissing:
    def test_only_ready_transitions_and_local_file_is_retained(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.record_missing("ghost", now=T0) is None
            store.record_ready("v1", local("v1", "A/v1.opus", size_bytes=5), now=T0)
            missing = store.record_missing("v1", now=at(1))
            assert missing.state is ItemState.MISSING
            assert missing.created_at == T0
            assert missing.state_changed_at == at(1)
            assert missing.updated_at == at(1)
            # Local file row and its facts are kept (frozen path for repair).
            assert store.get_local_file("v1").relative_path == "A/v1.opus"
            assert store.get_local_file("v1").size_bytes == 5
            # Calling again is a true no-op: state and timestamps unchanged.
            again = store.record_missing("v1", now=at(5))
            assert again == missing
            assert again.updated_at == at(1)
            assert store.integrity_check() == []

    @pytest.mark.parametrize("state", ["legacy", "unavailable", "retryable_failure", "local_failure", "tombstoned"])
    def test_non_ready_states_are_untouched_noop(self, tmp_path: Path, state: str) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            if state == "legacy":
                store.record_legacy("v1", now=T0)
            elif state == "unavailable":
                store.record_unavailable("v1", reason="private", message="gone", now=T0)
            elif state == "retryable_failure":
                store.record_retryable_failure(
                    "v1", category="transient", message="429", attempt_count=1, next_retry_at=at(30), now=T0
                )
            elif state == "local_failure":
                store.record_local_failure("v1", message="disk full", now=T0)
            else:
                store.record_tombstone("v1", relative_path="A/Track.opus", reason="del", now=T0)
                store.record_publish_journal("v1", "A/Track.opus", "run-1", now=T0)
            before_item = store.get_item("v1")
            before_local = store.get_local_file("v1")
            before_tomb = store.get_tombstone("v1")
            result = store.record_missing("v1", now=at(100))
            assert result == before_item
            assert store.get_item("v1") == before_item
            assert store.get_item("v1").state.value == state
            assert store.get_item("v1").updated_at == T0
            assert store.get_item("v1").state_changed_at == T0
            assert store.get_local_file("v1") == before_local
            assert store.get_tombstone("v1") == before_tomb
            if state == "tombstoned":
                assert store.get_publish_journal("v1") is not None
                assert store.get_tombstone("v1").relative_path == "A/Track.opus"


# ===========================================================================
# record_unavailable / failures
# ===========================================================================


class TestRecordUnavailable:
    def test_new_item_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_unavailable("v1", reason="private", message="This video is private", now=T0)
            assert item.state is ItemState.UNAVAILABLE
            assert item.unavailable_reason == "private"
            assert item.last_error == "This video is private"
            assert item.retry_category is None
            assert item.attempt_count == 0
            assert item.next_retry_at is None
            assert item.unavailable_at == T0
            assert item.unavailable_checked_at == T0
            assert item.created_at == T0
            assert item.state_changed_at == T0
            assert item.updated_at == T0
            assert store.get_local_file("v1") is None

    def test_rerecord_preserves_unavailable_at_and_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            first = store.record_unavailable("v1", reason="private", message="gone", now=T0)
            second = store.record_unavailable("v1", reason="removed", message="", now=at(7))
            assert second.state is ItemState.UNAVAILABLE
            assert second.unavailable_at == first.unavailable_at == T0
            assert second.unavailable_checked_at == at(7)
            assert second.state_changed_at == T0
            assert second.updated_at == at(7)
            assert second.created_at == T0
            assert second.unavailable_reason == "removed"
            assert second.last_error is None  # empty message -> NULL
            assert second.unavailable_checked_at == at(7)

    def test_from_missing_keeps_local_file_and_updates_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus", size_bytes=3), now=T0)
            store.record_missing("v1", now=at(1))
            item = store.record_unavailable("v1", reason="removed", message="gone", now=at(2))
            assert item.state is ItemState.UNAVAILABLE
            assert item.created_at == T0
            assert item.state_changed_at == at(2)
            assert item.unavailable_at == at(2)
            # Frozen path row retained for a later repair.
            assert store.get_local_file("v1").relative_path == "A/v1.opus"
            assert store.get_local_file("v1").size_bytes == 3

    def test_from_legacy_and_failure_states(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_legacy("legacy", now=T0)
            item = store.record_unavailable("legacy", reason="private", now=at(1))
            assert item.state is ItemState.UNAVAILABLE
            assert item.state_changed_at == at(1)
            assert item.created_at == T0
            assert store.get_local_file("legacy") is None

            store.record_retryable_failure(
                "retry", category="transient", message="429", attempt_count=4, next_retry_at=at(90), now=T0
            )
            item = store.record_unavailable("retry", reason="terminated", message="terminated", now=at(2))
            assert item.state is ItemState.UNAVAILABLE
            assert item.attempt_count == 0
            assert item.retry_category is None
            assert item.next_retry_at is None
            assert item.unavailable_at == at(2)
            assert item.unavailable_checked_at == at(2)
            assert item.state_changed_at == at(2)
            assert item.created_at == T0

            store.record_local_failure("local", message="disk full", now=T0)
            item = store.record_unavailable("local", reason="private", now=at(3))
            assert item.state is ItemState.UNAVAILABLE
            assert item.last_error is None
            assert item.state_changed_at == at(3)

    def test_safe_on_new_store_and_does_not_require_existing_item(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.get_item("fresh") is None
            item = store.record_unavailable("fresh", reason="UNAVAILABLE", now=T0)
            assert item.state is ItemState.UNAVAILABLE
            assert item.unavailable_reason == "UNAVAILABLE"


class TestFailures:
    def test_retryable_failure_new_fields_and_aware_roundtrip(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        plus_two = timezone(timedelta(hours=2))
        retry_at_local = datetime(2026, 1, 2, 5, 10, 0, 0, tzinfo=plus_two)
        retry_at_utc = retry_at_local.astimezone(timezone.utc)
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_retryable_failure(
                "v1",
                category="transient",
                message="HTTP 429 rate limited",
                attempt_count=2,
                next_retry_at=retry_at_local,
                now=T0,
            )
            assert item.state is ItemState.RETRYABLE_FAILURE
            assert item.retry_category == "transient"
            assert item.last_error == "HTTP 429 rate limited"
            assert item.attempt_count == 2
            assert item.next_retry_at == retry_at_utc
            assert item.next_retry_at.tzinfo is timezone.utc
            assert item.unavailable_reason is None
            assert item.unavailable_at is None
            assert item.unavailable_checked_at is None
            assert item.state_changed_at == T0
            assert item.created_at == T0
            assert item.updated_at == T0
            assert store.get_local_file("v1") is None
            # Stored ISO is UTC text.
            stored = store.connection.execute("SELECT next_retry_at FROM library_items WHERE video_id='v1'").fetchone()[0]
            assert stored == to_iso(retry_at_utc)

    def test_retryable_rerecord_preserves_state_changed_and_created(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_retryable_failure(
                "v1", category="transient", message="timeout", attempt_count=1, next_retry_at=at(30), now=T0
            )
            item = store.record_retryable_failure(
                "v1", category="transient", message="timeout again", attempt_count=2, next_retry_at=at(90), now=at(40)
            )
            assert item.state is ItemState.RETRYABLE_FAILURE
            assert item.created_at == T0
            assert item.state_changed_at == T0  # state unchanged
            assert item.updated_at == at(40)
            assert item.attempt_count == 2
            assert item.last_error == "timeout again"
            assert item.next_retry_at == at(90)

    def test_retryable_from_unavailable_and_missing_keeps_local_file(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            store.record_missing("v1", now=at(1))
            store.record_unavailable("v1", reason="private", message="gone", now=at(2))
            item = store.record_retryable_failure(
                "v1", category="transient", message="retry later", attempt_count=1, next_retry_at=at(60), now=at(3)
            )
            assert item.state is ItemState.RETRYABLE_FAILURE
            assert item.unavailable_reason is None
            assert item.unavailable_at is None
            assert item.unavailable_checked_at is None
            assert item.state_changed_at == at(3)
            assert item.created_at == T0
            assert item.unavailable_reason is None
            assert item.last_error == "retry later"
            # local_files row survives all transitions except tombstone/delete.
            assert store.get_local_file("v1").relative_path == "A/v1.opus"

    def test_retryable_accepts_failure_category_enum_and_empty_message(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            from ytm_sync.models import FailureCategory

            item = store.record_retryable_failure(
                "v1",
                category=FailureCategory.TRANSIENT,
                message="",
                attempt_count=0,
                next_retry_at=at(10),
                now=T0,
            )
            assert item.retry_category == "transient"
            assert item.last_error is None
            assert item.attempt_count == 0

    def test_retryable_argument_validation(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            with pytest.raises(ValueError):
                store.record_retryable_failure(
                    "v1", category="transient", message="x", attempt_count=-1, next_retry_at=at(10), now=T0
                )
            with pytest.raises(TypeError):
                store.record_retryable_failure(
                    "v1", category="transient", message="x", attempt_count=True, next_retry_at=at(10), now=T0  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError):
                store.record_retryable_failure(
                    "v1", category="  ", message="x", attempt_count=1, next_retry_at=at(10), now=T0
                )
            with pytest.raises(TypeError):
                store.record_retryable_failure(
                    "v1", category="transient", message="x", attempt_count=1, next_retry_at="later", now=T0  # type: ignore[arg-type]
                )
            assert store.list_items() == []

    def test_local_failure_new_and_rerecord(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_local_failure("v1", message="disk full", now=T0)
            assert item.state is ItemState.LOCAL_FAILURE
            assert item.last_error == "disk full"
            assert item.retry_category is None
            assert item.attempt_count == 0
            assert item.next_retry_at is None
            assert item.unavailable_reason is None
            assert item.unavailable_at is None
            assert item.unavailable_checked_at is None
            assert item.created_at == T0
            assert item.state_changed_at == T0
            assert item.updated_at == T0
            again = store.record_local_failure("v1", message="still disk full", now=at(5))
            assert again.state is ItemState.LOCAL_FAILURE
            assert again.created_at == T0
            assert again.state_changed_at == T0  # unchanged state
            assert again.updated_at == at(5)
            assert again.last_error == "still disk full"
            empty = store.record_local_failure("v1", message="", now=at(6))
            assert empty.last_error is None

    def test_local_failure_from_retryable_clears_retry_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            store.record_missing("v1", now=at(1))
            store.record_retryable_failure(
                "v1", category="transient", message="429", attempt_count=3, next_retry_at=at(120), now=at(2)
            )
            item = store.record_local_failure("v1", message="rename failed", now=at(3))
            assert item.state is ItemState.LOCAL_FAILURE
            assert item.retry_category is None
            assert item.attempt_count == 0
            assert item.next_retry_at is None
            assert item.last_error == "rename failed"
            assert item.state_changed_at == at(3)
            assert item.created_at == T0
            assert store.get_local_file("v1").relative_path == "A/v1.opus"  # retained

    @pytest.mark.parametrize("kind", ["unavailable", "retryable", "local"])
    def test_failures_refuse_tombstoned_item(self, tmp_path: Path, kind: str) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_tombstone("v1", relative_path="A/Track.opus", reason="del", now=T0)
            before = store.get_item("v1")
            before_tomb = store.get_tombstone("v1")

            def attempt():
                if kind == "unavailable":
                    return store.record_unavailable("v1", reason="private", message="gone", now=at(9))
                if kind == "retryable":
                    return store.record_retryable_failure(
                        "v1", category="transient", message="429", attempt_count=1, next_retry_at=at(30), now=at(9)
                    )
                return store.record_local_failure("v1", message="disk full", now=at(9))

            with pytest.raises(StateError, match="tombstoned"):
                attempt()
            assert store.get_item("v1") == before == store.get_item("v1")
            assert store.get_item("v1").state is ItemState.TOMBSTONED
            assert store.get_item("v1").updated_at == T0
            assert store.get_tombstone("v1") == before_tomb
            assert store.get_local_file("v1") is None
            assert store.integrity_check() == []


# ===========================================================================
# Tombstones, delete_item, requeue_item, record_legacy, record_missing_file
# ===========================================================================


class TestTombstones:
    def test_new_item_and_tombstone_created_together(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_tombstone("v1", relative_path="Artist/Album/Track.opus", reason="navidrome_delete", now=T0)
            assert item == LibraryItem(
                video_id="v1",
                state=ItemState.TOMBSTONED,
                library_id="default",
                created_at=T0,
                state_changed_at=T0,
                updated_at=T0,
            )
            tomb = store.get_tombstone("v1")
            assert tomb == Tombstone(
                video_id="v1",
                tombstoned_at=T0,
                reason="navidrome_delete",
                relative_path="Artist/Album/Track.opus",
                library_id="default",
            )
            assert store.get_local_file("v1") is None
            assert store.list_tombstones() == [tomb]
            assert store.integrity_check() == []

    def test_from_ready_captures_path_removes_local_file_and_clears_failures(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "Artist/Album/Track.opus", size_bytes=11), now=T0)
            item = store.record_tombstone("v1", relative_path=None, reason="navidrome_delete", now=at(4))
            assert item.state is ItemState.TOMBSTONED
            assert item.created_at == T0
            assert item.state_changed_at == at(4)
            assert item.updated_at == at(4)
            assert item.attempt_count == 0
            assert item.last_error is None
            assert store.get_local_file("v1") is None
            assert store.list_local_files() == []
            tomb = store.get_tombstone("v1")
            assert tomb.relative_path == "Artist/Album/Track.opus"  # captured before removal
            assert tomb.tombstoned_at == at(4)
            assert tomb.reason == "navidrome_delete"

    def test_from_missing_captures_retained_path(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/frozen.opus"), now=T0)
            store.record_missing("v1", now=at(1))
            item = store.record_tombstone("v1", relative_path=None, reason="navidrome_delete", now=at(2))
            assert item.state is ItemState.TOMBSTONED
            assert item.created_at == T0
            assert item.state_changed_at == at(2)
            assert store.get_local_file("v1") is None
            assert store.get_tombstone("v1").relative_path == "A/frozen.opus"
            assert store.get_tombstone("v1").tombstoned_at == at(2)

    def test_explicit_relative_path_normalised_and_optional(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_tombstone("v1", relative_path="Artist\\Album\\Track.opus", reason="del", now=T0)
            assert item.state is ItemState.TOMBSTONED
            assert store.get_tombstone("v1").relative_path == "Artist/Album/Track.opus"
            other = store.record_tombstone("v2", relative_path=None, reason="del", now=T0)
            assert other.state is ItemState.TOMBSTONED
            assert store.get_tombstone("v2").relative_path is None
            # Explicit path overrides the local_files-derived one.
            store.record_ready("v3", local("v3", "A/from-local.opus"), now=T0)
            store.record_tombstone("v3", relative_path="A/explicit.opus", reason="del", now=at(1))
            assert store.get_tombstone("v3").relative_path == "A/explicit.opus"

    def test_from_failure_states_clears_failure_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_retryable_failure(
                "v1", category="transient", message="429", attempt_count=3, next_retry_at=at(60), now=T0
            )
            item = store.record_tombstone("v1", relative_path="A/v1.opus", reason="del", now=at(5))
            assert item.state is ItemState.TOMBSTONED
            assert item.attempt_count == 0
            assert item.retry_category is None
            assert item.last_error is None
            assert item.next_retry_at is None
            assert item.state_changed_at == at(5)
            assert item.created_at == T0

            store.record_unavailable("v2", reason="private", message="gone", now=T0)
            item2 = store.record_tombstone("v2", relative_path=None, reason="del", now=at(6))
            assert item2.state is ItemState.TOMBSTONED
            assert item2.unavailable_reason is None
            assert item2.unavailable_at is None
            assert item2.unavailable_checked_at is None
            assert item2.last_error is None
            assert item2.state_changed_at == at(6)
            assert store.get_tombstone("v2").relative_path is None

    def test_rerecord_idempotent_preserves_tombstoned_at_and_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            first = store.record_tombstone("v1", relative_path="A/original.opus", reason="navidrome_delete", now=T0)
            # Stray local file row is removed defensively even on a re-record.
            store.connection.execute(
                "INSERT INTO local_files (library_id, video_id, relative_path, format) VALUES ('default','v1','A/stray.opus','opus')"
            )
            second = store.record_tombstone("v1", relative_path=None, reason="cleanup_retry", now=at(10))
            assert second.state is ItemState.TOMBSTONED
            assert second.created_at == T0
            assert second.state_changed_at == T0  # state unchanged
            assert second.updated_at == at(10)
            assert store.get_local_file("v1") is None
            tomb = store.get_tombstone("v1")
            assert tomb.tombstoned_at == T0  # original intent time preserved
            assert tomb.reason == "cleanup_retry"
            assert tomb.relative_path == "A/original.opus"  # None keeps existing path
            third = store.record_tombstone("v1", relative_path="A/corrected.opus", reason="cleanup_retry", now=at(11))
            assert third.state_changed_at == T0
            assert third.updated_at == at(11)
            assert store.get_tombstone("v1").relative_path == "A/corrected.opus"
            assert store.get_tombstone("v1").tombstoned_at == T0
            assert len(store.list_tombstones()) == 1
            assert store.integrity_check() == []

    def test_rerecord_restores_missing_tombstone_row_without_changing_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_tombstone("v1", relative_path="A/v1.opus", reason="del", now=T0)
            store.connection.execute("DELETE FROM tombstones WHERE video_id='v1'")
            assert store.get_tombstone("v1") is None
            item = store.record_tombstone("v1", relative_path=None, reason="del", now=at(3))
            assert item.state is ItemState.TOMBSTONED
            assert item.state_changed_at == T0
            assert item.updated_at == at(3)
            tomb = store.get_tombstone("v1")
            assert tomb is not None and tomb.tombstoned_at == at(3)
            assert tomb.relative_path is None

    @pytest.mark.parametrize("bad", ["", "   ", "../escape.opus", "/abs/Track.opus", "C:\\Track.opus", "a/../b.opus"])
    def test_unsafe_relative_path_rejected_atomically(self, tmp_path: Path, bad: str) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            before = store.get_item("v1")
            with pytest.raises(UnsafePathError):
                store.record_tombstone("v1", relative_path=bad, reason="del", now=at(10))
            assert store.get_item("v1") == before
            assert store.get_local_file("v1") is not None
            assert store.get_tombstone("v1") is None

    def test_tombstone_blocks_resurrection_from_every_automatic_path(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_tombstone("v1", relative_path="A/Track.opus", reason="navidrome_delete", now=T0)
            store.record_publish_journal("v1", "A/Track.opus", "run-1", now=T0)
            before = store.get_item("v1")
            before_tomb = store.get_tombstone("v1")
            # record_missing is a no-op; record_legacy returns the tombstone unchanged.
            assert store.record_missing("v1", now=at(1)) == before
            assert store.record_legacy("v1", now=at(2)) == before
            assert store.get_item("v1") == before
            assert store.get_item("v1").state is ItemState.TOMBSTONED
            # Automatic transitions that would rewrite state are refused.
            with pytest.raises(StateError):
                store.record_ready("v1", local("v1", "A/Track.opus"), now=at(3))
            with pytest.raises(StateError):
                store.record_missing_file("v1", local("v1", "A/Track.opus"), now=at(3))
            with pytest.raises(StateError):
                store.record_unavailable("v1", reason="private", now=at(3))
            with pytest.raises(StateError):
                store.record_retryable_failure(
                    "v1", category="transient", message="429", attempt_count=1, next_retry_at=at(40), now=at(3)
                )
            with pytest.raises(StateError):
                store.record_local_failure("v1", message="disk full", now=at(3))
            assert store.get_item("v1") == before
            assert store.get_tombstone("v1") == before_tomb
            assert store.get_local_file("v1") is None
            assert store.integrity_check() == []
            # Only an explicit requeue/removal clears the tombstone.
            assert store.requeue_item("v1", now=at(4)) is True
            assert store.get_item("v1") is None
            assert store.get_tombstone("v1") is None
            assert store.list_local_files() == []
            assert store.get_publish_journal("v1") is None  # requeue clears journal too
            # After explicit clearing, a fresh publish is allowed.
            item = store.record_ready("v1", local("v1", "A/Track.opus"), now=at(5))
            assert item.state is ItemState.READY
            assert item.created_at == at(5)
            assert store.get_tombstone("v1") is None
            # Tombstoning again starts a fresh intent time.
            again = store.record_tombstone("v1", relative_path=None, reason="navidrome_delete", now=at(6))
            assert again.state is ItemState.TOMBSTONED
            assert store.get_tombstone("v1").tombstoned_at == at(6)
            assert store.get_tombstone("v1").relative_path == "A/Track.opus"


class TestDeleteAndRequeue:
    def test_delete_item_cascades_and_is_idempotent(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            store.record_publish_journal("v1", "A/v1.opus", "run-1", now=T0)
            store.delete_item("v1")
            assert store.get_item("v1") is None
            assert store.get_local_file("v1") is None
            assert store.get_tombstone("v1") is None
            assert store.get_publish_journal("v1") is not None  # journal is standalone, not cascaded
            store.delete_item("v1")  # idempotent
            store.delete_item("never-existed")
            store.record_tombstone("v2", relative_path="A/v2.opus", reason="del", now=T0)
            store.delete_item("v2")
            assert store.get_item("v2") is None
            assert store.get_tombstone("v2") is None
            assert store.integrity_check() == []

    def test_requeue_item_rules(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.requeue_item("ghost") is False
            # Tombstoned: cleared (item + tombstone + journal), then downloadable again.
            store.record_tombstone("v1", relative_path="A/v1.opus", reason="del", now=T0)
            store.record_publish_journal("v1", "A/v1.opus", "run-1", now=T0)
            assert store.requeue_item("v1", now=at(1)) is True
            assert store.get_item("v1") is None
            assert store.get_tombstone("v1") is None
            assert store.get_publish_journal("v1") is None
            # Unavailable / retryable / local failure: cleared.
            store.record_unavailable("u", reason="private", now=T0)
            store.record_retryable_failure(
                "r", category="transient", message="429", attempt_count=2, next_retry_at=at(30), now=T0
            )
            store.record_local_failure("l", message="disk full", now=T0)
            for vid in ("u", "r", "l"):
                assert store.requeue_item(vid, now=at(2)) is True
                assert store.get_item(vid) is None
            # READY and MISSING carry an authoritative local path: refused, untouched.
            store.record_ready("ready", local("ready", "A/ready.opus"), now=T0)
            before_ready = store.get_item("ready")
            with pytest.raises(StateError, match="authoritative local file"):
                store.requeue_item("ready", now=at(3))
            assert store.get_item("ready") == before_ready
            assert store.get_local_file("ready") is not None
            store.record_missing("ready", now=at(4))
            before_missing = store.get_item("ready")
            with pytest.raises(StateError, match="authoritative local file"):
                store.requeue_item("ready", now=at(5))
            assert store.get_item("ready") == before_missing
            assert store.get_local_file("ready") is not None
            assert store.integrity_check() == []


class TestRecordLegacy:
    def test_new_legacy_item_has_no_local_file_and_cleared_fields(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            item = store.record_legacy("v1", now=T0)
            assert item == LibraryItem(
                video_id="v1",
                state=ItemState.LEGACY,
                library_id="default",
                created_at=T0,
                state_changed_at=T0,
                updated_at=T0,
            )
            assert item.attempt_count == 0
            assert item.last_error is None
            assert store.get_local_file("v1") is None
            assert store.get_item("v1") == item
            # Idempotent: existing LEGACY returned unchanged, even at a later time.
            again = store.record_legacy("v1", now=at(99))
            assert again == item
            assert store.get_item("v1").updated_at == T0
            assert store.integrity_check() == []

    def test_existing_legacy_is_never_overwritten_by_tombstone_or_ready_etc(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            # Already covered by API flows; here: tombstone then legacy keeps tombstone.
            store.record_tombstone("t", relative_path="A/t.opus", reason="del", now=T0)
            before_t = store.get_item("t")
            before_tomb = store.get_tombstone("t")
            assert store.record_legacy("t", now=at(5)) == before_t
            assert store.get_item("t") == before_t
            assert store.get_tombstone("t") == before_tomb
            assert store.get_item("t").state is ItemState.TOMBSTONED
            assert store.get_local_file("t") is None

    @pytest.mark.parametrize(
        "state", ["ready", "missing", "unavailable", "retryable_failure", "local_failure", "tombstoned"]
    )
    def test_never_overrides_any_existing_state(self, tmp_path: Path, state: str) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            if state in ("ready", "missing"):
                store.record_ready("v1", local("v1", "A/v1.opus", size_bytes=8), now=T0)
                if state == "missing":
                    store.record_missing("v1", now=at(1))
            elif state == "unavailable":
                store.record_unavailable("v1", reason="private", message="gone", now=T0)
            elif state == "retryable_failure":
                store.record_retryable_failure(
                    "v1", category="transient", message="429", attempt_count=2, next_retry_at=at(30), now=T0
                )
            elif state == "local_failure":
                store.record_local_failure("v1", message="disk full", now=T0)
            else:
                store.record_tombstone("v1", relative_path="A/v1.opus", reason="del", now=T0)
            before_item = store.get_item("v1")
            before_local = store.get_local_file("v1")
            before_tomb = store.get_tombstone("v1")
            result = store.record_legacy("v1", now=at(100))
            assert result == before_item
            assert result.state.value == state
            assert store.get_item("v1") == before_item
            assert store.get_item("v1").updated_at == before_item.updated_at
            assert store.get_local_file("v1") == before_local
            assert store.get_tombstone("v1") == before_tomb
            assert store.integrity_check() == []


class TestRecordMissingFile:
    def test_new_missing_item_with_local_file(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            lf = local(
                "v1",
                "Artist/Album/Track.opus",
                size_bytes=77,
                mtime_ns=123,
                tagged_at=at(0),
                artwork_embedded=True,
                artwork_source="cover_art_archive",
                published_at=at(0),
            )
            item = store.record_missing_file("v1", lf, now=T0)
            assert item.state is ItemState.MISSING
            assert item.created_at == T0
            assert item.state_changed_at == T0
            assert item.updated_at == T0
            assert item.attempt_count == 0
            assert item.last_error is None
            assert store.get_local_file("v1") == lf
            assert store.get_local_file_by_path("Artist/Album/Track.opus") == lf
            again = store.record_missing_file("v1", lf, now=at(5))
            assert again == LibraryItem(
                video_id="v1", state=ItemState.MISSING, library_id="default", created_at=T0, state_changed_at=T0, updated_at=at(5)
            )

    def test_from_ready_replaces_local_file_and_updates_state_changed(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/old.opus"), now=T0)
            item = store.record_missing_file("v1", local("v1", "B/new.opus", size_bytes=3), now=at(2))
            assert item.state is ItemState.MISSING
            assert item.created_at == T0
            assert item.state_changed_at == at(2)
            assert item.updated_at == at(2)
            assert store.get_local_file("v1").relative_path == "B/new.opus"
            assert store.get_local_file_by_path("A/old.opus") is None

    def test_from_legacy_and_failures_moves_to_missing(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_legacy("v1", now=T0)
            item = store.record_missing_file("v1", local("v1", "A/v1.opus"), now=at(1))
            assert item.state is ItemState.MISSING
            assert item.state_changed_at == at(1)
            assert item.created_at == T0

            store.record_unavailable("v2", reason="private", message="gone", now=T0)
            item2 = store.record_missing_file("v2", local("v2", "A/v2.opus"), now=at(2))
            assert item2.state is ItemState.MISSING
            assert item2.unavailable_reason is None
            assert item2.unavailable_at is None
            assert item2.unavailable_checked_at is None
            assert item2.last_error is None
            assert item2.state_changed_at == at(2)
            assert item2.created_at == T0

    def test_refuses_tombstoned_and_rolls_back(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_tombstone("v1", relative_path="A/v1.opus", reason="del", now=T0)
            before = store.get_item("v1")
            with pytest.raises(StateError, match="tombstoned"):
                store.record_missing_file("v1", local("v1", "A/v1.opus"), now=at(5))
            assert store.get_item("v1") == before
            assert store.get_local_file("v1") is None
            assert store.get_tombstone("v1").relative_path == "A/v1.opus"
            # Unsafe paths and duplicate-path collisions never leave partial rows.
            with pytest.raises(UnsafePathError):
                store.record_missing_file("new", local("new", "../escape.opus"), now=T0)
            assert store.get_item("new") is None
            store.record_ready("owner", local("owner", "A/owned.opus"), now=T0)
            with pytest.raises(sqlite3.IntegrityError):
                store.record_missing_file("intruder", local("intruder", "A/owned.opus"), now=T0)
            assert store.get_item("intruder") is None
            assert store.get_local_file("intruder") is None
            assert store.integrity_check() == []


# ===========================================================================
# Sources
# ===========================================================================


class TestSources:
    def test_upsert_create_and_reads(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(
                kind="playlist",
                youtube_id="PL123",
                url="https://music.youtube.com/playlist?list=PL123",
                title="My Playlist",
                config={"include": True, "n": 2},
                now=T0,
            )
            assert isinstance(src, SourceRecord)
            assert src.id == 1
            assert src.kind is SourceKind.PLAYLIST
            assert src.youtube_id == "PL123"
            assert src.url == "https://music.youtube.com/playlist?list=PL123"
            assert src.title == "My Playlist"
            assert src.origin == "urls_txt"
            assert src.active is True
            assert src.config == {"n": 2, "include": True}
            assert src.created_at == T0 and src.updated_at == T0
            assert src.last_refreshed_at == T0
            assert src.last_error is None
            assert src.library_id == "default"
            assert store.get_source(1) == src
            assert store.get_source(999) is None
            assert store.find_source_by_url("https://music.youtube.com/playlist?list=PL123") == src
            assert store.find_source_by_url("https://music.youtube.com/playlist?list=NOPE") is None
            assert store.list_sources() == [src]
            assert store.list_sources(active_only=True) == [src]
            assert store.get_source_members(1) == []
            assert store.integrity_check() == []

    def test_kind_accepts_enum_and_invalid_kind_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(kind=SourceKind.ALBUM, youtube_id="OLAK5uy_x", url="https://x/album", title="Album", now=T0)
            assert src.kind is SourceKind.ALBUM
            with pytest.raises(ValueError):
                store.upsert_source(kind="video", youtube_id="y", url="https://x", title="", now=T0)
            with pytest.raises(ValueError):
                store.upsert_source(kind="track", youtube_id="", url="https://x", title="", now=T0)
            with pytest.raises(ValueError):
                store.upsert_source(kind="track", youtube_id="y", url="", title="", now=T0)
            with pytest.raises(TypeError):
                store.upsert_source(kind="track", youtube_id="y", url="https://x", title=123, now=T0)  # type: ignore[arg-type]
            assert store.list_sources() == [src]

    def test_new_source_refreshed_false_and_custom_origin(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(
                kind="track", youtube_id="y1", url="https://x/1", title="", origin="navidrome", active=False, now=T0, refreshed=False
            )
            assert src.active is False
            assert src.origin == "navidrome"
            assert src.title == ""
            assert src.config == {}
            assert src.last_refreshed_at is None
            assert src.last_error is None
            assert store.list_sources(active_only=True) == []

    def test_upsert_update_merge_semantics(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            first = store.upsert_source(
                kind="playlist", youtube_id="PL1", url="https://x/old", title="Known Title", origin="urls_txt", active=True,
                config={"a": 1}, now=T0,
            )
            # refreshed=False: url/origin/active updated; empty title and config=None preserve; refresh/error preserved.
            store.set_source_error(first.id, "listing failed", now=at(1))
            second = store.upsert_source(
                kind="playlist", youtube_id="PL1", url="https://x/new", title="", origin="navidrome", active=False,
                config=None, now=at(2), refreshed=False,
            )
            assert second.id == first.id
            assert second.url == "https://x/new"
            assert second.title == "Known Title"  # empty incoming title does not wipe known title
            assert second.origin == "navidrome"
            assert second.active is False
            assert second.config == {"a": 1}  # config=None preserves on update
            assert second.created_at == T0
            assert second.updated_at == at(2)
            assert second.last_refreshed_at == T0  # unchanged by refreshed=False
            assert second.last_error == "listing failed"  # unchanged by refreshed=False
            # refreshed=True: sets last_refreshed_at, clears last_error; title/config replace as provided.
            third = store.upsert_source(
                kind="playlist", youtube_id="PL1", url="https://x/newer", title="New Title", origin="urls_txt", active=True,
                config={"b": 2}, now=at(3),
            )
            assert third.id == first.id
            assert third.title == "New Title"
            assert third.url == "https://x/newer"
            assert third.active is True
            assert third.config == {"b": 2}
            assert third.created_at == T0
            assert third.updated_at == at(3)
            assert third.last_refreshed_at == at(3)
            assert third.last_error is None
            # Explicit empty config clears; empty title keeps existing known title.
            fourth = store.upsert_source(
                kind="playlist", youtube_id="PL1", url="https://x/newest", title="", origin="urls_txt", active=True,
                config={}, now=at(4),
            )
            assert fourth.config == {}
            assert fourth.title == "New Title"
            assert fourth.last_refreshed_at == at(4)
            assert len(store.list_sources()) == 1

    def test_same_youtube_id_under_different_kinds_are_distinct_sources(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            a = store.upsert_source(kind="playlist", youtube_id="ID1", url="https://x/p", title="P", now=T0)
            b = store.upsert_source(kind="album", youtube_id="ID1", url="https://x/a", title="A", now=T0)
            assert a.id != b.id
            assert [s.id for s in store.list_sources()] == [a.id, b.id]
            assert store.find_source_by_url("https://x/a") == b

    def test_source_error_and_active(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(kind="playlist", youtube_id="PL1", url="https://x/1", title="T", now=T0)
            store.set_source_error(src.id, "inspect timeout", now=at(1))
            err = store.get_source(src.id)
            assert err.last_error == "inspect timeout"
            assert err.updated_at == at(1)
            assert err.last_refreshed_at == T0  # failure does not claim a refresh
            store.set_source_active(src.id, False, now=at(2))
            inactive = store.get_source(src.id)
            assert inactive.active is False
            assert inactive.last_refreshed_at == T0
            assert inactive.last_error == "inspect timeout"
            assert inactive.updated_at == at(2)
            assert store.list_sources(active_only=True) == []
            assert [s.id for s in store.list_sources()] == [src.id]
            store.set_source_active(src.id, True, now=at(3))
            assert store.get_source(src.id).active is True
            assert [s.id for s in store.list_sources(active_only=True)] == [src.id]
            store.set_source_error(src.id, None, now=at(4))
            assert store.get_source(src.id).last_error is None
            store.set_source_error(src.id, "boom", now=at(5))
            store.set_source_error(src.id, "", now=at(6))
            assert store.get_source(src.id).last_error is None
            # Unknown source ids raise for mutators.
            with pytest.raises(StateError):
                store.set_source_error(999, "x", now=T0)
            with pytest.raises(StateError):
                store.set_source_active(999, True, now=T0)
            with pytest.raises(StateError):
                store.replace_source_members(999, ["v1"], now=T0)

    def test_replace_source_members_order_duplicates_and_refresh(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(kind="playlist", youtube_id="PL1", url="https://x/1", title="T", now=T0)
            store.set_source_error(src.id, "old error", now=at(1))
            store.replace_source_members(src.id, ["v2", "v1", "v2", "v3"], now=at(2))
            members = store.get_source_members(src.id)
            assert [(m.position, m.video_id) for m in members] == [(0, "v2"), (1, "v1"), (2, "v2"), (3, "v3")]
            assert all(m.source_id == src.id for m in members)
            refreshed = store.get_source(src.id)
            assert refreshed.last_refreshed_at == at(2)
            assert refreshed.last_error is None
            assert refreshed.updated_at == at(2)
            assert refreshed.title == "T"
            # Replacement is complete, not additive.
            store.replace_source_members(src.id, ["v9"], now=at(3))
            assert [(m.position, m.video_id) for m in store.get_source_members(src.id)] == [(0, "v9")]
            assert store.get_source(src.id).last_refreshed_at == at(3)
            # Empty snapshot clears membership but still counts as a refresh.
            store.set_source_error(src.id, "err", now=at(4))
            store.replace_source_members(src.id, [], now=at(5))
            assert store.get_source_members(src.id) == []
            assert store.get_source(src.id).last_refreshed_at == at(5)
            assert store.get_source(src.id).last_error is None
            assert store.get_source_members(999) == []
            assert store.integrity_check() == []

    def test_replace_source_members_validation_happens_before_changes(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(kind="playlist", youtube_id="PL1", url="https://x/1", title="T", now=T0)
            store.replace_source_members(src.id, ["v1", "v2"], now=at(1))
            store.set_source_error(src.id, "keep me", now=at(2))
            for bad_ids in (["ok", ""], ["ok", "   "]):
                with pytest.raises(ValueError):
                    store.replace_source_members(src.id, bad_ids, now=at(9))
            with pytest.raises(TypeError):
                store.replace_source_members(src.id, ["ok", None], now=at(9))  # type: ignore[list-item]
            with pytest.raises(TypeError):
                store.replace_source_members(src.id, "not-a-sequence", now=at(9))  # type: ignore[arg-type]
            assert [(m.position, m.video_id) for m in store.get_source_members(src.id)] == [(0, "v1"), (1, "v2")]
            source = store.get_source(src.id)
            assert source.last_refreshed_at == at(1)
            assert source.last_error == "keep me"
            assert source.updated_at == at(2)

    def test_replace_source_members_is_atomic_on_midway_failure(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            src = store.upsert_source(kind="playlist", youtube_id="PL1", url="https://x/1", title="T", now=T0)
            store.replace_source_members(src.id, ["old1", "old2"], now=at(1))
            store.set_source_error(src.id, "old error", now=at(2))
            conn = store.connection
            conn.execute(
                "CREATE TRIGGER fail_boom BEFORE INSERT ON source_members WHEN NEW.video_id = 'boom' "
                "BEGIN SELECT RAISE(ABORT, 'injected member failure'); END"
            )
            try:
                with pytest.raises(sqlite3.IntegrityError, match="injected"):
                    store.replace_source_members(src.id, ["new1", "boom", "new3"], now=at(9))
                # Old members, refresh time, error and updated_at all restored by rollback.
                assert [(m.position, m.video_id) for m in store.get_source_members(src.id)] == [(0, "old1"), (1, "old2")]
                source = store.get_source(src.id)
                assert source.last_refreshed_at == at(1)
                assert source.last_error == "old error"
                assert source.updated_at == at(2)
            finally:
                conn.execute("DROP TRIGGER fail_boom")
            store.replace_source_members(src.id, ["new1", "new2"], now=at(10))
            assert [(m.position, m.video_id) for m in store.get_source_members(src.id)] == [(0, "new1"), (1, "new2")]
            assert store.get_source(src.id).last_refreshed_at == at(10)
            assert store.integrity_check() == []


# ===========================================================================
# Pending control work
# ===========================================================================


class TestPendingSyncRequests:
    def test_request_coalesce_consume_lifecycle(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.count_pending_sync_requests() == 0
            assert store.consume_pending_sync_requests(run_id="run-0", now=T0) == 0
            first = store.request_sync(requested_by="spoticheck", now=T0)
            assert first.kind is WorkKind.SYNC_REQUEST
            assert first.dedupe_key == SYNC_REQUEST_DEDUPE_KEY == "sync"
            assert first.status is WorkStatus.PENDING
            assert first.payload == {"requested_by": "spoticheck"}
            assert first.attempts == 0
            assert first.run_id is None
            assert first.last_error is None
            assert first.created_at == T0
            assert first.updated_at == T0
            assert store.count_pending_sync_requests() == 1
            # Coalescing a second trigger updates the same pending row.
            second = store.request_sync(requested_by="forcesync", now=at(1))
            assert second.id == first.id
            assert second.status is WorkStatus.PENDING
            assert second.payload == {"requested_by": "forcesync"}
            assert second.created_at == T0
            assert second.updated_at == at(1)
            assert second.attempts == 0
            assert store.count_pending_sync_requests() == 1
            assert len(store.list_pending_work(kind=WorkKind.SYNC_REQUEST)) == 1
            # A request arriving while pending is absorbed by the same run's consume.
            store.request_sync(requested_by="spoticheck", now=at(2))
            assert store.count_pending_sync_requests() == 1
            consumed = store.consume_pending_sync_requests(run_id="run-1", now=at(3))
            assert consumed == 1
            assert store.count_pending_sync_requests() == 0
            done = store.get_pending_work(WorkKind.SYNC_REQUEST, SYNC_REQUEST_DEDUPE_KEY)
            assert done.id == first.id
            assert done.status is WorkStatus.DONE
            assert done.run_id == "run-1"
            assert done.attempts == 1
            assert done.created_at == T0
            assert done.updated_at == at(3)
            assert done.payload == {"requested_by": "spoticheck"}
            assert store.consume_pending_sync_requests(run_id="run-1b", now=at(4)) == 0
            # A later trigger re-arms the same row for a fresh pending cycle.
            third = store.request_sync(requested_by="spoticheck", now=at(5))
            assert third.id == first.id
            assert third.status is WorkStatus.PENDING
            assert third.attempts == 0
            assert third.run_id is None
            assert third.last_error is None
            assert third.created_at == T0
            assert third.updated_at == at(5)
            assert store.count_pending_sync_requests() == 1
            assert store.consume_pending_sync_requests(run_id="run-2", now=at(6)) == 1
            final = store.get_pending_work("sync_request", "sync")
            assert final.status is WorkStatus.DONE
            assert final.run_id == "run-2"
            assert final.attempts == 1
            assert final.updated_at == at(6)

    def test_request_validation_and_extra_pending_sync_rows(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            with pytest.raises(ValueError):
                store.request_sync(requested_by="", now=T0)
            with pytest.raises(ValueError):
                store.request_sync(requested_by="   ", now=T0)
            with pytest.raises(TypeError):
                store.request_sync(requested_by=None, now=T0)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                store.consume_pending_sync_requests(run_id="", now=T0)
            store.request_sync(requested_by="spoticheck", now=T0)
            # A manually-created pending sync_request row is counted/consumed too.
            other, created = store.create_pending_work(WorkKind.SYNC_REQUEST, "manual", {"x": 1}, now=T0)
            assert created is True
            assert store.count_pending_sync_requests() == 2
            assert store.consume_pending_sync_requests(run_id="run-9", now=at(1)) == 2
            assert store.count_pending_sync_requests() == 0
            assert store.get_pending_work("sync_request", "sync").status is WorkStatus.DONE
            manual = store.get_pending_work("sync_request", "manual")
            assert manual.status is WorkStatus.DONE and manual.run_id == "run-9" and manual.attempts == 1
            # Canonical row re-armed; manual done row is not touched by request_sync.
            store.request_sync(requested_by="spoticheck", now=at(2))
            assert store.count_pending_sync_requests() == 1
            assert store.get_pending_work("sync_request", "manual").status is WorkStatus.DONE


class TestPendingWorkGeneral:
    def test_create_get_list_and_coalescing_unchanged(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            row, created = store.create_pending_work(
                WorkKind.DELETE, "delete:/A/track.opus", {"video_id": "v1", "path": "A/track.opus", "nested": {"k": [1, 2]}}, now=T0
            )
            assert created is True
            assert row.id == 1
            assert row.kind is WorkKind.DELETE
            assert row.dedupe_key == "delete:/A/track.opus"
            assert row.status is WorkStatus.PENDING
            assert row.attempts == 0
            assert row.run_id is None
            assert row.last_error is None
            assert row.payload == {"video_id": "v1", "path": "A/track.opus", "nested": {"k": [1, 2]}}
            assert row.created_at == T0 and row.updated_at == T0
            # Duplicate create returns the existing row untouched and created=False.
            same, created_again = store.create_pending_work(
                WorkKind.DELETE, "delete:/A/track.opus", {"video_id": "changed"}, status=WorkStatus.DONE, now=at(5)
            )
            assert created_again is False
            assert same == row
            assert store.get_pending_work(WorkKind.DELETE, "delete:/A/track.opus") == row
            assert store.get_pending_work("delete", "missing") is None
            # Same dedupe key under a different kind is a separate row.
            sync_row, created_sync = store.create_pending_work(
                WorkKind.SYNC_REQUEST, "delete:/A/track.opus", {}, now=at(6)
            )
            assert created_sync is True
            assert sync_row.id != row.id
            assert store.get_pending_work(WorkKind.SYNC_REQUEST, "delete:/A/track.opus") == sync_row
            assert store.get_pending_work(WorkKind.DELETE, "delete:/A/track.opus").payload != {"video_id": "changed"}
            # All rows / kind filter.
            assert [w.id for w in store.list_pending_work()] == [row.id, sync_row.id]
            assert [w.id for w in store.list_pending_work(kind="delete")] == [row.id]
            assert [w.id for w in store.list_pending_work(kind=WorkKind.SYNC_REQUEST)] == [sync_row.id]
            assert store.list_pending_work(kind="delete") != store.list_pending_work(kind="sync_request")

    def test_create_pending_work_payload_and_status_variants(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            empty, created = store.create_pending_work("delete", "k-empty", None, now=T0)
            assert created is True and empty.payload == {}
            done, created = store.create_pending_work("delete", "k-done", {"a": "ü"}, status=WorkStatus.DONE, now=at(1))
            assert created is True and done.status is WorkStatus.DONE and done.payload == {"a": "ü"}
            removed, _ = store.create_pending_work(
                "delete", "k-removed", {"b": 1}, status=WorkStatus.SERVER_REMOVED, now=at(2)
            )
            assert removed.status is WorkStatus.SERVER_REMOVED
            with pytest.raises(ValueError):
                store.create_pending_work("bogus", "k", {}, now=T0)
            with pytest.raises(ValueError):
                store.create_pending_work("delete", "k2", {}, status="queued", now=T0)
            with pytest.raises(ValueError):
                store.create_pending_work("delete", "", {}, now=T0)
            with pytest.raises(TypeError):
                store.create_pending_work("delete", "k3", ["not", "mapping"], now=T0)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.create_pending_work("delete", "k4", {"bad": object()}, now=T0)
            with pytest.raises(TypeError):
                store.create_pending_work("delete", "k5", {"bad": {1, 2}}, now=T0)
            # Failed validations created nothing.
            assert [w.dedupe_key for w in store.list_pending_work()] == ["k-empty", "k-done", "k-removed"]
            # Non-string dedupe key.
            with pytest.raises(TypeError):
                store.create_pending_work("delete", 123, {}, now=T0)  # type: ignore[arg-type]

    def test_update_pending_work_sentinel_semantics(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            row, _ = store.create_pending_work(
                "delete", "d1", {"video_id": "v1"}, now=T0
            )
            # No optional args: only updated_at bumps; omitted fields unchanged.
            same = store.update_pending_work(row.id, now=at(1))
            assert same.payload == {"video_id": "v1"}
            assert same.status is WorkStatus.PENDING
            assert same.last_error is None
            assert same.run_id is None
            assert same.attempts == 0
            assert same.created_at == T0
            assert same.updated_at == at(1)
            # payload replaces; omitted last_error stays None.
            r = store.update_pending_work(row.id, payload={"video_id": "v1", "stage": "cleanup"}, now=at(2))
            assert r.payload == {"video_id": "v1", "stage": "cleanup"}
            assert r.last_error is None
            # last_error set while payload/status/run_id untouched.
            r = store.update_pending_work(row.id, last_error="quarantine failed", now=at(3))
            assert r.last_error == "quarantine failed"
            assert r.payload == {"video_id": "v1", "stage": "cleanup"}
            assert r.status is WorkStatus.PENDING
            assert r.attempts == 0
            # bump_attempts only.
            r = store.update_pending_work(row.id, bump_attempts=True, now=at(4))
            assert r.attempts == 1
            assert r.last_error == "quarantine failed"
            r = store.update_pending_work(row.id, bump_attempts=True, now=at(5))
            assert r.attempts == 2
            assert r.last_error == "quarantine failed"  # still untouched
            # status changes without touching last_error.
            r = store.update_pending_work(row.id, status=WorkStatus.SERVER_REMOVED, now=at(6))
            assert r.status is WorkStatus.SERVER_REMOVED
            assert r.last_error == "quarantine failed"
            assert r.attempts == 2
            r = store.update_pending_work(row.id, status="done", now=at(7))
            assert r.status is WorkStatus.DONE
            # run_id set/replaced/cleared; last_error cleared explicitly with None.
            r = store.update_pending_work(row.id, run_id="run-42", now=at(8))
            assert r.run_id == "run-42"
            assert r.last_error == "quarantine failed"
            r = store.update_pending_work(row.id, last_error=None, now=at(9))
            assert r.last_error is None
            assert r.run_id == "run-42"
            r = store.update_pending_work(row.id, run_id="run-43", now=at(10))
            assert r.run_id == "run-43"
            r = store.update_pending_work(row.id, run_id=None, now=at(11))
            assert r.run_id is None
            # Empty-string last_error is stored explicitly (distinct from None clear).
            r = store.update_pending_work(row.id, last_error="", now=at(12))
            assert r.last_error == ""
            r = store.update_pending_work(row.id, last_error=None, now=at(13))
            assert r.last_error is None
            # payload=None clears to {}.
            r = store.update_pending_work(row.id, payload=None, now=at(14))
            assert r.payload == {}
            # bump_attempts=False leaves attempts alone; UNSET payload/status leave them alone.
            r = store.update_pending_work(row.id, payload=UNSET, status=UNSET, last_error=UNSET, run_id=UNSET, bump_attempts=False, now=at(15))
            assert r.attempts == 2
            assert r.last_error is None
            assert r.status is WorkStatus.DONE
            assert r.payload == {}
            assert r.run_id is None
            assert r.created_at == T0
            assert r.updated_at == at(15)
            # Combined update in one call.
            r = store.update_pending_work(
                row.id,
                payload={"stage": "requeue"},
                status=WorkStatus.PENDING,
                last_error="retry queued",
                run_id="run-44",
                bump_attempts=True,
                now=at(16),
            )
            assert r.payload == {"stage": "requeue"}
            assert r.status is WorkStatus.PENDING
            assert r.last_error == "retry queued"
            assert r.run_id == "run-44"
            assert r.attempts == 3
            assert r.created_at == T0
            assert r.updated_at == at(16)
            # State is persisted and readable.
            assert store.get_pending_work(WorkKind.DELETE, "d1") == r
            assert store.integrity_check() == []

    def test_update_pending_work_errors_leave_row_unchanged(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            row, _ = store.create_pending_work("delete", "d1", {"a": 1}, now=T0)
            with pytest.raises(StateError):
                store.update_pending_work(999, payload={"b": 2}, now=at(1))
            with pytest.raises(ValueError):
                store.update_pending_work(row.id, status="bogus", now=at(1))
            with pytest.raises(ValueError):
                store.update_pending_work(row.id, status=None, now=at(1))
            with pytest.raises(TypeError):
                store.update_pending_work(row.id, last_error=123, now=at(1))  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.update_pending_work(row.id, run_id=123, now=at(1))  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.update_pending_work(row.id, payload=["x"], now=at(1))  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                store.update_pending_work(row.id, payload={"x": object()}, now=at(1))
            with pytest.raises(TypeError):
                store.update_pending_work("not-an-int", payload={}, now=at(1))  # type: ignore[arg-type]
            assert store.get_pending_work("delete", "d1") == row
            assert store.get_pending_work("delete", "d1").updated_at == T0

    def test_delete_pending_work(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            a, _ = store.create_pending_work("delete", "a", {"n": 1}, now=T0)
            b, _ = store.create_pending_work("delete", "b", {"n": 2}, now=T0)
            sync_row = store.request_sync(requested_by="spoticheck", now=T0)
            store.delete_pending_work(a.id)
            assert store.get_pending_work("delete", "a") is None
            assert store.get_pending_work("delete", "b") == b
            assert store.get_pending_work("sync_request", "sync") == sync_row
            store.delete_pending_work(a.id)  # idempotent
            store.delete_pending_work(999)
            with pytest.raises(TypeError):
                store.delete_pending_work("x")  # type: ignore[arg-type]
            assert [w.id for w in store.list_pending_work()] == [b.id, sync_row.id]
            assert store.integrity_check() == []


# ===========================================================================
# Publish journal
# ===========================================================================


class TestPublishJournal:
    def test_record_before_item_get_list_replace_delete(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_publish_journal("v1", "Artist/Album/Track.opus", "run-1", now=T0)
            # Journal may precede item creation and is standalone.
            assert store.get_item("v1") is None
            entry = store.get_publish_journal("v1")
            assert entry == PublishJournalEntry(
                video_id="v1", relative_path="Artist/Album/Track.opus", run_id="run-1", created_at=T0, library_id="default"
            )
            assert entry.created_at.tzinfo is timezone.utc
            store.record_publish_journal("v2", "Artist\\Album\\Other.opus", "run-1", now=at(1))
            assert store.get_publish_journal("v2").relative_path == "Artist/Album/Other.opus"
            listed = store.list_publish_journal()
            assert [(e.video_id, e.run_id, e.created_at) for e in listed] == [("v1", "run-1", T0), ("v2", "run-1", at(1))]
            # A second record for the same video replaces path/run/created_at.
            store.record_publish_journal("v1", "Artist/Album/Final.opus", "run-2", now=at(2))
            replaced = store.get_publish_journal("v1")
            assert replaced.relative_path == "Artist/Album/Final.opus"
            assert replaced.run_id == "run-2"
            assert replaced.created_at == at(2)
            assert len(store.list_publish_journal()) == 2
            store.delete_publish_journal("v1")
            assert store.get_publish_journal("v1") is None
            store.delete_publish_journal("v1")  # idempotent
            store.delete_publish_journal("never")
            assert [e.video_id for e in store.list_publish_journal()] == ["v2"]
            assert store.integrity_check() == []

    def test_journal_validation(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            for bad in ("", "   ", "/abs/x.opus", "../escape.opus", "C:\\x.opus", "a/../b.opus"):
                with pytest.raises(UnsafePathError):
                    store.record_publish_journal("v1", bad, "run-1", now=T0)
            with pytest.raises(ValueError):
                store.record_publish_journal("v1", "A/x.opus", "", now=T0)
            with pytest.raises(ValueError):
                store.record_publish_journal("v1", "A/x.opus", "   ", now=T0)
            with pytest.raises(ValueError):
                store.record_publish_journal("", "A/x.opus", "run-1", now=T0)
            with pytest.raises(ValueError):
                store.get_publish_journal("")
            assert store.list_publish_journal() == []
            store.record_publish_journal("v1", "A/x.opus", "run-1", now=T0)
            with pytest.raises(UnsafePathError):
                store.record_publish_journal("v1", "../evil.opus", "run-2", now=at(1))
            # Failed replacement leaves the prior journal entry untouched.
            entry = store.get_publish_journal("v1")
            assert entry.relative_path == "A/x.opus" and entry.run_id == "run-1"

    def test_delete_item_does_not_touch_journal_but_record_ready_can(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_publish_journal("v1", "A/v1.opus", "run-1", now=T0)
            store.record_publish_journal("v2", "A/v2.opus", "run-1", now=T0)
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0, delete_journal=False)
            assert store.get_publish_journal("v1") is not None
            store.record_ready("v1", local("v1", "A/v1.opus"), now=at(1), delete_journal=True)
            assert store.get_publish_journal("v1") is None
            store.record_publish_journal("v1", "A/v1.opus", "run-2", now=at(2))
            store.delete_item("v1")
            assert store.get_publish_journal("v1") is not None  # delete_item only cascades local file/tombstone
            assert store.get_publish_journal("v2") is not None


# ===========================================================================
# Integrity checks
# ===========================================================================


class TestIntegrityCheck:
    def test_healthy_store_returns_empty_after_rich_operations(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            assert store.integrity_check() == []
            store.record_ready("ready", local("ready", "A/ready.opus", size_bytes=1), now=T0)
            store.record_ready("missing", local("missing", "A/missing.opus"), now=T0)
            store.record_missing("missing", now=at(1))
            store.record_unavailable("unavail", reason="private", message="gone", now=T0)
            store.record_retryable_failure(
                "retry", category="transient", message="429", attempt_count=1, next_retry_at=at(30), now=T0
            )
            store.record_local_failure("local", message="disk", now=T0)
            store.record_legacy("legacy", now=T0)
            store.record_tombstone("tomb", relative_path="A/tomb.opus", reason="del", now=T0)
            src = store.upsert_source(kind="playlist", youtube_id="PL1", url="https://x/1", title="T", now=T0)
            store.replace_source_members(src.id, ["ready", "missing"], now=T0)
            store.create_pending_work("delete", "d1", {"video_id": "tomb"}, now=T0)
            store.request_sync(requested_by="spoticheck", now=T0)
            store.record_publish_journal("new", "A/new.opus", "run-1", now=T0)
            store.set_meta("k", "v", now=T0)
            assert store.integrity_check() == []

    def test_catches_injected_foreign_key_violations(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
        path = db_path(root)
        raw = raw_conn(path, foreign_keys=False)
        try:
            raw_local(raw, "ghost", "Ghost/Track.opus")
            raw.execute(
                "INSERT INTO tombstones (library_id, video_id, relative_path, tombstoned_at, reason) VALUES ('default','ghost2','Ghost/T.opus',?, 'del')",
                (to_iso(T0),),
            )
            raw.execute("INSERT INTO source_members (source_id, position, video_id) VALUES (4242, 0, 'v1')")
        finally:
            raw.close()
        with StateStore.open(root, clock=lambda: T0) as store:
            issues = store.integrity_check()
            assert issues, "injected FK violations must be reported"
            text = "\n".join(issues)
            assert "foreign_key_check" in text
            assert "local_files" in text
            assert "tombstones" in text
            assert "source_members" in text
            # The healthy rows still read fine in the same store.
            assert store.get_item("v1").state is ItemState.READY
        # Read-only snapshots report the same corruption without touching the DB.
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            issues = ro.integrity_check()
            assert issues and "foreign_key_check" in "\n".join(issues)
        assert snapshot(root) == before

    def test_catches_injected_check_constraint_violations(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            src = store.upsert_source(kind="track", youtube_id="y1", url="https://x/1", title="T", now=T0)
            store.create_pending_work("delete", "d1", {}, now=T0)
        path = db_path(root)
        raw = raw_conn(path, ignore_checks=True)
        try:
            # Injected invalid rows that bypass the CHECK constraints.
            raw_item(raw, "badstate", "totally_invalid", attempt_count=-5)
            raw.execute("UPDATE library_items SET attempt_count = -3 WHERE video_id = 'v1'")
            raw.execute("UPDATE local_files SET relative_path = '../escaped.opus' WHERE video_id = 'v1'")
            raw.execute("UPDATE sources SET kind = 'video', active = 7 WHERE id = ?", (src.id,))
            raw.execute("UPDATE pending_control_work SET status = 'weird', attempts = -2 WHERE dedupe_key = 'd1'")
            raw.execute("UPDATE local_files SET artwork_embedded = 9 WHERE video_id = 'v1'")
        finally:
            raw.close()
        with StateStore.open(root, clock=lambda: T0) as store:
            issues = store.integrity_check()
            text = "\n".join(issues)
            for label in (
                "library_items.state",
                "library_items.attempt_count",
                "local_files.relative_path",
                "local_files.artwork_embedded",
                "sources.kind",
                "sources.active",
                "pending_control_work.status",
                "pending_control_work.attempts",
            ):
                assert label in text, f"expected constraint violation for {label}; got:\n{text}"
            # Schema integrity itself is still structurally fine; mapping the
            # invalid enum raises StateError instead of silently coercing.
            with pytest.raises(StateError):
                store.get_item("badstate")
            with pytest.raises(StateError):
                store.list_sources()

# ===========================================================================
# WAL / checkpoint behaviour
# ===========================================================================


class TestWalAndReopen:
    def test_rw_wal_sidecar_exists_while_open_and_checkpoint_on_close(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        path = db_path(root)
        store = StateStore.open(root, clock=lambda: T0)
        try:
            store.record_ready("v1", local("v1", "A/v1.opus", size_bytes=5), now=T0)
            wal = Path(str(path) + "-wal")
            assert wal.exists()
            assert wal.stat().st_size > 0
            assert store.connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        finally:
            store.close()
        # Clean close truncated the WAL and removed the sidecar files.
        assert not Path(str(path) + "-wal").exists()
        assert not Path(str(path) + "-shm").exists()
        assert path.is_file() and path.stat().st_size > 0
        # A read-only reopen now succeeds and sees the committed data.
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.is_new is False
            assert ro.in_memory is True
            assert ro.writable is True
            assert ro.read_only is True
            assert ro.db_path == path
            assert ro.get_item("v1").state is ItemState.READY
            assert ro.get_local_file("v1").size_bytes == 5
        assert snapshot(root) == before

    def test_repeated_rw_open_close_cycles_work(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        for cycle in range(3):
            with StateStore.open(root, clock=lambda: T0) as store:
                store.record_ready(f"v{cycle}", local(f"v{cycle}", f"A/v{cycle}.opus"), now=at(cycle))
                assert store.is_new is (cycle == 0)
            assert not Path(str(db_path(root)) + "-wal").exists()
            assert not Path(str(db_path(root)) + "-shm").exists()
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert [i.video_id for i in ro.list_items()] == ["v0", "v1", "v2"]
            assert ro.legacy_imported is None

    def test_read_only_fails_closed_on_nonempty_wal(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        path = db_path(root)
        writer = StateStore.open(root, clock=lambda: T0)
        try:
            writer.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            wal = Path(str(path) + "-wal")
            assert wal.exists() and wal.stat().st_size > 0
            with pytest.raises(StateError) as excinfo:
                StateStore.open(root, read_only=True, clock=lambda: T0)
            message = str(excinfo.value).lower()
            assert "wal" in message
            assert "checkpoint" in message
            # No read-only side effects appeared while the writer is live.
            assert writer.get_item("v1").state is ItemState.READY
        finally:
            writer.close()
        assert not Path(str(path) + "-wal").exists()
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.get_item("v1").state is ItemState.READY

    def test_read_only_fails_closed_on_stray_nonempty_wal_file(self, tmp_path: Path) -> None:
        root, path = fresh_db(tmp_path)
        wal = Path(str(path) + "-wal")
        wal.write_bytes(b"not-empty-wal-garbage")
        before = snapshot(root)
        with pytest.raises(StateError, match="WAL"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before

    def test_empty_wal_sidecar_allowed_and_ignored(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
        path = db_path(root)
        wal = Path(str(path) + "-wal")
        wal.write_bytes(b"")
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.is_new is False
            assert ro.get_item("v1").state is ItemState.READY
        assert snapshot(root) == before


# ===========================================================================
# Read-only snapshot / in-memory simulation
# ===========================================================================


class TestReadOnlySnapshot:
    def _populate(self, root: Path) -> None:
        with StateStore.open(root, clock=lambda: T0) as store:
            store.set_meta(LEGACY_IMPORTED_META_KEY, to_iso(T0), now=T0)
            store.set_meta("custom", "value", now=T0)
            store.record_ready("ready1", local("ready1", "Artist/Album/Ready.opus", size_bytes=10), now=T0)
            store.record_ready("ready2", local("ready2", "Artist/Album/Two.opus", size_bytes=20), now=T0)
            store.record_missing("ready2", now=at(1))
            store.record_unavailable("unavail", reason="private", message="gone", now=T0)
            store.record_retryable_failure(
                "retry", category="transient", message="429", attempt_count=2, next_retry_at=at(60), now=T0
            )
            store.record_local_failure("local", message="disk full", now=T0)
            store.record_legacy("legacy-bare", now=T0)
            store.record_tombstone("tomb", relative_path="Artist/Album/Tomb.opus", reason="navidrome_delete", now=at(1))
            src = store.upsert_source(
                kind="playlist", youtube_id="PL1", url="https://music.youtube.com/playlist?list=PL1", title="Road Trip",
                config={"shuffle": False}, now=T0,
            )
            store.replace_source_members(src.id, ["ready1", "missing-video", "ready2", "tomb"], now=at(2))
            store.create_pending_work("delete", "delete:Artist/Album/Tomb.opus", {"video_id": "tomb", "path": "Artist/Album/Tomb.opus"}, now=at(3))
            store.request_sync(requested_by="spoticheck", now=at(4))
            store.record_publish_journal("inflight", "Artist/Album/Inflight.opus", "run-1", now=at(5))

    def test_read_only_absent_db_is_pure_memory_simulation(self, tmp_path: Path) -> None:
        root = tmp_path / "missing-root"
        with StateStore.open(root, read_only=True, clock=lambda: T0) as store:
            assert store.read_only is True
            assert store.in_memory is True
            assert store.writable is True
            assert store.is_new is True
            assert store.db_path is None
            assert store.get_meta("x") is None
            assert store.legacy_imported is None
            assert store.list_items() == []
            assert store.integrity_check() == []
            # In-memory simulation allows every write; nothing hits disk.
            store.set_meta("m", "v", now=T0)
            store.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
            store.record_legacy("v2", now=T0)
            store.record_unavailable("v3", reason="private", now=T0)
            store.record_tombstone("v4", relative_path="A/v4.opus", reason="del", now=T0)
            src = store.upsert_source(kind="track", youtube_id="y1", url="https://x/1", title="T", now=T0)
            store.replace_source_members(src.id, ["v1"], now=T0)
            store.create_pending_work("delete", "d1", {"video_id": "v1"}, now=T0)
            store.request_sync(requested_by="spoticheck", now=T0)
            assert store.consume_pending_sync_requests(run_id="r1", now=T0) == 1
            store.record_publish_journal("v5", "A/v5.opus", "run-1", now=T0)
            assert [i.video_id for i in store.list_items()] == ["v1", "v2", "v3", "v4"]
            assert store.get_meta("m") == "v"
            assert store.integrity_check() == []
            assert store.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert not root.exists()
        # A new read-only open starts from scratch again.
        with StateStore.open(root, read_only=True, clock=lambda: T0) as fresh:
            assert fresh.is_new is True
            assert fresh.list_items() == []
            assert fresh.get_meta("m") is None
        assert not root.exists()

    def test_read_only_existing_snapshot_attributes_and_reads(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        self._populate(root)
        path = db_path(root)
        before = snapshot(root)
        assert not Path(str(path) + "-wal").exists()
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.read_only is True
            assert ro.in_memory is True
            assert ro.writable is True
            assert ro.is_new is False
            assert ro.db_path == path
            assert ro.legacy_imported == to_iso(T0)
            assert ro.legacy_imported_at == to_iso(T0)
            assert ro.get_meta("custom") == "value"
            items = {i.video_id: i for i in ro.list_items()}
            assert items["ready1"].state is ItemState.READY
            assert items["ready2"].state is ItemState.MISSING
            assert items["unavail"].unavailable_reason == "private"
            assert items["retry"].attempt_count == 2 and items["retry"].next_retry_at == at(60)
            assert items["local"].last_error == "disk full"
            assert items["legacy-bare"].state is ItemState.LEGACY
            assert items["tomb"].state is ItemState.TOMBSTONED
            assert ro.get_local_file("ready1").size_bytes == 10
            assert ro.get_local_file("ready2").relative_path == "Artist/Album/Two.opus"
            assert ro.get_local_file("unavail") is None
            assert ro.get_local_file("tomb") is None
            assert ro.get_tombstone("tomb").relative_path == "Artist/Album/Tomb.opus"
            assert [t.video_id for t in ro.list_tombstones()] == ["tomb"]
            src = ro.find_source_by_url("https://music.youtube.com/playlist?list=PL1")
            assert src.youtube_id == "PL1" and src.title == "Road Trip" and src.config == {"shuffle": False}
            assert [(m.position, m.video_id) for m in ro.get_source_members(src.id)] == [
                (0, "ready1"), (1, "missing-video"), (2, "ready2"), (3, "tomb"),
            ]
            pending = {w.dedupe_key: w for w in ro.list_pending_work()}
            assert pending["delete:Artist/Album/Tomb.opus"].payload["video_id"] == "tomb"
            assert pending["sync"].status is WorkStatus.PENDING
            assert ro.count_pending_sync_requests() == 1
            assert [e.video_id for e in ro.list_publish_journal()] == ["inflight"]
            assert ro.integrity_check() == []
        assert snapshot(root) == before

    def test_read_only_simulation_writes_all_go_to_memory_and_are_discarded(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        self._populate(root)
        path = db_path(root)
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: at(100)) as ro:
            # Simulate reconciliation/tombstones/legacy import/control work on the working copy.
            ro.record_missing("ready1", now=at(101))
            ro.record_ready("ready2", local("ready2", "Artist/Album/Two-repaired.opus", size_bytes=21), now=at(102))
            ro.record_tombstone("ready1", relative_path=None, reason="navidrome_delete", now=at(103))
            ro.delete_item("legacy-bare")
            ro.record_legacy("new-legacy", now=at(104))
            ro.record_unavailable("new-unavail", reason="private", message="gone", now=at(105))
            ro.record_ready("sim-new", local("sim-new", "New/Sim.opus"), now=at(106))
            ro.record_publish_journal("sim-new", "New/Sim.opus", "run-sim", now=at(106))
            ro.set_meta("custom", "simulated", now=at(107))
            ro.set_meta("legacy_archive_imported_at", to_iso(at(107)), now=at(107))
            src = ro.find_source_by_url("https://music.youtube.com/playlist?list=PL1")
            ro.replace_source_members(src.id, ["ready2", "sim-new"], now=at(108))
            ro.set_source_active(src.id, False, now=at(109))
            ro.request_sync(requested_by="forcesync", now=at(110))
            assert ro.consume_pending_sync_requests(run_id="run-sim", now=at(111)) == 1
            work = ro.get_pending_work("delete", "delete:Artist/Album/Tomb.opus")
            ro.update_pending_work(work.id, status=WorkStatus.DONE, run_id="run-sim", last_error=None, bump_attempts=True, now=at(112))
            ro.delete_publish_journal("inflight")
            # Observe simulated state.
            items = {i.video_id: i for i in ro.list_items()}
            assert "legacy-bare" not in items
            assert items["ready1"].state is ItemState.TOMBSTONED
            assert items["ready2"].state is ItemState.READY
            assert items["ready2"].state_changed_at == at(102)
            assert [t.video_id for t in ro.list_tombstones()] == ["ready1", "tomb"]
            assert ro.get_local_file("ready2").relative_path == "Artist/Album/Two-repaired.opus"
            assert ro.get_local_file("ready1") is None
            assert ro.get_meta("custom") == "simulated"
            assert ro.get_source(src.id).active is False
            assert [m.video_id for m in ro.get_source_members(src.id)] == ["ready2", "sim-new"]
            assert ro.get_publish_journal("inflight") is None
            assert ro.get_publish_journal("sim-new") is not None
            assert ro.get_pending_work(WorkKind.SYNC_REQUEST, "sync").status is WorkStatus.DONE
            assert ro.count_pending_sync_requests() == 0
            assert ro.integrity_check() == []
            # Nothing written to disk while the read-only store is open.
            assert snapshot(root) == before
        # After close, disk remains exactly as before.
        assert snapshot(root) == before
        # Reopening read-only discards every simulated change.
        with StateStore.open(root, read_only=True, clock=lambda: at(200)) as again:
            assert again.is_new is False
            assert again.legacy_imported == to_iso(T0)
            items = {i.video_id: i for i in again.list_items()}
            assert items["ready1"].state is ItemState.READY
            assert items["ready2"].state is ItemState.MISSING
            assert "legacy-bare" in items and items["legacy-bare"].state is ItemState.LEGACY
            assert "sim-new" not in items and "new-legacy" not in items and "new-unavail" not in items
            assert [t.video_id for t in again.list_tombstones()] == ["tomb"]
            assert again.get_local_file("ready2").relative_path == "Artist/Album/Two.opus"
            assert again.get_meta("custom") == "value"
            assert again.count_pending_sync_requests() == 1
            assert again.get_publish_journal("inflight") is not None
            src = again.find_source_by_url("https://music.youtube.com/playlist?list=PL1")
            assert src.active is True
            assert [(m.position, m.video_id) for m in again.get_source_members(src.id)] == [
                (0, "ready1"), (1, "missing-video"), (2, "ready2"), (3, "tomb"),
            ]
            assert again.integrity_check() == []
        assert snapshot(root) == before

    def test_read_only_simulation_changes_do_not_leak_into_rw_reopen(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        with StateStore.open(root, clock=lambda: T0) as rw:
            rw.record_ready("v1", local("v1", "A/v1.opus"), now=T0)
        with StateStore.open(root, read_only=True, clock=lambda: at(10)) as ro:
            ro.record_tombstone("v1", relative_path=None, reason="del", now=at(11))
            ro.record_ready("v2", local("v2", "A/v2.opus"), now=at(12))
            ro.set_meta("sim", "yes", now=at(13))
        with StateStore.open(root, clock=lambda: at(20)) as rw:
            assert rw.get_item("v1").state is ItemState.READY
            assert rw.get_item("v2") is None
            assert rw.get_meta("sim") is None
            assert rw.list_tombstones() == []
            assert [f.video_id for f in rw.list_local_files()] == ["v1"]

    def test_read_only_legacy_imported_comes_from_copied_meta(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        with StateStore.open(root, clock=lambda: T0) as store:
            store.record_legacy("old", now=T0)
        with StateStore.open(root, read_only=True, clock=lambda: at(1)) as ro:
            assert ro.legacy_imported is None
            ro.set_meta(LEGACY_IMPORTED_META_KEY, to_iso(at(1)), now=at(1))
            assert ro.legacy_imported == to_iso(at(1))
        with StateStore.open(root, read_only=True, clock=lambda: at(2)) as ro:
            assert ro.legacy_imported is None
            ro.record_legacy("new", now=at(2))
            ro.set_meta(LEGACY_IMPORTED_META_KEY, to_iso(at(2)), now=at(2))
            assert ro.legacy_imported == to_iso(at(2))
            assert [i.video_id for i in ro.list_items()] == ["new", "old"]
        with StateStore.open(root, clock=lambda: at(3)) as rw:
            assert rw.legacy_imported is None
            assert [i.video_id for i in rw.list_items()] == ["old"]

    def test_read_only_empty_db_file_counts_as_new_and_is_not_modified(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        control = root / ".ytm-sync"
        control.mkdir(parents=True)
        path = control / STATE_DB_FILENAME
        path.write_bytes(b"")
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.read_only is True and ro.in_memory is True and ro.writable is True
            assert ro.is_new is True
            assert ro.db_path is None
            ro.set_meta("m", "v", now=T0)
            ro.record_ready("v1", local("v1"), now=T0)
            assert ro.get_item("v1").state is ItemState.READY
            assert ro.legacy_imported is None
        assert snapshot(root) == before
        assert path.read_bytes() == b""
        # Reopen read-write treats the empty file as new and initialises it.
        with StateStore.open(root, clock=lambda: T0) as rw:
            assert rw.is_new is True
            rw.record_ready("v1", local("v1"), now=T0)
        assert path.stat().st_size > 0

    def test_read_only_existing_with_empty_control_dir_root_missing_db(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        (root / ".ytm-sync").mkdir(parents=True)
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert ro.in_memory is True and ro.is_new is True and ro.db_path is None
            ro.record_ready("v1", local("v1"), now=T0)
            assert ro.get_item("v1") is not None
        assert snapshot(root) == before


class TestReadOnlyFailClosed:
    def test_read_only_rejects_foreign_sqlite_database(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        control = root / ".ytm-sync"
        control.mkdir(parents=True)
        path = control / STATE_DB_FILENAME
        raw = sqlite3.connect(str(path))
        raw.execute("CREATE TABLE not_ytm (x INTEGER)")
        raw.execute("INSERT INTO not_ytm VALUES (1)")
        raw.commit()
        raw.close()
        before = snapshot(root)
        with pytest.raises(StateError, match="not a ytm-sync state database"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before

    def test_read_write_rejects_foreign_sqlite_database_without_clobbering(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        control = root / ".ytm-sync"
        control.mkdir(parents=True)
        path = control / STATE_DB_FILENAME
        raw = sqlite3.connect(str(path))
        raw.execute("CREATE TABLE not_ytm (x INTEGER)")
        raw.execute("INSERT INTO not_ytm VALUES (1)")
        raw.commit()
        raw.close()
        with pytest.raises(StateError, match="not a ytm-sync state database"):
            StateStore.open(root, clock=lambda: T0)
        check = sqlite3.connect(str(path))
        try:
            assert check.execute("SELECT x FROM not_ytm").fetchall() == [(1,)]
            tables = {r[0] for r in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert "not_ytm" in tables
            assert "library_items" not in tables
        finally:
            check.close()

    def test_read_only_rejects_corrupt_database_file_without_modifying_it(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        control = root / ".ytm-sync"
        control.mkdir(parents=True)
        path = control / STATE_DB_FILENAME
        path.write_bytes(b"this is definitely not a sqlite database\x00" * 4)
        before = snapshot(root)
        with pytest.raises(StateError):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before

    def test_read_write_rejects_corrupt_database_file(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        control = root / ".ytm-sync"
        control.mkdir(parents=True)
        path = control / STATE_DB_FILENAME
        path.write_bytes(b"this is definitely not a sqlite database\x00" * 4)
        with pytest.raises(StateError):
            StateStore.open(root, clock=lambda: T0)

    def test_newer_schema_version_still_rejected_in_both_modes(self, tmp_path: Path) -> None:
        root, path = fresh_db(tmp_path / "newer")
        raw = raw_conn(path)
        try:
            raw.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (99, 'future')")
        finally:
            raw.close()
        before = snapshot(root)
        with pytest.raises(StateError, match="newer than supported"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before
        with pytest.raises(StateError, match="newer than supported"):
            StateStore.open(root, clock=lambda: T0)
        assert snapshot(root) == before

    def test_inconsistent_ancient_schema_version_fails_closed(self, tmp_path: Path) -> None:
        # A v2-shaped DB that claims version 0 cannot be migrated (v1 tables already
        # exist), so both modes fail closed with StateError instead of guessing.
        root, path = fresh_db(tmp_path / "ancient")
        raw = raw_conn(path)
        try:
            raw.execute("DELETE FROM schema_migrations")
            raw.execute("INSERT INTO schema_migrations (version, applied_at) VALUES (0, 'ancient')")
        finally:
            raw.close()
        before = snapshot(root)
        with pytest.raises(StateError):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before
        with pytest.raises(StateError):
            StateStore.open(root, clock=lambda: T0)
        assert db_versions(path) == [0]  # failed read-write open did not record any migration

    def test_read_only_rejects_missing_replaygain_table_on_v2_database(self, tmp_path: Path) -> None:
        root, path = fresh_db(tmp_path)
        raw = raw_conn(path)
        try:
            raw.execute("DROP TABLE replaygain_files")
        finally:
            raw.close()
        before = snapshot(root)
        with pytest.raises(StateError, match="missing required tables"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before
        with pytest.raises(StateError, match="missing required tables"):
            StateStore.open(root, clock=lambda: T0)
        assert snapshot(root) == before

    def test_read_only_rejects_unversioned_state_database(self, tmp_path: Path) -> None:
        root, path = fresh_db(tmp_path)
        raw = raw_conn(path)
        try:
            raw.execute("DELETE FROM schema_migrations")
        finally:
            raw.close()
        before = snapshot(root)
        with pytest.raises(StateError, match="no recorded schema version"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before

    def test_read_only_rejects_missing_required_table(self, tmp_path: Path) -> None:
        root, path = fresh_db(tmp_path)
        raw = raw_conn(path)
        try:
            raw.execute("PRAGMA foreign_keys=OFF")
            raw.execute("DROP TABLE publish_journal")
        finally:
            raw.close()
        before = snapshot(root)
        with pytest.raises(StateError, match="missing required tables"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before


# ===========================================================================
# Schema v2: incremental ReplayGain ledger
# ===========================================================================


class TestReplaygainSchemaConstraints:
    def test_raw_roundtrip_pk_and_no_foreign_key(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            insert_sql = (
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status, scanned_at, last_error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)"
            )
            # External/extra files need no library item or local file row (no FK).
            conn.execute(insert_sql, ("default", "Artist/Album/Track.opus", 10, 111, "ok", None, None))
            conn.execute(insert_sql, ("default", "External/loose.flac", 0, 0, "failed", to_iso(T0), "scan failed"))
            # PK(library_id, relative_path): duplicate within a library fails, other library allowed.
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(insert_sql, ("default", "Artist/Album/Track.opus", 11, 222, "ok", None, None))
            conn.execute(insert_sql, ("other", "Artist/Album/Track.opus", 11, 222, "ok", None, None))
            assert conn.execute("SELECT COUNT(*) FROM replaygain_files").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM library_items").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM local_files").fetchone()[0] == 0
            assert conn.execute("PRAGMA foreign_key_list('replaygain_files')").fetchall() == []
        finally:
            conn.close()

    @pytest.mark.parametrize("status", ["", "OK", "okay", "done", "failed ", "weird"])
    def test_invalid_status_rejected_by_schema(self, tmp_path: Path, status: str) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default','A/x.opus',1,1,?)",
                    (status,),
                )
            assert conn.execute("SELECT COUNT(*) FROM replaygain_files").fetchone()[0] == 0
        finally:
            conn.close()

    def test_status_ok_and_failed_accepted(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            for index, status in enumerate(("ok", "failed")):
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default',?,1,1,?)",
                    (f"A/{index}.opus", status),
                )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default','A/null.opus',1,1,NULL)"
                )
            assert conn.execute("SELECT COUNT(*) FROM replaygain_files").fetchone()[0] == 2
        finally:
            conn.close()

    @pytest.mark.parametrize("size_bytes", [-1, -100])
    def test_negative_size_rejected_by_schema(self, tmp_path: Path, size_bytes: int) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default','A/x.opus',?,1,'ok')",
                    (size_bytes,),
                )
        finally:
            conn.close()

    def test_not_null_and_primary_key_columns_enforced(self, tmp_path: Path) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            bad_rows = [
                ("default", "A/x.opus", "NULL", "1", "'ok'"),
                ("default", "A/x.opus", "1", "NULL", "'ok'"),
                ("default", "A/x.opus", "1", "1", "NULL"),
                ("NULL", "A/x.opus", "1", "1", "'ok'"),
                ("default", "NULL", "1", "1", "'ok'"),
            ]
            for library_id, rel, size, mtime, status in bad_rows:
                lib_sql = "NULL" if library_id == "NULL" else "?"
                rel_sql = "NULL" if rel == "NULL" else "?"
                params = tuple(v for v in (library_id, rel) if v != "NULL")
                with pytest.raises(sqlite3.IntegrityError):
                    conn.execute(
                        f"INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) "
                        f"VALUES ({lib_sql}, {rel_sql}, {size}, {mtime}, {status})",
                        params,
                    )
            # Explicit nullable columns accept NULL; zero file facts are valid.
            conn.execute(
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status, scanned_at, last_error) "
                "VALUES ('default','A/zero.opus',0,0,'ok',NULL,NULL)"
            )
            assert conn.execute("SELECT COUNT(*) FROM replaygain_files").fetchone()[0] == 1
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            "/abs/Track.opus",
            "../escape.opus",
            "a/../b.opus",
            "a/..",
            "..",
            ".",
            "C:\\Music\\Track.opus",
            "C:/Music/Track.opus",
            "c:Track.opus",
            "Artist\\Album\\Track.opus",
            "./Artist/Track.opus",
            "Artist/./Track.opus",
            "Artist//Album/Track.opus",
            "Artist/Album/Track.opus/",
        ],
    )
    def test_relative_path_check_rejects_unsafe(self, tmp_path: Path, bad_path: str) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default',?,1,1,'ok')",
                    (bad_path,),
                )
            assert conn.execute("SELECT COUNT(*) FROM replaygain_files").fetchone()[0] == 0
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "good_path",
        [
            "Track.opus",
            "Artist/Album/Artist - Title.opus",
            "External/loose.flac",
            "...",
            ".hidden/Track.opus",
            "Artist/..hidden/Track.opus",
            "Artist/Album/Track (2).opus",
        ],
    )
    def test_valid_paths_accepted(self, tmp_path: Path, good_path: str) -> None:
        _, path = fresh_db(tmp_path)
        conn = raw_conn(path)
        try:
            conn.execute(
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) VALUES ('default',?,1,1,'ok')",
                (good_path,),
            )
            assert conn.execute("SELECT relative_path FROM replaygain_files").fetchone()[0] == good_path
        finally:
            conn.close()


class TestReplaygainLedger:
    def test_roundtrip_list_get_order_and_defaults(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files(
                [
                    ReplaygainRecord("B/two.opus", 20, 222),
                    ReplaygainRecord("A/one.opus", 10, 111, status="failed", last_error="rsgain exploded", scanned_at=at(5)),
                    ReplaygainRecord("Artist\\Album\\Three.opus", 0, 0, status=ReplaygainStatus.OK, scanned_at=None),
                ],
                now=T0,
            )
            rows = store.list_replaygain_files()
            assert [r.relative_path for r in rows] == ["A/one.opus", "Artist/Album/Three.opus", "B/two.opus"]
            by_path = {r.relative_path: r for r in rows}
            assert by_path["A/one.opus"] == ReplaygainRecord(
                "A/one.opus", 10, 111, status="failed", last_error="rsgain exploded", scanned_at=at(5)
            )
            assert by_path["B/two.opus"] == ReplaygainRecord("B/two.opus", 20, 222, scanned_at=T0)
            assert by_path["B/two.opus"].scanned_at == T0
            assert by_path["B/two.opus"].scanned_at.tzinfo is timezone.utc
            assert by_path["B/two.opus"].last_error is None
            assert by_path["B/two.opus"].status == ReplaygainStatus.OK
            assert by_path["B/two.opus"].status == "ok"
            assert by_path["B/two.opus"].library_id == "default"
            assert by_path["Artist/Album/Three.opus"].size_bytes == 0
            assert by_path["Artist/Album/Three.opus"].mtime_ns == 0
            # get normalises valid input and returns None for absent/unsafe input.
            assert store.get_replaygain_file("A/one.opus").status == "failed"
            assert store.get_replaygain_file("Artist\\Album\\Three.opus") == by_path["Artist/Album/Three.opus"]
            assert store.get_replaygain_file("Missing/none.opus") is None
            for bad in ("", "   ", "../escape.opus", "/abs/x.opus", "C:\\x.opus", "a/../b.opus"):
                assert store.get_replaygain_file(bad) is None
            assert store.integrity_check() == []
            assert store.list_items() == []  # ledger is independent of library items

    def test_upsert_conflict_replaces_all_fields_and_ok_forces_no_error(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files([ReplaygainRecord("A/x.opus", 10, 111)], now=T0)
            initial = store.get_replaygain_file("A/x.opus")
            assert initial == ReplaygainRecord("A/x.opus", 10, 111, scanned_at=T0)
            # Replace every fact: ok -> failed with error and explicit scanned_at.
            store.update_replaygain_files(
                [ReplaygainRecord("A/x.opus", 12, 222, status=ReplaygainStatus.FAILED, last_error="scan failed", scanned_at=at(9))],
                now=at(10),
            )
            failed = store.get_replaygain_file("A/x.opus")
            assert failed == ReplaygainRecord(
                "A/x.opus", 12, 222, status="failed", last_error="scan failed", scanned_at=at(9)
            )
            assert failed.scanned_at == at(9)
            assert [r.relative_path for r in store.list_replaygain_files()] == ["A/x.opus"]
            # failed -> ok: stale error is forced to None; scanned_at None defaults to now.
            store.update_replaygain_files(
                [ReplaygainRecord("A/x.opus", 12, 333, status="ok", last_error="stale error", scanned_at=None)],
                now=at(20),
            )
            fixed = store.get_replaygain_file("A/x.opus")
            assert fixed == ReplaygainRecord("A/x.opus", 12, 333, status="ok", last_error=None, scanned_at=at(20))
            assert fixed.last_error is None
            assert fixed.status == "ok"
            # failed with default scanned_at -> now; empty error string normalises to None.
            store.update_replaygain_files(
                [ReplaygainRecord("A/x.opus", 99, 444, status="failed", last_error="")], now=at(30)
            )
            degraded = store.get_replaygain_file("A/x.opus")
            assert degraded == ReplaygainRecord("A/x.opus", 99, 444, status="failed", last_error=None, scanned_at=at(30))
            # Non-UTC aware scanned_at is stored/read as aware UTC.
            plus_two = timezone(timedelta(hours=2))
            scanned_local = datetime(2026, 1, 2, 5, 10, 0, tzinfo=plus_two)
            scanned_utc = scanned_local.astimezone(timezone.utc)
            store.update_replaygain_files(
                [ReplaygainRecord("TZ/x.opus", 1, 2, scanned_at=scanned_local)], now=at(40)
            )
            tz_row = store.get_replaygain_file("TZ/x.opus")
            assert tz_row.scanned_at == scanned_utc
            assert tz_row.scanned_at.tzinfo is timezone.utc
            raw_value = store.connection.execute(
                "SELECT scanned_at FROM replaygain_files WHERE relative_path = 'TZ/x.opus'"
            ).fetchone()[0]
            assert raw_value == to_iso(scanned_utc)
            assert store.integrity_check() == []

    def test_duplicate_upsert_paths_last_wins_after_normalisation(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files(
                [
                    ReplaygainRecord("A/x.opus", 1, 11, status="ok"),
                    ReplaygainRecord("B/y.opus", 2, 22, status="failed", last_error="boom"),
                    ReplaygainRecord("A\\x.opus", 3, 33, status="failed", last_error="last"),
                    ReplaygainRecord("./A//x.opus", 4, 44, status="ok", last_error="ignored", scanned_at=at(7)),
                ],
                now=at(5),
            )
            rows = store.list_replaygain_files()
            assert [r.relative_path for r in rows] == ["A/x.opus", "B/y.opus"]
            winner = store.get_replaygain_file("A/x.opus")
            assert winner == ReplaygainRecord("A/x.opus", 4, 44, status="ok", last_error=None, scanned_at=at(7))
            assert len(rows) == 2
            assert store.integrity_check() == []

    def test_prune_idempotent_and_upserts_apply_before_deletes(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files(
                [
                    ReplaygainRecord("A/one.opus", 1, 1),
                    ReplaygainRecord("A/two.opus", 2, 2),
                    ReplaygainRecord("B/three.opus", 3, 3),
                ],
                now=T0,
            )
            store.update_replaygain_files(delete_paths=["A/one.opus", "A/missing.opus"], now=at(1))
            assert [r.relative_path for r in store.list_replaygain_files()] == ["A/two.opus", "B/three.opus"]
            # Delete paths are normalised too; repeated deletes are idempotent.
            store.update_replaygain_files(delete_paths=["A\\two.opus", "A/two.opus"], now=at(2))
            assert [r.relative_path for r in store.list_replaygain_files()] == ["B/three.opus"]
            store.update_replaygain_files(delete_paths=["B/three.opus"], now=at(3))
            assert store.list_replaygain_files() == []
            store.update_replaygain_files(delete_paths=["never/existed.opus"], now=at(4))
            assert store.list_replaygain_files() == []
            # A path in both upserts and delete_paths ends up deleted (upserts then deletes).
            store.update_replaygain_files(
                [
                    ReplaygainRecord("C/four.opus", 4, 4),
                    ReplaygainRecord("D/five.opus", 5, 5),
                    ReplaygainRecord("E/six.opus", 6, 6, status="failed", last_error="boom"),
                ],
                delete_paths=["C/four.opus", "E/six.opus"],
                now=at(5),
            )
            assert store.list_replaygain_files() == [ReplaygainRecord("D/five.opus", 5, 5, scanned_at=at(5))]
            # Upserting an existing path + adding another, pruning a third in one call.
            store.update_replaygain_files(
                [
                    ReplaygainRecord("D/five.opus", 55, 555, status="ok"),
                    ReplaygainRecord("F/seven.opus", 7, 7),
                ],
                delete_paths=[],
                now=at(6),
            )
            store.update_replaygain_files(
                [ReplaygainRecord("D/five.opus", 555, 5555, status="failed", last_error="retry")],
                delete_paths=["F/seven.opus", "G/missing.opus"],
                now=at(7),
            )
            assert store.list_replaygain_files() == [
                ReplaygainRecord("D/five.opus", 555, 5555, status="failed", last_error="retry", scanned_at=at(7))
            ]
            # Empty call is a no-op; None arguments are treated as empty sequences.
            store.update_replaygain_files(now=at(8))
            store.update_replaygain_files(None, delete_paths=None, now=at(8))
            assert store.list_replaygain_files() == [
                ReplaygainRecord("D/five.opus", 555, 5555, status="failed", last_error="retry", scanned_at=at(7))
            ]
            assert store.integrity_check() == []

    def test_invalid_inputs_are_rejected_atomically(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files(
                [ReplaygainRecord("A/existing.opus", 10, 111, status="failed", last_error="old")], now=T0
            )
            before = store.list_replaygain_files()
            cases: list[tuple[object, type[BaseException]]] = [
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", -1, 2)], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, -2)], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", True, 2)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, True)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2.0, 2)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2.0)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, status="weird")], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, status="OK")], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, status="done")], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, status=123)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, last_error=123)], TypeError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, scanned_at="now")], TypeError),
                (
                    [ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", 2, 2, library_id="other")],
                    ValueError,
                ),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("../escape.opus", 2, 2)], UnsafePathError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("/abs.opus", 2, 2)], UnsafePathError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("", 2, 2)], UnsafePathError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("   ", 2, 2)], UnsafePathError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("C:\\x.opus", 2, 2)], UnsafePathError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/x.opus", 2**63, 2)], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/x.opus", 2, 2**63)], ValueError),
                ([ReplaygainRecord("A/new.opus", 1, 1), "not-a-record"], TypeError),
                ("not-a-sequence", TypeError),
                ({"A/x.opus": 1}, TypeError),
                (42, TypeError),
            ]
            for upserts, exc_type in cases:
                with pytest.raises(exc_type):
                    store.update_replaygain_files(upserts, now=at(5))  # type: ignore[arg-type]
                assert store.list_replaygain_files() == before
            # Invalid delete paths / delete-path containers also abort before any upsert applies.
            bad_deletes: list[tuple[object, type[BaseException]]] = [
                (["../escape.opus"], UnsafePathError),
                (["/abs.opus"], UnsafePathError),
                ([""], UnsafePathError),
                (["   "], UnsafePathError),
                (["C:\\x.opus"], UnsafePathError),
                (["A/ok.opus", "../escape.opus"], UnsafePathError),
                (123, TypeError),
                ([123], TypeError),
                ([None], TypeError),
                ("A/existing.opus", TypeError),  # a bare string is not a sequence of paths
                ({"A/existing.opus": True}, TypeError),  # mappings are not path sequences
            ]
            for delete_paths, exc_type in bad_deletes:
                with pytest.raises(exc_type):
                    store.update_replaygain_files(
                        [ReplaygainRecord("A/new.opus", 1, 1)], delete_paths=delete_paths, now=at(6)  # type: ignore[arg-type]
                    )
                assert store.list_replaygain_files() == before
            # Atomicity when a valid delete is mixed with an invalid upsert: nothing happens.
            with pytest.raises(ValueError):
                store.update_replaygain_files(
                    [ReplaygainRecord("A/new.opus", 1, 1), ReplaygainRecord("A/bad.opus", -1, 2)],
                    delete_paths=["A/existing.opus"],
                    now=at(7),
                )
            assert store.list_replaygain_files() == before
            assert store.integrity_check() == []

    def test_ledger_is_independent_of_library_items_and_local_files(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            # Ledger rows for paths that have no library item/local file at all.
            store.update_replaygain_files(
                [
                    ReplaygainRecord("External/loose.flac", 100, 1000),
                    ReplaygainRecord("Artist/Album/Track.opus", 10, 111, status="failed", last_error="bad"),
                ],
                now=T0,
            )
            assert store.list_items() == []
            assert store.list_local_files() == []
            assert store.integrity_check() == []
            # Publishing an item adds a local file but does not touch the ledger.
            store.record_ready("v1", local("v1", "Artist/Album/Track.opus", size_bytes=10), now=at(1))
            assert store.get_replaygain_file("Artist/Album/Track.opus").status == "failed"
            # Tombstoning/deleting the item removes local_files but keeps the ledger (no FK).
            store.record_tombstone("v1", relative_path=None, reason="del", now=at(2))
            assert store.get_local_file("v1") is None
            assert store.get_replaygain_file("Artist/Album/Track.opus") == ReplaygainRecord(
                "Artist/Album/Track.opus", 10, 111, status="failed", last_error="bad", scanned_at=T0
            )
            store.delete_item("v1")
            assert [r.relative_path for r in store.list_replaygain_files()] == [
                "Artist/Album/Track.opus",
                "External/loose.flac",
            ]
            assert store.integrity_check() == []

    def test_prune_after_file_change_keeps_unaffected_rows(self, tmp_path: Path) -> None:
        # Simulates maintenance: ok rows matching unchanged facts are kept; changed
        # paths are re-upserted; pruned paths are removed, all in one call.
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files(
                [
                    ReplaygainRecord("A/unchanged.opus", 10, 100),
                    ReplaygainRecord("A/changed.opus", 20, 200),
                    ReplaygainRecord("A/removed.opus", 30, 300),
                    ReplaygainRecord("A/failed.opus", 40, 400, status="failed", last_error="bad scan"),
                ],
                now=T0,
            )
            store.update_replaygain_files(
                [
                    ReplaygainRecord("A/changed.opus", 21, 201),
                    ReplaygainRecord("A/new.opus", 50, 500),
                    ReplaygainRecord("A/failed.opus", 41, 401, status="ok", last_error="stale"),
                ],
                delete_paths=["A/removed.opus"],
                now=at(60),
            )
            rows = store.list_replaygain_files()
            assert [r.relative_path for r in rows] == ["A/changed.opus", "A/failed.opus", "A/new.opus", "A/unchanged.opus"]
            by_path = {r.relative_path: r for r in rows}
            assert by_path["A/unchanged.opus"] == ReplaygainRecord("A/unchanged.opus", 10, 100, scanned_at=T0)
            assert by_path["A/changed.opus"] == ReplaygainRecord("A/changed.opus", 21, 201, scanned_at=at(60))
            assert by_path["A/new.opus"] == ReplaygainRecord("A/new.opus", 50, 500, scanned_at=at(60))
            assert by_path["A/failed.opus"] == ReplaygainRecord("A/failed.opus", 41, 401, scanned_at=at(60))
            assert store.get_replaygain_file("A/removed.opus") is None
            assert store.integrity_check() == []


class TestReplaygainReadOnly:
    def _seed_v2(self, root: Path) -> None:
        with StateStore.open(root, clock=lambda: T0) as rw:
            rw.record_ready("v1", local("v1", "A/v1.opus", size_bytes=10), now=T0)
            rw.update_replaygain_files(
                [
                    ReplaygainRecord("A/v1.opus", 10, 100),
                    ReplaygainRecord("External/e.opus", 20, 200, status="failed", last_error="bad", scanned_at=at(1)),
                ],
                now=T0,
            )

    def test_existing_v2_read_only_reads_and_simulates_without_disk_writes(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        self._seed_v2(root)
        before = snapshot(root)
        with StateStore.open(root, read_only=True, clock=lambda: at(50)) as ro:
            assert ro.read_only is True and ro.in_memory is True and ro.writable is True
            assert ro.is_new is False
            assert ro.list_replaygain_files() == [
                ReplaygainRecord("A/v1.opus", 10, 100, scanned_at=T0),
                ReplaygainRecord("External/e.opus", 20, 200, status="failed", last_error="bad", scanned_at=at(1)),
            ]
            assert ro.get_replaygain_file("External/e.opus").status == "failed"
            # Simulated incremental updates/prunes stay in the in-memory working copy.
            ro.update_replaygain_files(
                [
                    ReplaygainRecord("A/v1.opus", 11, 100, status="ok"),
                    ReplaygainRecord("New/n.opus", 30, 300),
                ],
                delete_paths=["External/e.opus"],
                now=at(50),
            )
            assert [r.relative_path for r in ro.list_replaygain_files()] == ["A/v1.opus", "New/n.opus"]
            assert ro.get_replaygain_file("External/e.opus") is None
            assert ro.get_replaygain_file("A/v1.opus") == ReplaygainRecord("A/v1.opus", 11, 100, scanned_at=at(50))
            assert ro.integrity_check() == []
            assert snapshot(root) == before
        assert snapshot(root) == before
        # Reopen read-only: original ledger, simulation discarded.
        with StateStore.open(root, read_only=True, clock=lambda: at(60)) as ro2:
            assert ro2.list_replaygain_files() == [
                ReplaygainRecord("A/v1.opus", 10, 100, scanned_at=T0),
                ReplaygainRecord("External/e.opus", 20, 200, status="failed", last_error="bad", scanned_at=at(1)),
            ]
        assert snapshot(root) == before
        # Read-write reopen also sees the original ledger.
        with StateStore.open(root, clock=lambda: at(70)) as rw:
            assert [r.relative_path for r in rw.list_replaygain_files()] == ["A/v1.opus", "External/e.opus"]
            assert rw.get_replaygain_file("A/v1.opus").size_bytes == 10
            assert rw.get_replaygain_file("External/e.opus").status == "failed"
            rw.update_replaygain_files([], delete_paths=["External/e.opus"], now=at(71))
            assert [r.relative_path for r in rw.list_replaygain_files()] == ["A/v1.opus"]

    def test_read_only_absent_db_ledger_is_memory_only(self, tmp_path: Path) -> None:
        root = tmp_path / "missing-root"
        with StateStore.open(root, read_only=True, clock=lambda: at(5)) as ro:
            assert ro.is_new is True and ro.in_memory is True and ro.writable is True
            assert ro.list_replaygain_files() == []
            ro.update_replaygain_files(
                [
                    ReplaygainRecord("External/x.flac", 10, 100),
                    ReplaygainRecord("Artist/Album/Track.opus", 20, 200, status="failed", last_error="boom"),
                ],
                now=at(5),
            )
            assert [r.relative_path for r in ro.list_replaygain_files()] == ["Artist/Album/Track.opus", "External/x.flac"]
            assert ro.get_replaygain_file("External/x.flac") == ReplaygainRecord("External/x.flac", 10, 100, scanned_at=at(5))
            ro.update_replaygain_files([ReplaygainRecord("External/x.flac", 11, 101)], delete_paths=["Artist/Album/Track.opus"], now=at(6))
            assert ro.list_replaygain_files() == [ReplaygainRecord("External/x.flac", 11, 101, scanned_at=at(6))]
            assert ro.integrity_check() == []
        assert not root.exists()
        with StateStore.open(root, read_only=True, clock=lambda: at(10)) as fresh:
            assert fresh.is_new is True
            assert fresh.list_replaygain_files() == []
        assert not root.exists()

    def test_ledger_simulation_under_active_audit_guard_touches_nothing(self, tmp_path: Path) -> None:
        from ytm_sync.adapters.fs import ReadOnlyAuditGuard

        root = tmp_path / "root"
        root.mkdir()
        self._seed_v2(root)
        before = snapshot(root)
        guard = ReadOnlyAuditGuard(active=False)
        try:
            guard.activate()
            with StateStore.open(root, read_only=True, clock=lambda: at(80)) as ro:
                ro.update_replaygain_files(
                    [
                        ReplaygainRecord("A/v1.opus", 10, 101, status="ok"),
                        ReplaygainRecord("A/v1.opus", 10, 102, status="failed", last_error="retry later"),
                        ReplaygainRecord("Artist/Album/Extra.opus", 77, 777),
                    ],
                    delete_paths=["External/e.opus"],
                    now=at(80),
                )
                rows = ro.list_replaygain_files()
                assert [r.relative_path for r in rows] == ["A/v1.opus", "Artist/Album/Extra.opus"]
                assert rows[0] == ReplaygainRecord("A/v1.opus", 10, 102, status="failed", last_error="retry later", scanned_at=at(80))
                assert ro.integrity_check() == []
                assert snapshot(root) == before
        finally:
            guard.deactivate()
        assert snapshot(root) == before
        with StateStore.open(root, read_only=True, clock=lambda: at(90)) as again:
            assert [r.relative_path for r in again.list_replaygain_files()] == ["A/v1.opus", "External/e.opus"]
            assert again.get_replaygain_file("A/v1.opus").mtime_ns == 100


class TestReplaygainMigration:
    def test_v1_fixture_really_is_v1(self, tmp_path: Path) -> None:
        root = make_v1_db(tmp_path)
        path = db_path(root)
        assert SCHEMA_VERSION == 2
        assert db_versions(path) == [1]
        tables = db_table_names(path)
        assert "library_items" in tables and "meta" in tables
        assert "replaygain_files" not in tables
        assert not (path.parent / (STATE_DB_FILENAME + "-wal")).exists()

    def test_read_write_existing_v1_applies_v2_preserving_data(self, tmp_path: Path) -> None:
        root = make_v1_db(tmp_path)
        path = db_path(root)
        with StateStore.open(root, clock=lambda: at(100)) as store:
            assert store.is_new is False
            assert store.read_only is False and store.in_memory is False and store.writable is True
            rows = store.connection.execute(
                "SELECT version, applied_at FROM schema_migrations ORDER BY version"
            ).fetchall()
            assert [tuple(row) for row in rows] == [(1, to_iso(T0)), (2, to_iso(at(100)))]
            assert "replaygain_files" in db_table_names(path)
            # v1 data survived untouched.
            item = store.get_item("v1")
            assert item.state is ItemState.READY
            assert item.created_at == T0 and item.state_changed_at == T0
            lf = store.get_local_file("v1")
            assert lf == local("v1", "Artist/Album/Track.opus", size_bytes=10)
            assert store.legacy_imported == to_iso(T0)
            src = store.get_source(1)
            assert src is not None and src.youtube_id == "PL1" and src.title == "Road Trip"
            assert src.origin == "urls_txt" and src.active is True and src.config == {}
            assert [m.video_id for m in store.get_source_members(1)] == ["v1"]
            pending = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
            assert pending is not None and pending.payload == {"requested_by": "spoticheck"}
            assert pending.status is WorkStatus.PENDING
            assert [e.video_id for e in store.list_publish_journal()] == ["inline"]
            assert store.list_replaygain_files() == []
            assert store.integrity_check() == []
            # New ledger usable immediately after migration.
            store.update_replaygain_files([ReplaygainRecord("Artist/Album/Track.opus", 10, 111)], now=at(101))
            assert store.get_replaygain_file("Artist/Album/Track.opus") == ReplaygainRecord(
                "Artist/Album/Track.opus", 10, 111, scanned_at=at(101)
            )
            assert store.integrity_check() == []
        assert db_versions(path) == [1, 2]
        assert "replaygain_files" in db_table_names(path)
        # Persisted upgraded DB reopens read-only and read-write.
        with StateStore.open(root, read_only=True, clock=lambda: at(200)) as ro:
            assert ro.is_new is False and ro.in_memory is True
            assert ro.list_replaygain_files() == [ReplaygainRecord("Artist/Album/Track.opus", 10, 111, scanned_at=at(101))]
            assert ro.get_item("v1").state is ItemState.READY
            assert ro.legacy_imported == to_iso(T0)
            assert ro.integrity_check() == []
        with StateStore.open(root, clock=lambda: at(300)) as again:
            assert again.is_new is False
            assert again.get_item("v1").state is ItemState.READY
            assert again.get_replaygain_file("Artist/Album/Track.opus").mtime_ns == 111
            assert [e.video_id for e in again.list_publish_journal()] == ["inline"]

    def test_read_only_existing_v1_migrates_snapshot_in_memory_only(self, tmp_path: Path) -> None:
        root = make_v1_db(tmp_path)
        path = db_path(root)
        before = snapshot(root)
        assert db_versions(path) == [1]
        assert "replaygain_files" not in db_table_names(path)

        with StateStore.open(root, read_only=True, clock=lambda: at(100)) as ro:
            assert ro.read_only is True and ro.in_memory is True and ro.writable is True
            assert ro.is_new is False
            assert ro.db_path == path
            # The in-memory copy was upgraded to v2; the migration row uses the clock.
            rows = [tuple(row) for row in ro.connection.execute("SELECT version, applied_at FROM schema_migrations ORDER BY version")]
            assert rows == [(1, to_iso(T0)), (2, to_iso(at(100)))]
            assert "replaygain_files" in ro._table_names(ro.connection)
            # All v1 data is readable through the normal API.
            assert [i.video_id for i in ro.list_items()] == ["v1"]
            assert ro.get_local_file("v1").relative_path == "Artist/Album/Track.opus"
            assert ro.legacy_imported == to_iso(T0)
            assert [m.video_id for m in ro.get_source_members(1)] == ["v1"]
            assert ro.get_pending_work(WorkKind.SYNC_REQUEST, "sync").payload == {"requested_by": "spoticheck"}
            assert [e.video_id for e in ro.list_publish_journal()] == ["inline"]
            assert ro.list_replaygain_files() == []
            # Simulate incremental ReplayGain writes on the migrated in-memory copy.
            ro.update_replaygain_files(
                [
                    ReplaygainRecord("Artist/Album/Track.opus", 10, 111),
                    ReplaygainRecord("External/loose.flac", 20, 222, status="failed", last_error="scan error", scanned_at=at(105)),
                ],
                now=at(101),
            )
            assert [r.relative_path for r in ro.list_replaygain_files()] == ["Artist/Album/Track.opus", "External/loose.flac"]
            assert ro.get_replaygain_file("External/loose.flac").last_error == "scan error"
            ro.update_replaygain_files(delete_paths=["External/loose.flac"], now=at(102))
            assert [r.relative_path for r in ro.list_replaygain_files()] == ["Artist/Album/Track.opus"]
            assert ro.integrity_check() == []
            assert snapshot(root) == before  # no disk writes while open
        assert snapshot(root) == before
        # On disk the database is still v1: no v2 table, no migration row, no sidecars.
        assert db_versions(path) == [1]
        assert "replaygain_files" not in db_table_names(path)
        assert not (path.parent / (STATE_DB_FILENAME + "-wal")).exists()
        assert not (path.parent / (STATE_DB_FILENAME + "-shm")).exists()

        # A second read-only open migrates its own fresh snapshot; earlier simulation is discarded.
        with StateStore.open(root, read_only=True, clock=lambda: at(200)) as ro2:
            assert ro2.is_new is False
            assert ro2.list_replaygain_files() == []
            assert ro2.get_item("v1").state is ItemState.READY
            assert ro2.integrity_check() == []
            ro2.update_replaygain_files([ReplaygainRecord("Sim/one.opus", 1, 2)], now=at(201))
            assert [r.relative_path for r in ro2.list_replaygain_files()] == ["Sim/one.opus"]
        assert snapshot(root) == before
        assert db_versions(path) == [1]

        # A later read-write open performs the real upgrade on disk.
        with StateStore.open(root, clock=lambda: at(300)) as rw:
            assert rw.is_new is False
            assert [r.relative_path for r in rw.list_replaygain_files()] == []
            assert rw.get_item("v1").state is ItemState.READY
            rw.update_replaygain_files([ReplaygainRecord("Artist/Album/Track.opus", 10, 111)], now=at(301))
            assert rw.integrity_check() == []
        assert db_versions(path) == [1, 2]
        assert "replaygain_files" in db_table_names(path)
        with StateStore.open(root, read_only=True, clock=lambda: at(400)) as ro3:
            assert ro3.is_new is False
            assert ro3.list_replaygain_files() == [ReplaygainRecord("Artist/Album/Track.opus", 10, 111, scanned_at=at(301))]
            assert ro3.get_item("v1").state is ItemState.READY
            assert ro3.legacy_imported == to_iso(T0)
            assert ro3.integrity_check() == []

    def test_read_only_v1_with_nonempty_wal_still_fails_closed(self, tmp_path: Path) -> None:
        root = make_v1_db(tmp_path)
        path = db_path(root)
        wal = path.parent / (STATE_DB_FILENAME + "-wal")
        wal.write_bytes(b"non-empty-wal")
        before = snapshot(root)
        with pytest.raises(StateError, match="WAL"):
            StateStore.open(root, read_only=True, clock=lambda: T0)
        assert snapshot(root) == before
        assert db_versions(path) == [1]
        assert "replaygain_files" not in db_table_names(path)


class TestReplaygainIntegrity:
    def test_injected_replaygain_constraint_violations_are_reported(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files([ReplaygainRecord("A/ok.opus", 10, 100)], now=T0)
            assert store.integrity_check() == []
        path = db_path(root)
        raw = raw_conn(path, ignore_checks=True)
        try:
            raw.execute(
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status, scanned_at, last_error) "
                "VALUES ('default', 'A/badstatus.opus', -1, -9, 'weird', NULL, NULL)"
            )
            raw.execute(
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status, scanned_at, last_error) "
                "VALUES ('default', '../escaped.opus', 1, 1, 'ok', NULL, NULL)"
            )
            raw.execute("UPDATE replaygain_files SET size_bytes = -3 WHERE relative_path = 'A/ok.opus'")
        finally:
            raw.close()
        with StateStore.open(root, clock=lambda: T0) as store:
            issues = store.integrity_check()
            text = "\n".join(issues)
            for label in (
                "replaygain_files.status",
                "replaygain_files.size_bytes",
                "replaygain_files.mtime_ns",
                "replaygain_files.relative_path",
            ):
                assert label in text, f"expected violation for {label}; got:\n{text}"
            # Typed mapping of the invalid status raises StateError rather than coercing.
            with pytest.raises(StateError):
                store.get_replaygain_file("A/badstatus.opus")
            with pytest.raises(StateError):
                store.list_replaygain_files()

    def test_raw_orphan_ledger_rows_are_healthy_and_external_paths_need_no_item(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        with StateStore.open(root, clock=lambda: T0) as store:
            store.update_replaygain_files([ReplaygainRecord("External/loose.flac", 5, 55)], now=T0)
            assert store.integrity_check() == []
        path = db_path(root)
        raw = raw_conn(path)
        try:
            raw.execute(
                "INSERT INTO replaygain_files (library_id, relative_path, size_bytes, mtime_ns, status) "
                "VALUES ('default', 'Raw/orphan.opus', 1, 2, 'ok')"
            )
        finally:
            raw.close()
        with StateStore.open(root, read_only=True, clock=lambda: T0) as ro:
            assert [r.relative_path for r in ro.list_replaygain_files()] == ["External/loose.flac", "Raw/orphan.opus"]
            assert ro.integrity_check() == []


# ===========================================================================
# Migration-style flow (legacy -> in-memory read-only simulation -> rw)
# ===========================================================================


class TestMigrationStyleFlow:
    def test_legacy_import_simulation_then_persistent_import(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        with StateStore.open(root, read_only=True, clock=lambda: T0) as sim:
            assert sim.is_new is True and sim.legacy_imported is None
            # Simulate migrate_legacy: UNAVAILABLE / bare / existing path / missing path / invalid path.
            sim.record_unavailable("unavailable-id", reason="legacy_unavailable", now=T0)
            sim.record_legacy("bare-id", now=T0)
            sim.record_ready("existing-id", local("existing-id", "Artist/Album/Existing.opus", size_bytes=10), now=T0)
            sim.record_missing_file("missing-id", local("missing-id", "Artist/Album/Missing.opus"), now=T0)
            sim.record_legacy("invalid-id", now=T0)
            sim.set_meta(LEGACY_IMPORTED_META_KEY, to_iso(T0), now=T0)
            assert sim.legacy_imported == to_iso(T0)
            states = {i.video_id: i.state for i in sim.list_items()}
            assert states == {
                "unavailable-id": ItemState.UNAVAILABLE,
                "bare-id": ItemState.LEGACY,
                "existing-id": ItemState.READY,
                "missing-id": ItemState.MISSING,
                "invalid-id": ItemState.LEGACY,
            }
            assert sim.get_local_file("existing-id").relative_path == "Artist/Album/Existing.opus"
            assert sim.get_local_file("missing-id").relative_path == "Artist/Album/Missing.opus"
            assert sim.get_local_file("bare-id") is None
            assert sim.integrity_check() == []
            assert not (root / ".ytm-sync").exists()
        assert not (root / ".ytm-sync").exists()
        # The real read-write migration persists the same shape, idempotently.
        with StateStore.open(root, clock=lambda: T0) as rw:
            assert rw.is_new is True
            assert rw.legacy_imported is None
            assert rw.record_legacy("bare-id", now=T0).state is ItemState.LEGACY
            # Re-running record_legacy is a no-op.
            assert rw.record_legacy("bare-id", now=at(5)).updated_at == T0
            rw.record_unavailable("unavailable-id", reason="legacy_unavailable", now=T0)
            rw.record_ready("existing-id", local("existing-id", "Artist/Album/Existing.opus", size_bytes=10), now=T0)
            rw.record_missing_file("missing-id", local("missing-id", "Artist/Album/Missing.opus"), now=T0)
            rw.record_legacy("invalid-id", now=T0)
            rw.set_meta(LEGACY_IMPORTED_META_KEY, to_iso(T0), now=T0)
            assert rw.integrity_check() == []
        # A later read-only run sees the persisted import and can simulate on top of it.
        with StateStore.open(root, read_only=True, clock=lambda: at(10)) as ro:
            assert ro.is_new is False and ro.in_memory is True and ro.writable is True
            assert ro.legacy_imported == to_iso(T0)
            states = {i.video_id: i.state for i in ro.list_items()}
            assert states["existing-id"] is ItemState.READY
            assert states["missing-id"] is ItemState.MISSING
            assert states["bare-id"] is ItemState.LEGACY
            assert states["unavailable-id"] is ItemState.UNAVAILABLE
            assert ro.integrity_check() == []
        with StateStore.open(root, clock=lambda: at(20)) as rw:
            assert rw.is_new is False
            assert rw.legacy_imported == to_iso(T0)
            assert rw.get_item("existing-id").created_at == T0
            assert rw.integrity_check() == []
