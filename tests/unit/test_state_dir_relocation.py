"""Relocated per-root state/locks (YTM_SYNC_STATE_DIR) and init diagnostics."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ytm_sync.adapters.locking import RootJobLock
from ytm_sync.adapters.state import StateStore
from ytm_sync.config import parse_settings
from ytm_sync.errors import ConfigError, StateError
from ytm_sync.state_copies import (
    bootstrap_active_from_cold,
    cold_state_db_path,
    existing_state_db_path,
    mirror_cold_state,
    state_db_exists,
)
from ytm_sync.state_paths import lock_dir, root_key, state_db_path

import ytm_sync.state_copies as state_copies_module


def test_root_key_and_paths_are_deterministic_and_distinct(tmp_path: Path) -> None:
    state = tmp_path / "local-state"
    root_a = tmp_path / "lib-a"
    root_b = tmp_path / "lib-b"
    key_a = root_key(root_a)
    assert len(key_a) == 16 and key_a == root_key(root_a)
    assert key_a != root_key(root_b)
    # Default layout is unchanged.
    assert state_db_path(root_a) == root_a / ".ytm-sync" / "state.sqlite3"
    assert lock_dir(root_a) == root_a / ".ytm-sync" / "locks"
    # Relocated layout: per-root hash directory under the local state dir.
    assert state_db_path(root_a, state) == state / key_a / "state.sqlite3"
    assert lock_dir(root_a, state) == state / key_a / "locks"
    assert state_db_path(root_b, state) == state / root_key(root_b) / "state.sqlite3"
    assert state_db_path(root_a, state) != state_db_path(root_b, state)
    assert state_db_path(root_a, str(state)) == state / key_a / "state.sqlite3"


def test_config_parses_and_validates_state_dir(tmp_path: Path) -> None:
    state = tmp_path / "state"
    settings = parse_settings({"OUTPUT_DIRS": str(tmp_path), "YTM_SYNC_STATE_DIR": str(state)})
    assert settings.state_dir == state.resolve()
    assert parse_settings({"OUTPUT_DIRS": str(tmp_path)}).state_dir is None
    # Relative values resolve against the current working directory; blank = unset.
    assert parse_settings({"YTM_SYNC_STATE_DIR": "  "}).state_dir is None
    rel = Path("relative-state").resolve()
    assert parse_settings({"YTM_SYNC_STATE_DIR": "relative-state"}).state_dir == rel
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="YTM_SYNC_STATE_DIR is not a directory"):
        parse_settings({"YTM_SYNC_STATE_DIR": str(not_a_dir)})
    with pytest.raises(ConfigError, match="NUL"):
        parse_settings({"YTM_SYNC_STATE_DIR": "bad\x00path"})


def test_relocated_state_roundtrip_and_its_path_is_not_under_the_root(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "local-state"
    expected_db = state / root_key(root) / "state.sqlite3"
    with StateStore.open(root, state_dir=state) as store:
        assert store.read_only is False
        assert store.db_path == expected_db
        assert expected_db.is_file()
        assert not (root / ".ytm-sync" / "state.sqlite3").exists()
        assert not (root / ".ytm-sync").exists()  # StateStore alone created nothing in root
        store.set_meta("probe", "value")
    assert expected_db.is_file()
    before = expected_db.read_bytes()
    # Read-only opens the relocated DB snapshot without touching either tree.
    with StateStore.open(root, read_only=True, state_dir=state) as ro:
        assert ro.in_memory and ro.is_new is False
        assert ro.get_meta("probe") == "value"
        assert ro.db_path == expected_db
    assert expected_db.read_bytes() == before
    assert not (root / ".ytm-sync").exists()
    # Without state_dir the same root uses the legacy self-contained location.
    with StateStore.open(root) as local:
        assert local.db_path == root / ".ytm-sync" / "state.sqlite3"
        assert local.db_path.is_file()
        assert local.get_meta("probe") is None
        local.set_meta("probe", "root-local")
    assert expected_db.read_bytes() == before  # independent stores


def test_relocated_read_only_with_no_database_creates_nothing(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "does-not-exist"
    with StateStore.open(root, read_only=True, state_dir=state) as ro:
        assert ro.in_memory is True
        assert ro.is_new is True
        assert ro.db_path is None
        assert ro.list_replaygain_files() == []
    assert not state.exists()
    assert not (root / ".ytm-sync").exists()


def test_relocated_lock_lives_in_state_dir_and_excludes_another_process(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "local-state"
    lock = RootJobLock(root, state_dir=state)
    assert lock.lock_dir == state / root_key(root) / "locks"
    assert lock.path == lock.lock_dir / "job.lock"
    assert lock.acquire() is True
    try:
        assert lock.path.is_file()
        assert not (root / ".ytm-sync").exists()
        child = [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from ytm_sync.adapters.locking import RootJobLock; "
                f"l = RootJobLock(Path({str(root)!r}), state_dir=Path({str(state)!r})); "
                "print('acquired' if l.acquire() else 'busy')"
            ),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        completed = subprocess.run(
            child, cwd=str(Path(__file__).resolve().parents[2]), env=env,
            capture_output=True, text=True, timeout=20, check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == "busy", completed.stdout
    finally:
        lock.release()
    # After release another process can acquire the same relocated lock.
    completed = subprocess.run(
        child, cwd=str(Path(__file__).resolve().parents[2]), env=env,
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert completed.stdout.strip() == "acquired", (completed.stdout, completed.stderr)
    assert not (root / ".ytm-sync").exists()


def test_locked_wal_initialisation_reports_step_and_actionable_hint(tmp_path: Path) -> None:
    root = tmp_path / "music"
    control = root / ".ytm-sync"
    control.mkdir(parents=True)
    db = control / "state.sqlite3"
    blocker = sqlite3.connect(str(db), isolation_level=None, timeout=0.1)
    try:
        blocker.execute("BEGIN EXCLUSIVE")
        blocker.execute("CREATE TABLE blocker (x INTEGER)")
        with pytest.raises(StateError) as excinfo:
            StateStore.open(root)
    finally:
        try:
            blocker.execute("ROLLBACK")
        finally:
            blocker.close()
    message = str(excinfo.value)
    assert "while trying to enable WAL journal mode" in message
    assert "database is locked" in message
    assert "YTM_SYNC_STATE_DIR" in message
    assert "/var/lib/ytm-sync" in message
    assert "no other ytm-sync" in message
    assert str(db) in message


# ---------------------------------------------------------------------------
# Cold in-library copies: mirror, fallback, bootstrap
# ---------------------------------------------------------------------------


def _write_active(root: Path, state: Path, value: str = "from-active") -> Path:
    with StateStore.open(root, state_dir=state) as store:
        assert store.db_path is not None
        store.set_meta("marker", value)
        return store.db_path


def test_mirror_cold_state_snapshots_active_db_including_uncheckpointed_wal(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    # Keep the active store open so the latest commit lives in its WAL.
    with StateStore.open(root, state_dir=state) as active:
        active.set_meta("marker", "wal-value")
        cold = mirror_cold_state(root, state)
        expected = cold_state_db_path(root)
        assert cold == expected == root / ".ytm-sync" / "state.sqlite3"
        assert cold.is_file()
        # Cold is one standalone SQLite file: no sidecars or locks in library.
        assert not Path(str(cold) + "-wal").exists()
        assert not Path(str(cold) + "-shm").exists()
        assert not Path(str(cold) + "-journal").exists()
        assert not (root / ".ytm-sync" / "locks").exists()
        # Reading the cold copy in isolation sees the committed WAL value.
        with StateStore.open(root, read_only=True) as from_cold:
            assert from_cold.is_new is False
            assert from_cold.db_path == cold
            assert from_cold.get_meta("marker") == "wal-value"
        # Active store still usable after the online backup.
        active.set_meta("marker", "active-after-mirror")
        assert active.get_meta("marker") == "active-after-mirror"
    # A mirror after clean close picks up the latest active value; stale
    # sidecars next to the cold path are removed.
    Path(str(expected) + "-wal").write_bytes(b"stale")
    Path(str(expected) + "-shm").write_bytes(b"stale")
    assert mirror_cold_state(root, state) == expected
    assert not Path(str(expected) + "-wal").exists()
    assert not Path(str(expected) + "-shm").exists()
    with StateStore.open(root, read_only=True) as from_cold:
        assert from_cold.get_meta("marker") == "active-after-mirror"
    # No relocation => no cold copy; no active DB => nothing to mirror.
    assert mirror_cold_state(root, None) is None
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    assert mirror_cold_state(empty_root, state) is None
    assert not cold_state_db_path(empty_root).exists()


def test_existing_state_db_path_and_state_db_exists_prefer_active_then_cold(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    active = state_db_path(root, state)
    cold = cold_state_db_path(root)
    assert existing_state_db_path(root, state) is None
    assert state_db_exists(root, state) is False
    _write_active(root, state)
    assert mirror_cold_state(root, state) == cold
    assert existing_state_db_path(root, state) == active
    assert state_db_exists(root, state) is True
    # Active loss: helpers report the cold copy.
    for child in active.parent.iterdir():
        if child.is_dir():
            import shutil
            shutil.rmtree(child)
        else:
            child.unlink()
    active.parent.rmdir()
    assert existing_state_db_path(root, state) == cold
    assert state_db_exists(root, state) is True
    # Zero-byte active counts as absent, so the cold copy is reported/used.
    active.parent.mkdir(parents=True, exist_ok=True)
    active.write_bytes(b"")
    assert existing_state_db_path(root, state) == cold
    assert state_db_exists(root, state) is True
    # Without relocation the default DB is the cold path itself.
    assert existing_state_db_path(root, None) == cold


def test_read_only_falls_back_to_cold_copy_without_creating_active_state(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "cold-only-value")
    cold = mirror_cold_state(root, state)
    assert cold is not None
    cold_bytes = cold.read_bytes()
    import shutil
    shutil.rmtree(state)  # simulate a fresh host / lost working state
    with StateStore.open(root, read_only=True, state_dir=state) as ro:
        assert ro.in_memory is True
        assert ro.is_new is False
        assert ro.db_path == cold
        assert ro.get_meta("marker") == "cold-only-value"
    assert not state.exists()  # read-only created neither active dir nor DB
    assert cold.read_bytes() == cold_bytes
    assert not (root / ".ytm-sync" / "locks").exists()


def test_writable_open_bootstraps_missing_active_db_from_cold_copy(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "survives-in-cold")
    cold = mirror_cold_state(root, state)
    assert cold is not None
    cold_bytes = cold.read_bytes()
    import shutil
    shutil.rmtree(state)
    assert bootstrap_active_from_cold(root, state) is not None
    active = state_db_path(root, state)
    assert active.is_file() and active.read_bytes() == cold_bytes
    # The normal open then sees the restored state as existing.
    with StateStore.open(root, state_dir=state) as store:
        assert store.is_new is False
        assert store.db_path == active
        assert store.get_meta("marker") == "survives-in-cold"
        store.set_meta("marker", "updated-after-restore")
    assert mirror_cold_state(root, state) == cold
    with StateStore.open(root, read_only=True) as from_cold:
        assert from_cold.get_meta("marker") == "updated-after-restore"
    # Nothing further to bootstrap once the active DB exists.
    assert bootstrap_active_from_cold(root, state) is None


def test_zero_byte_active_is_bootstrapped_from_valid_cold_copy(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "cold-value")
    cold = mirror_cold_state(root, state)
    assert cold is not None
    active = state_db_path(root, state)
    active.write_bytes(b"")  # interrupted/failed initialisation left an empty file
    with StateStore.open(root, state_dir=state) as store:
        assert store.is_new is False
        assert store.get_meta("marker") == "cold-value"
        store.set_meta("marker", "recovered")
    assert mirror_cold_state(root, state) == cold
    with StateStore.open(root, read_only=True) as from_cold:
        assert from_cold.get_meta("marker") == "recovered"


def test_corrupt_or_non_sqlite_cold_copy_fails_clearly(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    cold = cold_state_db_path(root)
    cold.parent.mkdir(parents=True)
    cold.write_bytes(b"this is not a sqlite database")
    with pytest.raises(StateError, match="not a SQLite database"):
        bootstrap_active_from_cold(root, state)
    assert not state.exists()  # nothing was created/copied
    with pytest.raises(StateError):
        StateStore.open(root, state_dir=state)
    assert not state_db_path(root, state).exists()


def test_cold_copy_with_nonempty_wal_fails_closed_for_bootstrap_and_readonly(
    tmp_path: Path,
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "value")
    cold = mirror_cold_state(root, state)
    assert cold is not None
    Path(str(cold) + "-wal").write_bytes(b"nonempty-wal-marker")
    import shutil
    shutil.rmtree(state)
    with pytest.raises(StateError, match="non-empty WAL sidecar"):
        bootstrap_active_from_cold(root, state)
    assert not state.exists()
    with pytest.raises(StateError, match="non-empty WAL sidecar"):
        StateStore.open(root, read_only=True, state_dir=state)
    # The cold files were not modified/deleted by the failed attempts.
    assert Path(str(cold) + "-wal").read_bytes() == b"nonempty-wal-marker"
    assert cold.is_file()


def test_mirror_failure_is_reported_and_leaves_active_untouched(tmp_path: Path) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "active-still-good")
    # Make the in-library cold destination impossible to create (a file where
    # the .ytm-sync directory should be).
    (root / ".ytm-sync").write_text("blocker", encoding="utf-8")
    with pytest.raises(StateError, match="cannot create cold state directory"):
        mirror_cold_state(root, state)
    # Active remains complete and usable; no temp artifacts leaked.
    with StateStore.open(root, read_only=True, state_dir=state) as ro:
        assert ro.get_meta("marker") == "active-still-good"
    assert sorted(p.name for p in root.iterdir()) == [".ytm-sync"]


def test_mirror_takes_sqlite_snapshot_locally_then_plain_copies_to_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "local-snapshot-value")
    opened: list[str] = []
    real_connect = sqlite3.connect

    def recording_connect(database: os.PathLike[str] | str, *args: object, **kwargs: object):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(state_copies_module.sqlite3, "connect", recording_connect)
        cold = mirror_cold_state(root, state)

    assert cold == cold_state_db_path(root)
    # SQLite (online backup + quick_check) only ever touches the local active
    # state directory (and its local snapshot), never the library filesystem.
    library_dir = str(root / ".ytm-sync")
    assert len(opened) == 2, opened
    assert all(library_dir not in path for path in opened), opened
    assert opened[0].startswith("file:") and opened[0].endswith("?mode=ro"), opened
    assert opened[1].startswith(str(state)) and opened[1].endswith(".local.tmp"), opened
    # The library-side work is a plain byte copy to a temp file + atomic rename:
    # no SQLite sidecars/locks/temps and a valid standalone cold DB remain.
    assert not list((root / ".ytm-sync").glob("*.tmp"))
    assert not list(state.rglob("*.tmp"))
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(cold) + suffix).exists()
    assert not (root / ".ytm-sync" / "locks").exists()
    with StateStore.open(root, read_only=True) as from_cold:
        assert from_cold.get_meta("marker") == "local-snapshot-value"
    # Active WAL is not modified by taking the snapshot.
    with StateStore.open(root, state_dir=state) as active:
        assert active.get_meta("marker") == "local-snapshot-value"


def test_mirror_timeout_reports_step_and_does_not_hang_or_touch_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "music"
    root.mkdir()
    state = tmp_path / "host-state"
    _write_active(root, state, "first")
    cold = mirror_cold_state(root, state)
    assert cold is not None
    with StateStore.open(root, state_dir=state) as store:
        store.set_meta("marker", "second")

    release = threading.Event()
    entered = threading.Event()
    real_replace = os.replace

    def blocking_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        entered.set()
        release.wait(10)
        real_replace(src, dst)

    monkeypatch.setattr(state_copies_module.os, "replace", blocking_replace)
    started = time.monotonic()
    try:
        with pytest.raises(StateError) as excinfo:
            mirror_cold_state(root, state, library_timeout=2.0)
        elapsed = time.monotonic() - started
        message = str(excinfo.value)
        assert entered.is_set()
        assert elapsed < 6.0, elapsed
        assert "timed out after 2s while atomically replacing cold copy" in message
        assert "active DB" in message and "intact" in message
        assert "stale temp file may remain" in message
        # Active committed state is intact and authoritative while the library
        # side is stuck; the old cold copy was not replaced yet.
        with StateStore.open(root, read_only=True, state_dir=state) as ro:
            assert ro.db_path == state_db_path(root, state)
            assert ro.get_meta("marker") == "second"
        with StateStore.open(root, read_only=True) as old_cold:
            assert old_cold.db_path == cold
            assert old_cold.get_meta("marker") == "first"
    finally:
        release.set()
    # Once the abandoned worker's I/O returns, it notices cancellation, does
    # not report a second error, cleans its local temp and exits.
    deadline = time.monotonic() + 5.0
    leftovers: list[Path] = []
    while time.monotonic() < deadline:
        leftovers = list((root / ".ytm-sync").glob("*.tmp")) + list(state.rglob("*.tmp"))
        if not leftovers:
            break
        time.sleep(0.02)
    assert leftovers == []
    with StateStore.open(root, read_only=True) as from_cold:
        assert from_cold.get_meta("marker") == "second"
