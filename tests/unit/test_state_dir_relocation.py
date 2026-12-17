"""Relocated per-root state/locks (YTM_SYNC_STATE_DIR) and init diagnostics."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from ytm_sync.adapters.locking import RootJobLock
from ytm_sync.adapters.state import StateStore
from ytm_sync.config import parse_settings
from ytm_sync.errors import ConfigError, StateError
from ytm_sync.state_paths import lock_dir, root_key, state_db_path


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
