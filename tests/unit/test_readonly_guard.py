"""Tests for the process-wide ReadOnlyAuditGuard.

Every test that activates the guard deactivates it in a ``finally`` (and the
``guard`` fixture does so at teardown as a second line of defence), so the
remaining test process - including pytest's own tmp/capture handling - is
never left with a live hook blocking writes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters.fs import ReadOnlyAuditGuard, WriteGate, audit_guard_active
from ytm_sync.adapters.state import StateStore
from ytm_sync.errors import ReadOnlyViolation
from ytm_sync.models import LocalFile

NOW = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)


def tree_snapshot(root: Path) -> dict[str, object]:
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


@pytest.fixture
def guard():
    g = ReadOnlyAuditGuard(active=False)
    try:
        yield g
    finally:
        g.deactivate()


# ---------------------------------------------------------------------------
# open() classification
# ---------------------------------------------------------------------------


class TestOpenEvents:
    @pytest.mark.parametrize(
        "mode",
        ["w", "w+", "a", "a+", "r+", "r+b", "wb", "ab", "w+b", "a+b", "wt", "at", "rt+"],
    )
    def test_write_modes_blocked(self, tmp_path: Path, guard, mode: str) -> None:
        target = tmp_path / "existing.txt"
        target.write_bytes(b"original")
        before = tree_snapshot(tmp_path)
        guard.activate()
        try:
            with pytest.raises(ReadOnlyViolation):
                open(target, mode)
            assert tree_snapshot(tmp_path) == before
        finally:
            guard.deactivate()

    @pytest.mark.parametrize("mode", ["x", "x+", "xb", "x+b"])
    def test_exclusive_create_modes_blocked_and_no_file_created(self, tmp_path: Path, guard, mode: str) -> None:
        target = tmp_path / "brand-new.txt"
        guard.activate()
        try:
            with pytest.raises(ReadOnlyViolation):
                open(target, mode)
            assert not target.exists()
        finally:
            guard.deactivate()

    def test_read_only_modes_and_pathlib_reads_allowed(self, tmp_path: Path, guard) -> None:
        target = tmp_path / "read.txt"
        target.write_bytes(b"hello\n")
        guard.activate()
        try:
            with open(target) as fh:
                assert fh.read() == "hello\n"
            with open(target, "r", encoding="utf-8") as fh:
                assert fh.read() == "hello\n"
            with open(target, "rb") as fh:
                assert fh.read() == b"hello\n"
            with open(target, "rt", encoding="utf-8") as fh:
                assert fh.read() == "hello\n"
            assert target.read_text(encoding="utf-8") == "hello\n"
            assert target.read_bytes() == b"hello\n"
            assert "read.txt" in os.listdir(tmp_path)
            assert [entry.name for entry in os.scandir(tmp_path)] == ["read.txt"]
            assert os.stat(target).st_size == 6
            assert sorted(p.name for p in tmp_path.iterdir()) == ["read.txt"]
        finally:
            guard.deactivate()

    def test_pathlib_write_text_and_write_bytes_blocked(self, tmp_path: Path, guard) -> None:
        target = tmp_path / "target.txt"
        target.write_text("original", encoding="utf-8")
        before = tree_snapshot(tmp_path)
        guard.activate()
        try:
            with pytest.raises(ReadOnlyViolation):
                target.write_text("changed", encoding="utf-8")
            with pytest.raises(ReadOnlyViolation):
                target.write_bytes(b"changed")
            with pytest.raises(ReadOnlyViolation):
                (tmp_path / "new.txt").write_text("new", encoding="utf-8")
            assert tree_snapshot(tmp_path) == before
        finally:
            guard.deactivate()

    def test_os_open_flags(self, tmp_path: Path, guard) -> None:
        existing = tmp_path / "existing.bin"
        existing.write_bytes(b"abc")
        binary = getattr(os, "O_BINARY", 0)
        guard.activate()
        try:
            # Read-only os.open is allowed.
            fd = os.open(existing, os.O_RDONLY)
            try:
                assert os.read(fd, 10) == b"abc"
            finally:
                os.close(fd)
            fd = os.open(existing, os.O_RDONLY | binary)
            os.close(fd)
            cases = [
                ("wronly-create", tmp_path / "w.bin", os.O_WRONLY | os.O_CREAT),
                ("rdwr-create", tmp_path / "rw.bin", os.O_RDWR | os.O_CREAT),
                ("rdonly-create", tmp_path / "ro.bin", os.O_RDONLY | os.O_CREAT),
                ("rdwr-existing", existing, os.O_RDWR),
                ("truncate-existing", existing, os.O_WRONLY | os.O_TRUNC),
                ("append-existing", existing, os.O_RDONLY | os.O_APPEND),
                ("excl-create", tmp_path / "excl.bin", os.O_WRONLY | os.O_CREAT | os.O_EXCL),
            ]
            for label, path, flags in cases:
                with pytest.raises(ReadOnlyViolation):
                    os.open(path, flags)
                assert existing.read_bytes() == b"abc", label
                assert not (tmp_path / "w.bin").exists()
                assert not (tmp_path / "rw.bin").exists()
                assert not (tmp_path / "ro.bin").exists()
                assert not (tmp_path / "excl.bin").exists()
        finally:
            guard.deactivate()


# ---------------------------------------------------------------------------
# os / shutil / pathlib mutation events
# ---------------------------------------------------------------------------


class TestMutationEvents:
    def test_mutating_os_and_shutil_calls_blocked(self, tmp_path: Path, guard) -> None:
        work = tmp_path / "work"
        work.mkdir()
        (work / "file.txt").write_text("file-content", encoding="utf-8")
        (work / "other.txt").write_text("other-content", encoding="utf-8")
        (work / "dir").mkdir()
        (work / "dir" / "keep.txt").write_text("keep", encoding="utf-8")
        (work / "empty").mkdir()
        before = tree_snapshot(work)
        rw_gate = WriteGate(read_only=False, root=work)

        calls = [
            ("os.mkdir", lambda: os.mkdir(work / "newdir")),
            ("os.makedirs", lambda: os.makedirs(work / "newdir" / "deep")),
            ("os.rmdir", lambda: os.rmdir(work / "empty")),
            ("os.remove", lambda: os.remove(work / "file.txt")),
            ("os.unlink", lambda: os.unlink(work / "file.txt")),
            ("os.rename", lambda: os.rename(work / "file.txt", work / "moved.txt")),
            ("os.replace", lambda: os.replace(work / "file.txt", work / "other.txt")),
            ("os.link", lambda: os.link(work / "file.txt", work / "linked.txt")),
            ("os.symlink", lambda: os.symlink(work / "file.txt", work / "sym.txt")),
            ("os.chmod", lambda: os.chmod(work / "file.txt", 0o600)),
            ("os.utime", lambda: os.utime(work / "file.txt", (0, 0))),
            ("os.truncate", lambda: os.truncate(work / "file.txt", 0)),
            ("shutil.rmtree", lambda: shutil.rmtree(work / "dir")),
            ("shutil.copyfile", lambda: shutil.copyfile(work / "file.txt", work / "copy.txt")),
            ("shutil.move", lambda: shutil.move(work / "file.txt", work / "moved.txt")),
            ("Path.mkdir", lambda: (work / "pathdir").mkdir()),
            ("Path.unlink", lambda: (work / "file.txt").unlink()),
            ("Path.rename", lambda: (work / "file.txt").rename(work / "moved.txt")),
            ("Path.replace", lambda: (work / "file.txt").replace(work / "other.txt")),
            ("Path.chmod", lambda: (work / "file.txt").chmod(0o600)),
            ("Path.touch new", lambda: (work / "touched.txt").touch()),
            ("Path.touch existing", lambda: (work / "file.txt").touch()),
            ("WriteGate.write_text", lambda: rw_gate.write_text(work / "gate.txt", "x")),
            ("WriteGate.write_bytes", lambda: rw_gate.write_bytes(work / "gate.bin", b"x")),
            ("WriteGate.mkdir", lambda: rw_gate.mkdir(work / "gate-dir")),
            ("WriteGate.unlink", lambda: rw_gate.unlink(work / "file.txt")),
            ("WriteGate.replace", lambda: rw_gate.replace(work / "file.txt", work / "other.txt")),
            ("WriteGate.rename", lambda: rw_gate.rename(work / "file.txt", work / "moved.txt")),
            ("WriteGate.link_no_clobber", lambda: rw_gate.link_no_clobber(work / "file.txt", work / "linked.txt")),
            ("WriteGate.rmtree", lambda: rw_gate.rmtree(work / "dir")),
            ("WriteGate.quarantine", lambda: rw_gate.quarantine(work, "file.txt", now=NOW)),
            (
                "WriteGate.atomic_write_text",
                lambda: rw_gate.atomic_write_text(work / "atomic.txt", "x"),
            ),
            (
                "WriteGate.atomic_write_bytes",
                lambda: rw_gate.atomic_write_bytes(work / "atomic.bin", b"x"),
            ),
            (
                "WriteGate.write_text_if_changed changed",
                lambda: rw_gate.write_text_if_changed(work / "file.txt", "different-content"),
            ),
        ]
        guard.activate()
        try:
            for label, call in calls:
                try:
                    call()
                except ReadOnlyViolation:
                    pass
                else:
                    raise AssertionError(f"{label} did not raise ReadOnlyViolation")
                assert tree_snapshot(work) == before, f"{label} changed the filesystem"
            # A by-design no-op in write_text_if_changed performs no write, so
            # it is allowed even with the hook active.
            assert rw_gate.write_text_if_changed(work / "file.txt", "file-content") is False
            assert tree_snapshot(work) == before
        finally:
            guard.deactivate()

    def test_tempfile_creation_blocked_immediately(self, tmp_path: Path, guard) -> None:
        # tempfile's Windows retry loop swallows PermissionError; the guard
        # blocks the tempfile audit events themselves so attempts fail fast.
        guard.activate()
        try:
            started = time.monotonic()
            with pytest.raises(ReadOnlyViolation):
                tempfile.mkstemp(prefix=".probe-", dir=str(tmp_path))
            with pytest.raises(ReadOnlyViolation):
                tempfile.mkdtemp(prefix="probe-", dir=str(tmp_path))
            elapsed = time.monotonic() - started
            assert elapsed < 2.0, f"tempfile blocking should be immediate, took {elapsed:.2f}s"
            assert list(tmp_path.iterdir()) == []
        finally:
            guard.deactivate()

    def test_ftruncate_blocked(self, tmp_path: Path, guard) -> None:
        target = tmp_path / "data.bin"
        target.write_bytes(b"abc")
        fd = os.open(target, os.O_RDWR)  # opened before the guard is active
        guard.activate()
        try:
            with pytest.raises(ReadOnlyViolation):
                os.ftruncate(fd, 0)
        finally:
            guard.deactivate()
            os.close(fd)
        assert target.read_bytes() == b"abc"

    def test_process_launch_blocked(self, tmp_path: Path, guard) -> None:
        marker = tmp_path / "spawned.txt"
        script = f"import pathlib; pathlib.Path(r'{marker}').write_text('spawned')"
        guard.activate()
        try:
            with pytest.raises(ReadOnlyViolation):
                subprocess.run([sys.executable, "-c", "pass"])
            with pytest.raises(ReadOnlyViolation):
                subprocess.run([sys.executable, "-c", script])
            with pytest.raises(ReadOnlyViolation):
                subprocess.Popen([sys.executable, "-c", "pass"])
            with pytest.raises(ReadOnlyViolation):
                subprocess.check_output([sys.executable, "-c", "print('hi')"])
            with pytest.raises(ReadOnlyViolation):
                os.system("exit 0")
            assert not marker.exists()
        finally:
            guard.deactivate()
        assert not marker.exists()


# ---------------------------------------------------------------------------
# Activation lifecycle / multiple instances / pytest health
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_deactivate_reactivate_and_context_manager(self, tmp_path: Path, guard) -> None:
        target = tmp_path / "w.txt"
        guard.activate()
        try:
            assert guard.active is True
            assert audit_guard_active() is True
            with pytest.raises(ReadOnlyViolation):
                target.write_text("x", encoding="utf-8")
            guard.deactivate()
            assert guard.active is False
            assert audit_guard_active() is False
            target.write_text("first", encoding="utf-8")

            guard.activate()
            assert guard.active is True
            with pytest.raises(ReadOnlyViolation):
                target.write_text("blocked", encoding="utf-8")
            assert target.read_text(encoding="utf-8") == "first"

            with guard:
                assert guard.active is True
                with pytest.raises(ReadOnlyViolation):
                    (tmp_path / "new.txt").write_text("x", encoding="utf-8")
            assert guard.active is False
            assert audit_guard_active() is False

            guard.deactivate()  # idempotent
            target.write_text("second", encoding="utf-8")
            assert target.read_text(encoding="utf-8") == "second"
        finally:
            guard.deactivate()

    def test_inactive_guard_and_install_are_inert(self, tmp_path: Path) -> None:
        g = ReadOnlyAuditGuard(active=False)
        try:
            target = tmp_path / "x.txt"
            assert g.active is False
            assert audit_guard_active() is False
            assert g.install() is g
            g.install()
            target.write_text("ok", encoding="utf-8")
            with g:
                assert g.active is True
                assert audit_guard_active() is True
                with pytest.raises(ReadOnlyViolation):
                    target.write_text("no", encoding="utf-8")
            assert g.active is False
            assert audit_guard_active() is False
            target.write_text("yes", encoding="utf-8")
            assert target.read_text(encoding="utf-8") == "yes"
            g.activate()
            assert audit_guard_active() is True
            with pytest.raises(ReadOnlyViolation):
                target.write_text("no again", encoding="utf-8")
        finally:
            g.deactivate()

    def test_multiple_instances_cooperate(self, tmp_path: Path) -> None:
        target = tmp_path / "multi.txt"
        g1 = ReadOnlyAuditGuard()
        g2 = ReadOnlyAuditGuard()
        g_inactive = ReadOnlyAuditGuard(active=False)
        try:
            assert audit_guard_active() is True
            assert g1.active and g2.active and not g_inactive.active
            with pytest.raises(ReadOnlyViolation):
                target.write_text("x", encoding="utf-8")

            g1.deactivate()
            assert g2.active and not g1.active and audit_guard_active()
            with pytest.raises(ReadOnlyViolation):
                target.write_text("x", encoding="utf-8")

            # Deactivating an inactive instance must not disarm the active one.
            g_inactive.deactivate()
            assert audit_guard_active()
            with pytest.raises(ReadOnlyViolation):
                target.write_text("x", encoding="utf-8")

            g2.deactivate()
            assert audit_guard_active() is False
            target.write_text("allowed", encoding="utf-8")
            assert target.read_text(encoding="utf-8") == "allowed"

            g1.activate()
            assert audit_guard_active()
            with pytest.raises(ReadOnlyViolation):
                target.write_text("no", encoding="utf-8")

            g2.activate()
            g1.deactivate()
            assert audit_guard_active()
            with pytest.raises(ReadOnlyViolation):
                target.write_text("no", encoding="utf-8")

            g2.deactivate()
            assert audit_guard_active() is False
            target.write_text("again", encoding="utf-8")
            assert target.read_text(encoding="utf-8") == "again"
        finally:
            g1.deactivate()
            g2.deactivate()
            g_inactive.deactivate()

    def test_pytest_and_subprocess_work_after_deactivation(self, tmp_path: Path, guard) -> None:
        target = tmp_path / "allowed.txt"
        try:
            with guard:
                with pytest.raises(ReadOnlyViolation):
                    target.write_text("blocked", encoding="utf-8")
        finally:
            guard.deactivate()
        assert audit_guard_active() is False
        # Normal file I/O, pytest tmp_path and child processes all work again
        # even though the audit hook itself stays installed (it is inert).
        target.write_text("allowed\n", encoding="utf-8")
        assert target.read_text(encoding="utf-8") == "allowed\n"
        extra = tmp_path / "nested" / "more.txt"
        extra.parent.mkdir(parents=True)
        extra.write_text("more", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-c", "print('child-ok')"], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0
        assert "child-ok" in proc.stdout
        assert not (tmp_path / "blocked.txt").exists()


# ---------------------------------------------------------------------------
# Read-only state store (in-memory working copy) under an active guard
# ---------------------------------------------------------------------------


class TestReadOnlySimulationUnderGuard:
    def test_read_only_store_operations_do_not_trip_guard_or_touch_disk(self, tmp_path: Path, guard) -> None:
        root = tmp_path / "root"
        root.mkdir()
        with StateStore.open(root, clock=lambda: NOW) as rw:
            rw.record_ready("v1", LocalFile(video_id="v1", relative_path="A/B/Track.opus"), now=NOW)
            rw.set_meta("legacy_archive_imported_at", NOW.isoformat(), now=NOW)
            rw.request_sync(requested_by="spoticheck", now=NOW)
        db = root / ".ytm-sync" / "state.sqlite3"
        assert db.is_file()
        assert not (root / ".ytm-sync" / "state.sqlite3-wal").exists()
        before = tree_snapshot(root)

        guard.activate()
        try:
            with StateStore.open(root, read_only=True, clock=lambda: NOW) as ro:
                assert ro.read_only is True and ro.in_memory is True and ro.writable is True
                assert ro.is_new is False
                assert [item.video_id for item in ro.list_items()] == ["v1"]
                assert ro.legacy_imported == NOW.isoformat()
                # All simulated mutations go to the in-memory copy; none is a
                # Python-level filesystem write, so the active hook never trips.
                ro.record_ready("v2", LocalFile(video_id="v2", relative_path="A/B/Two.opus"), now=NOW)
                ro.record_legacy("v3", now=NOW)
                ro.record_unavailable("v4", reason="private", message="nope", now=NOW)
                ro.record_tombstone("v1", relative_path=None, reason="navidrome_delete", now=NOW)
                ro.set_meta("simulated", "yes", now=NOW)
                ro.create_pending_work("delete", "delete:/A/B/Two.opus", {"video_id": "v2"}, now=NOW)
                ro.request_sync(requested_by="forcesync", now=NOW)
                assert ro.consume_pending_sync_requests(run_id="run-sim", now=NOW) == 1
                ro.record_publish_journal("v5", "A/B/Five.opus", "run-sim", now=NOW)
                ro.integrity_check()
                assert ro.integrity_check() == []
                ids = [item.video_id for item in ro.list_items()]
                assert ids == ["v1", "v2", "v3", "v4"]
                counts = ro.connection.execute("SELECT COUNT(*) FROM library_items").fetchone()[0]
                assert counts == 4
            # Fresh read-only root with no DB: pure memory, not even a directory.
            empty_root = tmp_path / "empty-root"
            with StateStore.open(empty_root, read_only=True, clock=lambda: NOW) as sim:
                assert sim.read_only is True and sim.in_memory is True and sim.writable is True
                assert sim.is_new is True
                sim.record_ready("x", LocalFile(video_id="x", relative_path="X/x.opus"), now=NOW)
                sim.record_legacy("y", now=NOW)
                assert sim.get_item("x") is not None
                assert sim.integrity_check() == []
            assert not empty_root.exists()
        finally:
            guard.deactivate()

        after = tree_snapshot(root)
        assert after == before
        assert not (root / ".ytm-sync" / "state.sqlite3-wal").exists()
        assert not (root / ".ytm-sync" / "state.sqlite3-shm").exists()
        # Reopening read-only discards every simulation change.
        with StateStore.open(root, read_only=True) as ro2:
            assert [item.video_id for item in ro2.list_items()] == ["v1"]
            assert ro2.get_item("v1").state.value == "ready"
            assert ro2.get_meta("simulated") is None
            assert ro2.get_publish_journal("v5") is None
        assert tree_snapshot(root) == before
