"""Tests for incremental ReplayGain planning/execution (no real rsgain needed)."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ytm_sync.adapters.rsgain import ReplayGainError
from ytm_sync.adapters.state import StateStore
from ytm_sync.errors import ReadOnlyViolation
from ytm_sync.models import ReplaygainRecord, ReplaygainStatus
from ytm_sync.services.maintenance import (
    MODE_FULL,
    MODE_INCREMENTAL,
    MODE_OFF,
    AudioFingerprint,
    discover_audio_files,
    plan_replaygain,
    run_replaygain_maintenance,
)

UTC_NOW = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _clock() -> datetime:
    return UTC_NOW


def make_audio(path: Path, data: bytes = b"fake-audio-data") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    # Deterministic mtime for fingerprints (2026-01-01T00:00:00Z + 1s).
    stamp = 1_767_225_601_000_000_000
    os.utime(path, ns=(stamp, stamp))
    return path


class FakeRsgain:
    """Records full-root and explicit-file invocations and bumps mtimes."""

    def __init__(self) -> None:
        self.run_calls: list[Path] = []  # full-root sweeps
        self.file_calls: list[dict] = []  # explicit-file invocations
        self.calls: list[tuple] = []
        self.fail_paths: set[str] = set()
        self.fail_message = "simulated rsgain failure"
        self.fatal_error: str | None = None
        self.full_error: str | None = None
        self.full_touch: list[Path] = []
        self._touch_counter = 0

    def _touch(self, path: Path) -> None:
        self._touch_counter += 1
        st = path.stat()
        new_mtime = st.st_mtime_ns + (self._touch_counter * 1_000_000_000)
        os.utime(path, ns=(st.st_atime_ns, new_mtime))

    def run(self, root: Path, *, read_only: bool = False) -> None:
        if read_only:
            raise ReadOnlyViolation("full ReplayGain is disabled in read-only mode")
        self.run_calls.append(Path(root))
        self.calls.append(("full", Path(root)))
        if self.full_error is not None:
            raise ReplayGainError(self.full_error)
        for path in self.full_touch:
            self._touch(Path(path))

    def run_files(
        self,
        root: Path,
        files,
        *,
        skip_existing: bool = True,
        read_only: bool = False,
    ) -> None:
        if read_only:
            raise ReadOnlyViolation("ReplayGain is disabled in read-only mode")
        paths = [Path(f) for f in files]
        record = {"root": Path(root), "files": paths, "skip_existing": skip_existing}
        self.file_calls.append(record)
        self.calls.append(("files", paths, skip_existing))
        if self.fatal_error is not None:
            raise ReplayGainError(self.fatal_error)
        if any(str(path) in self.fail_paths for path in paths):
            raise ReplayGainError(self.fail_message)
        for path in paths:
            self._touch(path)


def _store(root: Path) -> StateStore:
    return StateStore.open(root, read_only=False, clock=_clock)


def _names(call: dict) -> list[str]:
    return [p.name for p in call["files"]]


# ---------------------------------------------------------------------------
# Pure discovery / planning
# ---------------------------------------------------------------------------


def test_discover_audio_files_sorts_filters_and_ignores_control_dirs(tmp_path: Path) -> None:
    make_audio(tmp_path / "z.opus")
    make_audio(tmp_path / "Album" / "a.MP3")
    make_audio(tmp_path / "Album" / "c.flac")
    make_audio(tmp_path / "Album" / "d.m4a")
    make_audio(tmp_path / "loose.mkv")  # rsgain-supported extension
    (tmp_path / "notes.txt").write_text("not audio", encoding="utf-8")
    (tmp_path / "Album" / "cover.jpg").write_bytes(b"jpg")
    make_audio(tmp_path / "playlists" / "ignored.opus")
    make_audio(tmp_path / ".hidden" / "ignored.opus")
    make_audio(tmp_path / ".ytm-sync" / "work" / "ignored.opus")
    make_audio(tmp_path / ".ytm-sync" / "trash" / "ignored.opus")
    make_audio(tmp_path / ".tmp_ytdl" / "ignored.opus")

    found = discover_audio_files(tmp_path)
    assert [f.relative_path for f in found] == [
        "Album/a.MP3",
        "Album/c.flac",
        "Album/d.m4a",
        "loose.mkv",
        "z.opus",
    ]
    assert all(f.size_bytes > 0 and f.mtime_ns > 0 for f in found)
    assert all(f.path.is_absolute() for f in found)


def test_discover_audio_files_skips_symlinks(tmp_path: Path) -> None:
    target = make_audio(tmp_path / "real.opus")
    try:
        os.symlink(target, tmp_path / "link.opus")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted on this platform/account")
    found = discover_audio_files(tmp_path)
    assert [f.relative_path for f in found] == ["real.opus"]


def test_plan_replaygain_classifies_new_unchanged_changed_failed_and_stale() -> None:
    def fp(name: str, size: int = 100, mtime: int = 111) -> AudioFingerprint:
        return AudioFingerprint(name, Path("/lib") / name, size, mtime)

    files = [
        fp("new.opus", 10, 100),
        fp("same.flac", 20, 200),
        fp("size-changed.mp3", 31, 300),
        fp("mtime-changed.m4a", 40, 401),
        fp("failed.ogg", 50, 500),
    ]
    ledger = [
        ReplaygainRecord("same.flac", 20, 200, status=ReplaygainStatus.OK.value),
        ReplaygainRecord("size-changed.mp3", 30, 300, status="ok"),
        ReplaygainRecord("mtime-changed.m4a", 40, 400, status="ok"),
        ReplaygainRecord("failed.ogg", 50, 500, status="failed", last_error="boom"),
        ReplaygainRecord("gone.wav", 1, 1, status="ok"),
    ]
    plan = plan_replaygain(files, ledger)
    assert [f.relative_path for f in plan.new_files] == ["new.opus"]
    assert [f.relative_path for f in plan.up_to_date] == ["same.flac"]
    assert [f.relative_path for f in plan.changed_files] == [
        "size-changed.mp3",
        "mtime-changed.m4a",
        "failed.ogg",
    ]
    assert plan.stale_ledger_paths == ("gone.wav",)
    assert plan.candidate_count == 4
    assert [f.relative_path for f in plan.candidates] == [
        "new.opus",
        "size-changed.mp3",
        "mtime-changed.m4a",
        "failed.ogg",
    ]


# ---------------------------------------------------------------------------
# Incremental execution
# ---------------------------------------------------------------------------


def test_incremental_baseline_scans_with_skip_existing_then_second_pass_is_noop(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "Artist" / "Album" / "a.opus")
    b = make_audio(root / "Artist" / "Album" / "b.flac")
    adapter = FakeRsgain()
    with _store(root) as store:
        first = run_replaygain_maintenance(
            root, store, adapter, mode=MODE_INCREMENTAL, now=UTC_NOW
        )
        assert first.status == "ok"
        assert first.mode == MODE_INCREMENTAL
        assert first.total_files == 2
        assert first.new_files == 2
        assert first.changed_files == 0
        assert first.processed == 2
        assert first.failed_files == 0
        assert first.candidates == 2
        # Baseline: all files passed explicitly as one batch, with -S.
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["a.opus", "b.flac"]
        assert adapter.file_calls[0]["skip_existing"] is True
        assert adapter.run_calls == []
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {"Artist/Album/a.opus", "Artist/Album/b.flac"}
        for path in (a, b):
            rel = path.relative_to(root).as_posix()
            row = ledger[rel]
            stat = path.stat()
            assert row.status == "ok"
            assert row.size_bytes == stat.st_size
            assert row.mtime_ns == stat.st_mtime_ns
            assert row.last_error is None
            assert row.scanned_at == UTC_NOW

        # Second pass: nothing changed -> rsgain is not invoked at all.
        calls_before = list(adapter.calls)
        second = run_replaygain_maintenance(
            root, store, adapter, mode=MODE_INCREMENTAL, now=UTC_NOW + timedelta(minutes=5)
        )
        assert second.status == "ok"
        assert second.candidates == 0
        assert second.new_files == 0
        assert second.changed_files == 0
        assert second.processed == 0
        assert second.up_to_date == 2
        assert adapter.calls == calls_before
        assert "up to date" in " ".join(second.notes)


def test_incremental_scans_only_newly_added_external_audio(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.calls.clear()
        adapter.file_calls.clear()

        # A file placed under the root by some other tool (no ytm-sync local row).
        loose = make_audio(root / "External" / "New Track.mp3")
        result = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert result.status == "ok"
        assert result.candidates == 1
        assert result.new_files == 1
        assert result.changed_files == 0
        assert result.up_to_date == 1
        assert result.processed == 1
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["New Track.mp3"]
        assert adapter.file_calls[0]["files"] == [loose]
        assert adapter.file_calls[0]["skip_existing"] is True
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {"a.opus", "External/New Track.mp3"}
        assert ledger["External/New Track.mp3"].mtime_ns == loose.stat().st_mtime_ns


def test_incremental_changed_or_repaired_files_are_force_rescanned_without_skip_existing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus", b"original")
    b = make_audio(root / "b.ogg", b"original-b")
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.file_calls.clear()
        # External modification: size + mtime change.
        a.write_bytes(b"original plus more")
        st = a.stat()
        os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))
        # Same-size content replacement with changed mtime.
        b.write_bytes(b"replaced-b")
        os.utime(b, ns=(st.st_atime_ns, b.stat().st_mtime_ns + 8_000_000_000))
        result = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert result.status == "ok"
        assert result.new_files == 0
        assert result.changed_files == 2
        assert result.up_to_date == 0
        assert len(adapter.file_calls) == 1
        call = adapter.file_calls[0]
        assert _names(call) == ["a.opus", "b.ogg"]
        assert call["skip_existing"] is False  # force rescan, stale RG tags cannot skip
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        for rel in ("a.opus", "b.ogg"):
            assert ledger[rel].mtime_ns == (root / rel).stat().st_mtime_ns
            assert ledger[rel].status == "ok"


def test_incremental_prunes_ledger_for_deleted_files(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    b = make_audio(root / "b.flac")
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.calls.clear()
        b.unlink()
        result = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert result.status == "ok"
        assert result.candidates == 0
        assert result.pruned == 1
        assert adapter.calls == []
        assert [r.relative_path for r in store.list_replaygain_files()] == ["a.opus"]


def test_incremental_batches_respect_configured_batch_size(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    for index in range(5):
        make_audio(root / f"Album/track{index}.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        result = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW, batch_size=2
        )
        assert result.status == "ok"
        assert result.processed == 5
        assert [len(call["files"]) for call in adapter.file_calls] == [2, 2, 1]
        assert all(call["skip_existing"] is True for call in adapter.file_calls)


def test_batch_failure_falls_back_per_file_and_retries_only_failed_next_run(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    bad = make_audio(root / "bad.opus")
    c = make_audio(root / "c.opus")
    adapter = FakeRsgain()
    adapter.fail_paths = {str(bad)}
    adapter.fail_message = "simulated corrupt file"
    with _store(root) as store:
        first = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert first.status == "failed"
        assert first.candidates == 3
        assert first.processed == 2
        assert first.failed_files == 1
        assert "simulated corrupt file" in first.error
        # One batch attempt, then per-file retries.
        assert len(adapter.file_calls) == 4
        assert _names(adapter.file_calls[0]) == ["a.opus", "bad.opus", "c.opus"]
        assert [_names(call) for call in adapter.file_calls[1:]] == [
            ["a.opus"],
            ["bad.opus"],
            ["c.opus"],
        ]
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert ledger["a.opus"].status == "ok"
        assert ledger["c.opus"].status == "ok"
        assert ledger["bad.opus"].status == "failed"
        assert "simulated corrupt file" in (ledger["bad.opus"].last_error or "")
        assert "1 of 3" in " ".join(second_note for second_note in first.notes)

        # Next pass: only the failed file is retried, force-rescanned (no -S).
        adapter.fail_paths.clear()
        adapter.file_calls.clear()
        second = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert second.status == "ok"
        assert second.candidates == 1
        assert second.changed_files == 1
        assert second.new_files == 0
        assert second.processed == 1
        assert second.failed_files == 0
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["bad.opus"]
        assert adapter.file_calls[0]["skip_existing"] is False
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert ledger["bad.opus"].status == "ok"
        assert ledger["bad.opus"].last_error is None


def test_fatal_launch_error_marks_batch_failed_without_n_per_file_retries(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    for name in ("a.opus", "b.opus", "c.opus"):
        make_audio(root / name)
    adapter = FakeRsgain()
    adapter.fatal_error = "rsgain executable not found: 'rsgain'"
    with _store(root) as store:
        result = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert result.status == "failed"
        assert result.candidates == 3
        assert result.processed == 0
        assert result.failed_files == 3
        assert "executable not found" in result.error
        assert len(adapter.file_calls) == 1  # no pointless per-file retries
        ledger = store.list_replaygain_files()
        assert all(r.status == "failed" for r in ledger)
        assert all("executable not found" in (r.last_error or "") for r in ledger)


def test_errors_are_redacted_before_persisting_to_ledger(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    adapter = FakeRsgain()
    adapter.fail_paths = {str(a)}
    adapter.fail_message = "failed with token super-secret-token"
    with _store(root) as store:
        result = run_replaygain_maintenance(
            root,
            store,
            adapter,
            now=UTC_NOW,
            redact=lambda value: str(value).replace("super-secret-token", "***"),
        )
        assert result.status == "failed"
        assert "super-secret-token" not in result.error
        ledger = store.get_replaygain_file("a.opus")
        assert ledger is not None and ledger.status == "failed"
        assert "super-secret-token" not in (ledger.last_error or "")
        assert "***" in (ledger.last_error or "")


# ---------------------------------------------------------------------------
# Full sweep / off / read-only / missing adapter
# ---------------------------------------------------------------------------


def test_full_mode_runs_legacy_root_sweep_and_refreshes_ledger(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    b = make_audio(root / "b.flac")
    adapter = FakeRsgain()
    adapter.full_touch = [a, b]
    with _store(root) as store:
        # Seed a stale row to verify pruning in full mode.
        store.update_replaygain_files(
            [ReplaygainRecord("gone.opus", 1, 1)], now=UTC_NOW
        )
        first = run_replaygain_maintenance(root, store, adapter, mode=MODE_FULL, now=UTC_NOW)
        assert first.status == "ok"
        assert first.mode == MODE_FULL
        assert first.total_files == 2
        assert first.processed == 2
        assert first.pruned == 1
        assert adapter.run_calls == [root]
        assert adapter.file_calls == []
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {"a.opus", "b.flac"}
        assert ledger["a.opus"].mtime_ns == a.stat().st_mtime_ns
        assert ledger["b.flac"].mtime_ns == b.stat().st_mtime_ns

        # Full mode always sweeps again, even when the ledger is current.
        adapter.run_calls.clear()
        second = run_replaygain_maintenance(root, store, adapter, mode=MODE_FULL, now=UTC_NOW)
        assert second.status == "ok"
        assert adapter.run_calls == [root]


def test_full_mode_failure_leaves_ledger_for_retry(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    adapter.full_error = "rsgain exited with code 1: corrupt file"
    with _store(root) as store:
        failed = run_replaygain_maintenance(root, store, adapter, mode=MODE_FULL, now=UTC_NOW)
        assert failed.status == "failed"
        assert "corrupt file" in failed.error
        assert store.list_replaygain_files() == []
        adapter.full_error = None
        adapter.full_touch = [root / "a.opus"]
        retry = run_replaygain_maintenance(root, store, adapter, mode=MODE_FULL, now=UTC_NOW)
        assert retry.status == "ok"
        assert [r.relative_path for r in store.list_replaygain_files()] == ["a.opus"]


def test_mode_off_disables_rsgain_and_leaves_ledger_untouched(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        result = run_replaygain_maintenance(root, store, adapter, mode=MODE_OFF, now=UTC_NOW)
        assert result.status == "disabled"
        assert adapter.calls == []
        assert store.list_replaygain_files() == []
        assert "disabled" in " ".join(result.notes).lower()


def test_read_only_incremental_plans_without_calls_or_ledger_writes(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    # Establish a baseline in a writable store.
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.calls.clear()
        adapter.file_calls.clear()
        make_audio(root / "new" / "b.mp3")

    before_rows = None
    with StateStore.open(root, read_only=True, clock=_clock) as ro:
        before_rows = ro.list_replaygain_files()
        planned = run_replaygain_maintenance(
            root, ro, adapter, mode=MODE_INCREMENTAL, read_only=True, now=UTC_NOW
        )
        assert planned.status == "would_run"
        assert planned.candidates == 1
        assert planned.new_files == 1
        assert planned.changed_files == 0
        assert planned.up_to_date == 1
        assert "would run ReplayGain" in " ".join(planned.notes)
        assert adapter.calls == []  # no rsgain invocation in read-only mode
        assert ro.list_replaygain_files() == before_rows  # snapshot not mutated by planning

def test_read_only_reports_up_to_date_when_ledger_matches(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.calls.clear()
    with StateStore.open(root, read_only=True, clock=_clock) as ro:
        result = run_replaygain_maintenance(
            root, ro, adapter, mode=MODE_INCREMENTAL, read_only=True, now=UTC_NOW
        )
        assert result.status == "ok"
        assert result.candidates == 0
        assert result.up_to_date == 1
        assert adapter.calls == []


def test_read_only_full_reports_would_run_and_never_calls_adapter(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    make_audio(root / "b.flac")
    adapter = FakeRsgain()
    with StateStore.open(root, read_only=True, clock=_clock) as ro:
        result = run_replaygain_maintenance(
            root, ro, adapter, mode=MODE_FULL, read_only=True, now=UTC_NOW
        )
        assert result.status == "would_run"
        assert result.total_files == 2
        assert result.candidates == 2
        assert "full ReplayGain" in " ".join(result.notes)
        assert adapter.calls == []
        assert ro.list_replaygain_files() == []
    # Empty root: full read-only has nothing to run.
    empty = tmp_path / "empty"
    empty.mkdir()
    with StateStore.open(empty, read_only=True, clock=_clock) as ro:
        result = run_replaygain_maintenance(
            empty, ro, adapter, mode=MODE_FULL, read_only=True, now=UTC_NOW
        )
        assert result.status == "ok"
        assert adapter.calls == []


def test_missing_adapter_fails_write_but_read_only_can_plan(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    with _store(root) as store:
        failed = run_replaygain_maintenance(root, store, None, now=UTC_NOW)
        assert failed.status == "failed"
        assert "not configured" in failed.error
        assert store.list_replaygain_files() == []
    with StateStore.open(root, read_only=True, clock=_clock) as ro:
        planned = run_replaygain_maintenance(root, ro, None, read_only=True, now=UTC_NOW)
        assert planned.status == "would_run"
        assert planned.candidates == 1
