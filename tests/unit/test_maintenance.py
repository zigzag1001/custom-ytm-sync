"""Tests for incremental ReplayGain planning/execution (no real rsgain needed)."""

from __future__ import annotations

import copy
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ytm_sync.adapters.rsgain import ReplayGainError
from ytm_sync.adapters.state import StateStore
from ytm_sync.errors import ReadOnlyViolation
from ytm_sync.models import ReplaygainRecord, ReplaygainStatus
from ytm_sync.services.maintenance import (
    DIR_INDEX_META_KEY,
    DISCOVERY_FAST,
    DISCOVERY_FULL,
    DISCOVERY_SAFE,
    MODE_FULL,
    MODE_FULL_FORCE,
    MODE_INCREMENTAL,
    MODE_OFF,
    AudioFingerprint,
    DirectoryIndex,
    DirectoryIndexEntry,
    discover_audio_files,
    discover_audio_files_indexed,
    load_directory_index,
    parse_directory_index,
    plan_replaygain,
    run_replaygain_maintenance,
    serialize_directory_index,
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
        self.full_skip_existing: list[bool] = []  # -S flag used for each full call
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

    def run(
        self,
        root: Path,
        *,
        skip_existing: bool = True,
        read_only: bool = False,
    ) -> None:
        if read_only:
            raise ReadOnlyViolation("full ReplayGain is disabled in read-only mode")
        self.run_calls.append(Path(root))
        self.full_skip_existing.append(bool(skip_existing))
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
        # In-place edits do not change the directory mtime, so the default fast
        # discovery defers them to the audit; safe mode stats known files now.
        result = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW, discovery=DISCOVERY_SAFE
        )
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


# ---------------------------------------------------------------------------
# Directory-mtime discovery index
# ---------------------------------------------------------------------------


def _dir_mtime(path: Path) -> int:
    return path.stat().st_mtime_ns


def _restore_dir_mtime(path: Path, mtime_ns: int) -> None:
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, mtime_ns))


def test_directory_index_serialization_roundtrip_and_validation(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "Artist" / "Album" / "a.opus")
    make_audio(root / "Artist" / "Album" / "b.flac")
    make_audio(root / "root.mp3")
    discovery = discover_audio_files_indexed(
        root, None, now=UTC_NOW, force_full=True, discovery=DISCOVERY_FAST
    )
    assert discovery.index is not None
    assert discovery.full_scan is True
    assert discovery.files_statted == 3
    assert discovery.dirs_scanned == 3  # root, Artist, Artist/Album
    raw = serialize_directory_index(discovery.index)
    restored = parse_directory_index(raw)
    assert restored is not None
    assert dict(restored.dirs) == dict(discovery.index.dirs)
    assert restored.last_verified_at == UTC_NOW
    assert set(restored.dirs) == {"", "Artist", "Artist/Album"}
    assert restored.dirs[""].files == (("root.mp3", 15, 1_767_225_601_000_000_000),)
    assert restored.dirs[""].children == ("Artist",)
    assert restored.dirs["Artist"].children == ("Artist/Album",)

    payload = json.loads(raw)
    assert parse_directory_index(None) is None
    assert parse_directory_index("") is None
    assert parse_directory_index("{not json") is None
    assert parse_directory_index("[]") is None
    bad = copy.deepcopy(payload)
    bad["version"] = 99
    assert parse_directory_index(json.dumps(bad)) is None
    bad = copy.deepcopy(payload)
    bad["extensions"] = [".opus"]
    assert parse_directory_index(json.dumps(bad)) is None
    bad = copy.deepcopy(payload)
    bad["last_verified_at"] = "not-a-date"
    assert parse_directory_index(json.dumps(bad)) is None
    bad = copy.deepcopy(payload)
    del bad["dirs"][""]
    assert parse_directory_index(json.dumps(bad)) is None
    # Path traversal / absolute / backslash / wrong-parent entries are rejected.
    for bad_file in ("../escape.opus", "/abs.opus", "Artist\\Album\\a.opus", "Other/a.opus"):
        bad = copy.deepcopy(payload)
        bad["dirs"]["Artist/Album"]["files"][0][0] = bad_file
        assert parse_directory_index(json.dumps(bad)) is None, bad_file
    bad = copy.deepcopy(payload)
    bad["dirs"]["Artist"]["children"] = ["Artist/Album/Deep"]
    assert parse_directory_index(json.dumps(bad)) is None
    for key, value in (("mtime_ns", -1), ("mtime_ns", "5"), ("mtime_ns", True)):
        bad = copy.deepcopy(payload)
        bad["dirs"][""][key] = value
        assert parse_directory_index(json.dumps(bad)) is None
    bad = copy.deepcopy(payload)
    bad["dirs"][""]["files"][0][1] = -5
    assert parse_directory_index(json.dumps(bad)) is None
    bad = copy.deepcopy(payload)
    bad["dirs"][""]["files"][0][0] = "root.txt"  # not an RG extension
    assert parse_directory_index(json.dumps(bad)) is None


def test_fast_discovery_steady_state_stats_zero_files_and_new_external_file_is_immediate(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    make_audio(root / "Artist" / "Album" / "a.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        first = run_replaygain_maintenance(root, store, adapter, now=UTC_NOW)
        assert first.status == "ok"
        assert first.discovery == DISCOVERY_FAST
        assert first.dirs_scanned == 3  # root, Artist, Artist/Album
        assert first.dirs_cached == 0
        assert first.files_statted == 1
        assert load_directory_index(store) is not None
        adapter.calls.clear()
        adapter.file_calls.clear()

        # Steady state: every directory is cached; no audio file is statted.
        second = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=1)
        )
        assert second.status == "ok"
        assert second.candidates == 0
        assert second.up_to_date == 1
        assert second.dirs_scanned == 0
        assert second.dirs_cached == 3
        assert second.files_statted == 0
        assert adapter.calls == []

        # A new external file in an existing album directory changes only that
        # directory's mtime, so it is discovered immediately without an audit.
        new_path = make_audio(root / "Artist" / "Album" / "External New.mp3")
        third = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=2)
        )
        assert third.status == "ok"
        assert third.discovery == DISCOVERY_FAST
        assert third.total_files == 2
        assert third.candidates == 1
        assert third.new_files == 1
        assert third.changed_files == 0
        assert third.up_to_date == 1
        assert third.dirs_scanned == 1  # only Artist/Album rescanned
        assert third.dirs_cached == 2  # root + Artist still cached
        assert third.files_statted == 2  # both files in the changed directory
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["External New.mp3"]
        assert adapter.file_calls[0]["files"] == [new_path]
        assert adapter.file_calls[0]["skip_existing"] is True
        # The index now carries post-scan facts for the new file, so the next
        # pass is a zero-stat zero-call steady state again.
        fourth = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=3)
        )
        assert fourth.files_statted == 0
        assert fourth.candidates == 0
        assert len(adapter.file_calls) == 1


def test_fast_defers_in_place_edit_until_audit_and_audit_catches_it(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "Artist" / "Album" / "a.opus", b"original-a")
    b = make_audio(root / "Artist" / "Album" / "b.flac", b"original-b")
    album_dir = root / "Artist" / "Album"
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.file_calls.clear()
        original_dir_mtime = _dir_mtime(album_dir)

        # In-place content change with changed size + mtime, but the directory
        # entry set is unchanged.  Restore the dir mtime so the test is
        # independent of filesystem-specific directory timestamp behaviour.
        a.write_bytes(b"original-a plus an in-place edit")
        st = a.stat()
        os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns + 6_000_000_000))
        _restore_dir_mtime(album_dir, original_dir_mtime)

        before_audit = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(hours=1)
        )
        assert before_audit.status == "ok"
        assert before_audit.candidates == 0
        assert before_audit.up_to_date == 2
        assert before_audit.files_statted == 0
        assert before_audit.dirs_cached == 3
        assert adapter.file_calls == []  # fast trusts cached fingerprints

        # At the 24h audit boundary every directory is rescanned and statted;
        # the modified file is detected, force-rescanned without -S, and only
        # that file is passed to rsgain.
        audit_now = UTC_NOW + timedelta(hours=24)
        audit = run_replaygain_maintenance(root, store, adapter, now=audit_now)
        assert audit.status == "ok"
        assert audit.candidates == 1
        assert audit.new_files == 0
        assert audit.changed_files == 1
        assert audit.up_to_date == 1
        assert audit.processed == 1
        assert audit.dirs_scanned == 3
        assert audit.dirs_cached == 0
        assert audit.files_statted == 2
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["a.opus"]
        assert adapter.file_calls[0]["skip_existing"] is False
        restored = load_directory_index(store)
        assert restored is not None
        assert restored.last_verified_at == audit_now

        # The audit refreshed the index with post-scan facts: fast is a no-op
        # again (until the next audit window).
        after_audit = run_replaygain_maintenance(
            root, store, adapter, now=audit_now + timedelta(minutes=5)
        )
        assert after_audit.candidates == 0
        assert after_audit.files_statted == 0
        assert after_audit.dirs_cached == 3
        assert len(adapter.file_calls) == 1


def test_fast_audit_hours_zero_never_audits_but_full_force_still_does(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "Artist" / "Album" / "a.opus", b"original")
    album_dir = root / "Artist" / "Album"
    adapter = FakeRsgain()
    adapter.full_touch = [a]
    with _store(root) as store:
        assert run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW, audit_hours=0.0
        ).status == "ok"
        adapter.file_calls.clear()
        dir_mtime = _dir_mtime(album_dir)
        a.write_bytes(b"changed while audit disabled")
        os.utime(a, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns + 1_000_000_000))
        _restore_dir_mtime(album_dir, dir_mtime)
        # Years later: audit_hours=0 means the index is trusted indefinitely.
        late = run_replaygain_maintenance(
            root,
            store,
            adapter,
            now=UTC_NOW + timedelta(days=365),
            audit_hours=0.0,
        )
        assert late.candidates == 0
        assert adapter.file_calls == []
        # Explicit full-force ignores the index and recomputes everything.
        forced = run_replaygain_maintenance(
            root,
            store,
            adapter,
            mode=MODE_FULL_FORCE,
            now=UTC_NOW + timedelta(days=365, minutes=1),
            audit_hours=0.0,
        )
        assert forced.status == "ok"
        assert adapter.run_calls == [root]
        assert adapter.full_skip_existing == [False]
        assert adapter.file_calls == []
        assert forced.processed == 1


def test_fast_hint_path_forces_parent_directory_rescan_when_dir_mtime_is_stale(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    make_audio(root / "Artist" / "Album" / "a.opus")
    album_dir = root / "Artist" / "Album"
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.file_calls.clear()
        dir_mtime = _dir_mtime(album_dir)
        new_rel = "Artist/Album/Just Downloaded.opus"
        make_audio(root / new_rel)
        _restore_dir_mtime(album_dir, dir_mtime)  # simulate lagging dir mtime

        # Without a hint, fast discovery trusts the stale dir mtime and misses it.
        missed = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=1)
        )
        assert missed.total_files == 1
        assert missed.candidates == 0
        assert adapter.file_calls == []

        # Sync passes just-published paths as hints: the parent dir is forced
        # open and the new file is found/scanned regardless of its mtime.
        hinted = run_replaygain_maintenance(
            root,
            store,
            adapter,
            now=UTC_NOW + timedelta(minutes=2),
            hint_paths=[new_rel],
        )
        assert hinted.total_files == 2
        assert hinted.candidates == 1
        assert hinted.new_files == 1
        assert hinted.up_to_date == 1
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["Just Downloaded.opus"]
        assert adapter.file_calls[0]["skip_existing"] is True
        # Index now includes the hinted file and records post-scan facts.
        rows = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(rows) == {"Artist/Album/a.opus", new_rel}
        assert rows[new_rel].mtime_ns == (root / new_rel).stat().st_mtime_ns


def test_safe_discovery_stats_known_files_and_catches_in_place_edits_without_audit(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    make_audio(root / "Artist" / "Album" / "a.opus", b"original-a")
    b = make_audio(root / "Artist" / "Album" / "b.flac", b"original-b")
    album_dir = root / "Artist" / "Album"
    adapter = FakeRsgain()
    with _store(root) as store:
        first = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW, discovery=DISCOVERY_SAFE
        )
        assert first.status == "ok"
        assert first.discovery == DISCOVERY_SAFE
        assert first.files_statted == 2
        adapter.file_calls.clear()
        original_dir_mtime = _dir_mtime(album_dir)

        # Steady state in safe mode still stats every known audio file.
        steady = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(hours=1), discovery=DISCOVERY_SAFE
        )
        assert steady.candidates == 0
        assert steady.files_statted == 2
        assert steady.dirs_cached == 3
        assert steady.dirs_scanned == 0
        assert adapter.file_calls == []
        # Safe-mode verification refreshes the audit timestamp.
        index = load_directory_index(store)
        assert index is not None and index.last_verified_at == UTC_NOW + timedelta(hours=1)

        # In-place edit within an unchanged directory is caught immediately.
        b.write_bytes(b"original-b now changed in place")
        os.utime(b, ns=(b.stat().st_atime_ns, b.stat().st_mtime_ns + 3_000_000_000))
        _restore_dir_mtime(album_dir, original_dir_mtime)
        changed = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(hours=2), discovery=DISCOVERY_SAFE
        )
        assert changed.status == "ok"
        assert changed.candidates == 1
        assert changed.changed_files == 1
        assert changed.new_files == 0
        assert changed.up_to_date == 1
        assert changed.files_statted == 2  # discovery statted both known files
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["b.flac"]
        assert adapter.file_calls[0]["skip_existing"] is False


def test_full_discovery_mode_ignores_and_clears_index_and_detects_in_place_edits(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "Artist" / "Album" / "a.opus", b"original-a")
    make_audio(root / "Artist" / "Album" / "b.flac", b"original-b")
    album_dir = root / "Artist" / "Album"
    adapter = FakeRsgain()
    with _store(root) as store:
        # First a fast baseline creates an index.
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        assert load_directory_index(store) is not None
        adapter.file_calls.clear()
        dir_mtime = _dir_mtime(album_dir)
        a.write_bytes(b"in-place change while in full discovery mode")
        os.utime(a, ns=(a.stat().st_atime_ns, a.stat().st_mtime_ns + 4_000_000_000))
        _restore_dir_mtime(album_dir, dir_mtime)

        full = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=1), discovery=DISCOVERY_FULL
        )
        assert full.status == "ok"
        assert full.discovery == DISCOVERY_FULL
        assert full.candidates == 1
        assert full.changed_files == 1
        assert full.dirs_scanned == 3
        assert full.dirs_cached == 0
        assert full.files_statted == 2
        assert len(adapter.file_calls) == 1
        assert _names(adapter.file_calls[0]) == ["a.opus"]
        assert adapter.file_calls[0]["skip_existing"] is False
        # The old fast index was cleared, so switching back rebuilds it.
        assert load_directory_index(store) is None

        adapter.file_calls.clear()
        back_to_fast = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=2), discovery=DISCOVERY_FAST
        )
        assert back_to_fast.status == "ok"
        assert back_to_fast.discovery == DISCOVERY_FAST
        assert back_to_fast.dirs_scanned == 3
        assert back_to_fast.files_statted == 2
        assert back_to_fast.candidates == 0
        assert adapter.file_calls == []
        assert load_directory_index(store) is not None


def test_corrupt_or_missing_index_falls_back_to_full_scan_and_is_repaired(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    make_audio(root / "Artist" / "Album" / "a.opus")
    adapter = FakeRsgain()
    with _store(root) as store:
        assert run_replaygain_maintenance(root, store, adapter, now=UTC_NOW).status == "ok"
        adapter.file_calls.clear()
        # Corrupt the persisted index directly.
        store.set_meta(DIR_INDEX_META_KEY, "{broken", now=UTC_NOW)
        assert load_directory_index(store) is None
        repaired = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=1)
        )
        assert repaired.status == "ok"
        assert repaired.dirs_scanned == 3
        assert repaired.files_statted == 1
        assert repaired.candidates == 0
        assert adapter.file_calls == []
        index = load_directory_index(store)
        assert index is not None
        assert set(index.dirs) == {"", "Artist", "Artist/Album"}
        # A valid index whose extension set is stale is also rebuilt.
        raw = store.get_meta(DIR_INDEX_META_KEY)
        assert raw is not None
        payload = json.loads(raw)
        payload["extensions"] = [".opus"]
        store.set_meta(DIR_INDEX_META_KEY, json.dumps(payload), now=UTC_NOW)
        stale_ext = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=2)
        )
        assert stale_ext.dirs_scanned == 3
        assert stale_ext.files_statted == 1
        assert stale_ext.candidates == 0
        assert adapter.file_calls == []


# ---------------------------------------------------------------------------
# Full-force mode
# ---------------------------------------------------------------------------


def test_full_force_runs_easy_without_skip_existing_and_refreshes_ledger(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    b = make_audio(root / "b.flac")
    adapter = FakeRsgain()
    adapter.full_touch = [a, b]
    with _store(root) as store:
        # Seed an existing ledger that looks current; full-force must ignore it.
        store.update_replaygain_files(
            [ReplaygainRecord("a.opus", a.stat().st_size, a.stat().st_mtime_ns)],
            now=UTC_NOW,
        )
        result = run_replaygain_maintenance(
            root, store, adapter, mode=MODE_FULL_FORCE, now=UTC_NOW
        )
        assert result.status == "ok"
        assert result.mode == MODE_FULL_FORCE
        assert result.candidates == 2
        assert result.processed == 2
        assert result.total_files == 2
        assert adapter.run_calls == [root]
        assert adapter.full_skip_existing == [False]  # no -S: force rewrite
        assert adapter.file_calls == []
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {"a.opus", "b.flac"}
        for rel in ("a.opus", "b.flac"):
            assert ledger[rel].status == "ok"
            assert ledger[rel].mtime_ns == (root / rel).stat().st_mtime_ns
        # Following incremental pass is a zero-call no-op: the fast index was
        # refreshed with post-run facts even though full-force walked everything.
        adapter.file_calls.clear()
        after = run_replaygain_maintenance(
            root, store, adapter, now=UTC_NOW + timedelta(minutes=1)
        )
        assert after.status == "ok"
        assert after.candidates == 0
        assert after.files_statted == 0
        assert adapter.run_calls == [root]
        assert adapter.file_calls == []


def test_full_mode_still_uses_skip_existing_true(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    a = make_audio(root / "a.opus")
    adapter = FakeRsgain()
    adapter.full_touch = [a]
    with _store(root) as store:
        result = run_replaygain_maintenance(
            root, store, adapter, mode=MODE_FULL, now=UTC_NOW
        )
        assert result.status == "ok"
        assert result.mode == MODE_FULL
        assert adapter.run_calls == [root]
        assert adapter.full_skip_existing == [True]


def test_full_force_failure_leaves_ledger_unchanged_and_retry_succeeds(
    tmp_path: Path,
) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    adapter = FakeRsgain()
    adapter.full_error = "rsgain exited with code 1: cannot rewrite tags"
    with _store(root) as store:
        failed = run_replaygain_maintenance(
            root, store, adapter, mode=MODE_FULL_FORCE, now=UTC_NOW
        )
        assert failed.status == "failed"
        assert failed.mode == MODE_FULL_FORCE
        assert failed.candidates == 1
        assert "cannot rewrite tags" in failed.error
        assert adapter.full_skip_existing == [False]
        assert store.list_replaygain_files() == []
        assert "full ReplayGain sweep failed; the ReplayGain ledger was left unchanged for retry" in failed.notes
        adapter.full_error = None
        adapter.full_touch = [root / "a.opus"]
        retry = run_replaygain_maintenance(
            root, store, adapter,
            mode=MODE_FULL_FORCE,
            now=UTC_NOW + timedelta(minutes=1),
        )
        assert retry.status == "ok"
        assert [r.relative_path for r in store.list_replaygain_files()] == ["a.opus"]


def test_read_only_full_force_plans_without_calls_or_state_writes(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    make_audio(root / "a.opus")
    make_audio(root / "b.flac")
    adapter = FakeRsgain()
    with StateStore.open(root, read_only=True, clock=_clock) as ro:
        result = run_replaygain_maintenance(
            root,
            ro,
            adapter,
            mode=MODE_FULL_FORCE,
            read_only=True,
            now=UTC_NOW,
        )
        assert result.status == "would_run"
        assert result.mode == MODE_FULL_FORCE
        assert result.candidates == 2
        assert result.total_files == 2
        assert "would force-recompute ReplayGain for 2 audio file(s)" in " ".join(result.notes)
        assert "existing tags rewritten" in " ".join(result.notes)
        assert adapter.calls == []
        assert ro.list_replaygain_files() == []
    assert not (root / ".ytm-sync").exists()
