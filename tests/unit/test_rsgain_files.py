"""Explicit-file rsgain Custom-mode command / runner tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ytm_sync.adapters.rsgain import ReplayGainError, RsgainAdapter
from ytm_sync.errors import ReadOnlyViolation


class RecordingRunner:
    def __init__(self, *, returncode: int = 0, stderr: str = "", error: BaseException | None = None) -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.error = error
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(command, self.returncode, "", self.stderr)


def test_command_files_maps_to_custom_no_album_equivalent(tmp_path: Path) -> None:
    files = [tmp_path / "Artist A" / "Album" / "Track One.opus", tmp_path / "b.mp3"]
    adapter = RsgainAdapter("/opt/rsgain")
    assert adapter.command_files(files) == [
        "/opt/rsgain",
        "custom",
        "-s",
        "i",
        "-c",
        "p",
        "-l",
        "-18",
        "-q",
        "-S",
        "--",
        str(files[0]),
        str(files[1]),
    ]
    assert adapter.command_files(files, skip_existing=False) == [
        "/opt/rsgain",
        "custom",
        "-s",
        "i",
        "-c",
        "p",
        "-l",
        "-18",
        "-q",
        "--",
        str(files[0]),
        str(files[1]),
    ]
    assert adapter.command_files([]) == []


def test_run_files_invokes_custom_once_for_all_explicit_files(tmp_path: Path) -> None:
    a = tmp_path / "a.opus"
    b = tmp_path / "Album With Spaces" / "b.flac"
    runner = RecordingRunner()
    adapter = RsgainAdapter(runner=runner, timeout=77.5)
    assert adapter.run_files(tmp_path, [a, b], skip_existing=True) is None
    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command[:11] == ["rsgain", "custom", "-s", "i", "-c", "p", "-l", "-18", "-q", "-S", "--"]
    assert command[11:] == [str(a), str(b)]
    assert "easy" not in command
    assert kwargs["timeout"] == 77.5
    assert kwargs["check"] is False and kwargs["shell"] is False
    assert kwargs["capture_output"] is True and kwargs["text"] is True


def test_run_files_force_rescan_omits_skip_existing(tmp_path: Path) -> None:
    runner = RecordingRunner()
    RsgainAdapter(runner=runner).run_files(tmp_path, [tmp_path / "changed.opus"], skip_existing=False)
    command, _ = runner.calls[0]
    assert "-S" not in command
    assert command[command.index("--") + 1 :] == [str(tmp_path / "changed.opus")]


def test_run_files_empty_is_a_noop_without_subprocess(tmp_path: Path) -> None:
    runner = RecordingRunner(error=AssertionError("runner must not be called for an empty file list"))
    assert RsgainAdapter(runner=runner).run_files(tmp_path, [], skip_existing=False) is None
    assert runner.calls == []


def test_run_files_read_only_guard_precedes_runner_and_validation(tmp_path: Path) -> None:
    runner = RecordingRunner(error=AssertionError("runner must not be called in read-only mode"))
    adapter = RsgainAdapter(runner=runner)
    with pytest.raises(ReadOnlyViolation):
        adapter.run_files(tmp_path, [tmp_path / "a.opus"], read_only=True)
    with pytest.raises(ReadOnlyViolation):
        adapter.run_files(tmp_path, [], read_only=True)
    assert runner.calls == []


def test_run_files_nonzero_exit_raises_with_stderr_tail(tmp_path: Path) -> None:
    runner = RecordingRunner(returncode=2, stderr="ERROR: cannot decode file 'bad.opus'\n")
    adapter = RsgainAdapter(runner=runner)
    with pytest.raises(ReplayGainError) as excinfo:
        adapter.run_files(tmp_path, [tmp_path / "bad.opus"], skip_existing=False)
    message = str(excinfo.value)
    assert "exited with code 2" in message
    assert "1 file(s) under" in message
    assert "cannot decode file" in message


def test_run_files_missing_binary_raises_clear_error(tmp_path: Path) -> None:
    runner = RecordingRunner(error=FileNotFoundError("No such file or directory: 'rsgain'"))
    with pytest.raises(ReplayGainError, match="executable not found"):
        RsgainAdapter("rsgain-missing", runner=runner).run_files(tmp_path, [tmp_path / "a.opus"])


def test_run_files_timeout_and_runner_exception_are_wrapped(tmp_path: Path) -> None:
    with pytest.raises(ReplayGainError, match="timed out"):
        RsgainAdapter(runner=RecordingRunner(error=subprocess.TimeoutExpired(["rsgain"], 1))).run_files(
            tmp_path, [tmp_path / "a.opus"]
        )
    with pytest.raises(ReplayGainError, match="failed to run"):
        RsgainAdapter(runner=RecordingRunner(error=RuntimeError("runner exploded"))).run_files(
            tmp_path, [tmp_path / "a.opus"]
        )


# ---------------------------------------------------------------------------
# Full-root Easy mode: full (-S) vs full-force (no -S)
# ---------------------------------------------------------------------------


def test_full_command_skip_existing_controls_dash_s(tmp_path: Path) -> None:
    root = tmp_path / "library"
    adapter = RsgainAdapter("/opt/rsgain")
    assert adapter.command(root) == ["/opt/rsgain", "easy", "-p", "no_album", "-S", str(root)]
    assert adapter.command(root, skip_existing=True) == [
        "/opt/rsgain",
        "easy",
        "-p",
        "no_album",
        "-S",
        str(root),
    ]
    # full-force: no -S, so already-tagged files are recomputed/rewritten.
    assert adapter.command(root, skip_existing=False) == [
        "/opt/rsgain",
        "easy",
        "-p",
        "no_album",
        str(root),
    ]


def test_run_skip_existing_false_uses_exact_force_argv(tmp_path: Path) -> None:
    root = tmp_path / "library"
    runner = RecordingRunner()
    adapter = RsgainAdapter(runner=runner, timeout=33.0)
    assert adapter.run(root, skip_existing=False) is None
    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command == ["rsgain", "easy", "-p", "no_album", str(root)]
    assert "-S" not in command
    assert kwargs["timeout"] == 33.0
    assert kwargs["check"] is False and kwargs["shell"] is False
    assert kwargs["capture_output"] is True and kwargs["text"] is True


def test_run_skip_existing_false_still_honours_read_only_guard(tmp_path: Path) -> None:
    runner = RecordingRunner(error=AssertionError("runner must not be called in read-only mode"))
    adapter = RsgainAdapter(runner=runner)
    with pytest.raises(ReadOnlyViolation):
        adapter.run(tmp_path, skip_existing=False, read_only=True)
    assert runner.calls == []


def test_run_skip_existing_false_failure_reports_exit_and_stderr(tmp_path: Path) -> None:
    runner = RecordingRunner(returncode=1, stderr="ERROR: cannot rewrite tags")
    adapter = RsgainAdapter(runner=runner)
    with pytest.raises(ReplayGainError) as excinfo:
        adapter.run(tmp_path, skip_existing=False)
    message = str(excinfo.value)
    assert "exited with code 1" in message
    assert "cannot rewrite tags" in message
