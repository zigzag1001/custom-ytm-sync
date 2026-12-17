"""Tests for the rsgain ReplayGain adapter (runner is always injected/faked)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ytm_sync.adapters.rsgain import STDERR_TAIL_CHARS, ReplayGainError, RsgainAdapter, _stderr_tail
from ytm_sync.errors import ReadOnlyViolation


class RecordingRunner:
    """Fake ``subprocess.run``: records argv/kwargs and returns/raises as told."""

    def __init__(self, *, returncode: int = 0, stdout: str = "", stderr: str = "", error: BaseException | None = None) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.error = error
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


# ---------------------------------------------------------------------------
# Exact argv / invocation contract
# ---------------------------------------------------------------------------


def test_default_argv_is_exact(tmp_path):
    root = tmp_path / "library"
    runner = RecordingRunner()
    adapter = RsgainAdapter(runner=runner)

    assert adapter.run(root) is None

    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command == ["rsgain", "easy", "-p", "no_album", "-S", str(root)]
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["timeout"] == 1800.0
    assert kwargs["check"] is False
    assert kwargs["shell"] is False


def test_custom_executable_and_timeout_are_used(tmp_path):
    root = tmp_path / "music"
    runner = RecordingRunner()
    adapter = RsgainAdapter("/opt/rsgain/bin/rsgain", timeout=42.5, runner=runner)

    assert adapter.run(root) is None

    command, kwargs = runner.calls[0]
    assert command == ["/opt/rsgain/bin/rsgain", "easy", "-p", "no_album", "-S", str(root)]
    assert kwargs["timeout"] == 42.5
    assert kwargs["shell"] is False
    assert adapter.executable == "/opt/rsgain/bin/rsgain"
    assert adapter.timeout == 42.5
    assert adapter.command(root) == command


def test_root_is_passed_verbatim_as_single_argument(tmp_path):
    root = tmp_path / "Artist With Spaces" / "Album"
    runner = RecordingRunner()
    RsgainAdapter(runner=runner).run(root)
    command, _ = runner.calls[0]
    assert command[-1] == str(root)
    assert command[0:5] == ["rsgain", "easy", "-p", "no_album", "-S"]


# ---------------------------------------------------------------------------
# Read-only guard
# ---------------------------------------------------------------------------


def test_read_only_raises_without_invoking_runner(tmp_path):
    root = tmp_path / "library"
    runner = RecordingRunner(error=AssertionError("runner must not be invoked in read-only mode"))
    adapter = RsgainAdapter(runner=runner)

    with pytest.raises(ReadOnlyViolation):
        adapter.run(root, read_only=True)

    assert runner.calls == []
    assert not root.exists()
    assert list(tmp_path.iterdir()) == []


def test_read_only_guard_also_applies_to_custom_executable(tmp_path):
    runner = RecordingRunner(error=AssertionError("runner must not be invoked in read-only mode"))
    adapter = RsgainAdapter("rsgain-custom", runner=runner)
    with pytest.raises(ReadOnlyViolation):
        adapter.run(tmp_path, read_only=True)
    assert runner.calls == []


def test_explicit_read_only_false_runs(tmp_path):
    runner = RecordingRunner(returncode=0)
    RsgainAdapter(runner=runner).run(tmp_path, read_only=False)
    assert len(runner.calls) == 1


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_nonzero_exit_raises_replaygain_error_with_stderr_tail(tmp_path):
    root = tmp_path / "library"
    stderr = "scanning...\nERROR: could not write tag to Artist/Album/Track.opus\n"
    runner = RecordingRunner(returncode=3, stdout="stdout noise", stderr=stderr)
    adapter = RsgainAdapter(runner=runner)

    with pytest.raises(ReplayGainError) as excinfo:
        adapter.run(root)

    message = str(excinfo.value)
    assert "rsgain exited with code 3" in message
    assert str(root) in message
    assert "ERROR: could not write tag to Artist/Album/Track.opus" in message
    assert "stdout noise" not in message
    assert excinfo.value.__cause__ is None
    assert len(runner.calls) == 1  # no internal retry


def test_nonzero_exit_without_stderr_still_raises_with_code(tmp_path):
    runner = RecordingRunner(returncode=1, stdout="only stdout", stderr="")
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(runner=runner).run(tmp_path)
    message = str(excinfo.value)
    assert "rsgain exited with code 1" in message
    assert "only stdout" not in message
    assert not message.endswith(": ")


def test_nonzero_exit_with_none_stderr(tmp_path):
    runner = RecordingRunner(returncode=2, stderr="")
    runner.stderr = None  # type: ignore[assignment]
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(runner=runner).run(tmp_path)
    assert "rsgain exited with code 2" in str(excinfo.value)


def test_stderr_tail_is_bounded_and_keeps_the_end(tmp_path):
    head = "HEAD-MARKER-" + ("a" * 6000)
    tail = "TAIL-MARKER-" + ("z" * 200)
    stderr = head + "\n" + tail
    runner = RecordingRunner(returncode=1, stderr=stderr)

    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(runner=runner).run(tmp_path)

    message = str(excinfo.value)
    assert "HEAD-MARKER" not in message
    assert "TAIL-MARKER" in message
    assert "rsgain exited with code 1" in message
    # The retained tail is bounded (ellipsis prefix + STDERR_TAIL_CHARS + fixed message parts).
    assert len(message) < len(str(tmp_path)) + STDERR_TAIL_CHARS + 120


def test_bytes_stderr_is_decoded_for_the_tail(tmp_path):
    runner = RecordingRunner(returncode=1)
    runner.stderr = b"ERROR: bad bytes \xff here"  # type: ignore[assignment]
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(runner=runner).run(tmp_path)
    message = str(excinfo.value)
    assert "ERROR: bad bytes" in message
    assert "here" in message
    assert "rsgain exited with code 1" in message


def test_timeout_expired_becomes_replaygain_error(tmp_path):
    root = tmp_path / "library"
    command = ["rsgain", "easy", "-p", "no_album", "-S", str(root)]
    runner = RecordingRunner(error=subprocess.TimeoutExpired(command, 1800.0, output="partial", stderr="still running"))
    adapter = RsgainAdapter(runner=runner)

    with pytest.raises(ReplayGainError) as excinfo:
        adapter.run(root)

    message = str(excinfo.value)
    assert "timed out" in message
    assert "1800" in message
    assert str(root) in message
    assert len(runner.calls) == 1
    assert not isinstance(excinfo.value, subprocess.TimeoutExpired)


def test_builtin_timeout_error_is_reported_as_timeout(tmp_path):
    runner = RecordingRunner(error=TimeoutError("timed out"))
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(timeout=5.0, runner=runner).run(tmp_path)
    message = str(excinfo.value)
    assert "timed out" in message
    assert "5.0" in message


def test_missing_binary_becomes_replaygain_error(tmp_path):
    runner = RecordingRunner(error=FileNotFoundError(2, "No such file or directory", "rsgain"))
    adapter = RsgainAdapter("rsgain", runner=runner)

    with pytest.raises(ReplayGainError) as excinfo:
        adapter.run(tmp_path)

    message = str(excinfo.value)
    assert "rsgain executable not found" in message
    assert "'rsgain'" in message
    assert len(runner.calls) == 1


def test_other_os_error_becomes_replaygain_error(tmp_path):
    runner = RecordingRunner(error=PermissionError(13, "Access is denied", "rsgain"))
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter("C:/tools/rsgain.exe", runner=runner).run(tmp_path)
    message = str(excinfo.value)
    assert "rsgain could not be executed" in message
    assert "C:/tools/rsgain.exe" in message
    assert "Access is denied" in message


def test_unexpected_runner_exception_is_wrapped(tmp_path):
    runner = RecordingRunner(error=RuntimeError("runner exploded"))
    with pytest.raises(ReplayGainError) as excinfo:
        RsgainAdapter(runner=runner).run(tmp_path)
    assert "runner exploded" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_broken_logger_does_not_affect_run(tmp_path):
    class ExplodingLogger:
        def debug(self, message):
            raise RuntimeError("logger broken")

        def warning(self, message):
            raise RuntimeError("logger broken")

    runner = RecordingRunner(returncode=0)
    assert RsgainAdapter(runner=runner, logger=ExplodingLogger()).run(tmp_path) is None
    assert len(runner.calls) == 1


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        (None, ""),
        ("", ""),
        ("  \n\t ", ""),
        ("plain error", "plain error"),
        ("  surrounded \n", "surrounded"),
        (b"bytes error\n", "bytes error"),
    ],
)
def test_stderr_tail_helper(stderr, expected):
    assert _stderr_tail(stderr) == expected


def test_stderr_tail_helper_truncates_to_requested_limit():
    text = "x" * 50 + "TAIL"
    result = _stderr_tail(text, limit=10)
    assert result == "…" + ("x" * 6 + "TAIL")
