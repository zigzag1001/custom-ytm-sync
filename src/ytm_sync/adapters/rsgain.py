"""ReplayGain adapter: thin wrapper around ``rsgain easy -p no_album -S <root>``.

``rsgain`` rewrites audio files in place, so the adapter refuses to run in
read-only mode before touching the injected runner.  The subprocess never uses
a shell, always has an explicit timeout and a nonzero exit status raises
:class:`ReplayGainError` carrying a bounded tail of stderr.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from ..errors import ReadOnlyViolation

__all__ = ["ReplayGainError", "RsgainAdapter"]

#: Maximum number of stderr characters included in :class:`ReplayGainError`.
STDERR_TAIL_CHARS = 2000


class ReplayGainError(RuntimeError):
    """ReplayGain tagging failed (missing binary, timeout, or nonzero exit)."""


def _stderr_text(stderr: object) -> str:
    if stderr is None:
        return ""
    if isinstance(stderr, (bytes, bytearray)):
        return bytes(stderr).decode("utf-8", errors="replace")
    return str(stderr)


def _stderr_tail(stderr: object, *, limit: int = STDERR_TAIL_CHARS) -> str:
    """Return the last ``limit`` characters of stderr, stripped for a message."""

    text = _stderr_text(stderr).strip()
    if len(text) <= limit:
        return text
    return "…" + text[-limit:]


class RsgainAdapter:
    """Run ReplayGain tagging over one library root."""

    def __init__(
        self,
        executable: str = "rsgain",
        *,
        timeout: float = 1800.0,
        runner: Callable[..., Any] = subprocess.run,
        logger: Any = None,
    ) -> None:
        self._executable = executable
        self._timeout = timeout
        self._runner = runner
        self._logger = logger if logger is not None else logging.getLogger(__name__)

    @property
    def executable(self) -> str:
        return self._executable

    @property
    def timeout(self) -> float:
        return self._timeout

    def command(self, root: Path) -> list[str]:
        """Return the exact argv used for ``root`` (no shell involved)."""

        return [str(self._executable), "easy", "-p", "no_album", "-S", str(root)]

    def run(self, root: Path, *, read_only: bool = False) -> None:
        """Apply ReplayGain under ``root``.

        Raises :class:`ReadOnlyViolation` without invoking the runner when
        ``read_only`` is true.  Otherwise raises :class:`ReplayGainError` if
        the executable is missing, the run times out, or the exit status is
        nonzero.  Returns ``None`` on success.
        """

        if read_only:
            raise ReadOnlyViolation(
                f"ReplayGain tagging is disabled in read-only mode (rsgain would modify files under {root})"
            )

        command = self.command(root)
        self._log("debug", f"running ReplayGain: {command!r}")
        try:
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,
                shell=False,
            )
        except FileNotFoundError as exc:
            raise ReplayGainError(f"rsgain executable not found: {self._executable!r}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ReplayGainError(f"rsgain timed out after {self._timeout} seconds for {root}") from exc
        except TimeoutError as exc:
            raise ReplayGainError(f"rsgain timed out after {self._timeout} seconds for {root}") from exc
        except OSError as exc:
            raise ReplayGainError(f"rsgain could not be executed ({self._executable!r}): {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - surface any runner failure as ReplayGainError
            raise ReplayGainError(f"rsgain failed to run ({type(exc).__name__}): {exc}") from exc

        returncode = getattr(completed, "returncode", None)
        if returncode == 0:
            return None

        stderr = getattr(completed, "stderr", None)
        tail = _stderr_tail(stderr)
        message = f"rsgain exited with code {returncode} for {root}"
        if tail:
            message += f": {tail}"
        raise ReplayGainError(message)

    # ------------------------------------------------------------------ helpers
    def _log(self, level: str, message: str) -> None:
        logger = self._logger
        if logger is None:
            return
        try:
            method = getattr(logger, level, None)
            if callable(method):
                method(message)
            elif callable(logger):
                logger(message)
        except Exception:  # noqa: BLE001 - logging must never affect the run
            pass
