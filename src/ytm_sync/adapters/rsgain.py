"""ReplayGain adapter: full-root Easy mode and explicit-file Custom mode.

Two invocation styles are exposed:

* :meth:`RsgainAdapter.run` / :meth:`RsgainAdapter.command` — the whole-root
  Easy-mode sweep ``rsgain easy -p no_album [-S] <root>``.  ``skip_existing``
  defaults to true (legacy ``-S``); ``skip_existing=False`` (used by
  ``YTM_SYNC_REPLAYGAIN_MODE=full-force``) removes ``-S`` so existing
  ReplayGain tags are rewritten.
* :meth:`RsgainAdapter.run_files` / :meth:`RsgainAdapter.command_files` —
  ``rsgain custom -s i -c p -l -18 -q [-S] -- <files...>`` for explicit
  new/changed files.  The flags reproduce the ``no_album`` Easy-mode preset
  (standard ReplayGain 2.0 tags, album tags disabled, target -18 LUFS,
  positive clipping protection, default max-peak/Opus/ID3v2 settings) so both
  modes write equivalent tags.  ``skip_existing`` maps to ``-S``.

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

    def command(self, root: Path, *, skip_existing: bool = True) -> list[str]:
        """Return the exact Easy-mode argv for ``root`` (no shell involved).

        ``skip_existing=True`` adds ``-S`` (legacy ``full`` behaviour);
        ``skip_existing=False`` omits it so rsgain force-recomputes/rewrites
        ReplayGain tags for already-tagged files (``full-force``).
        """

        command = [str(self._executable), "easy", "-p", "no_album"]
        if skip_existing:
            command.append("-S")
        command.append(str(root))
        return command

    def command_files(
        self,
        files: Sequence[Path],
        *,
        skip_existing: bool = True,
    ) -> list[str]:
        """Return the exact argv for explicit-file Custom-mode tagging.

        ``skip_existing=True`` adds ``-S`` (skip files already carrying
        ReplayGain information); ``False`` force-rescans/rewrites them.
        Empty ``files`` yields an empty argv and is treated as a no-op by
        :meth:`run_files`.
        """

        if not files:
            return []
        command = [
            str(self._executable),
            "custom",
            "-s",
            "i",  # TagMode=write ReplayGain tags (custom default is scan-only)
            "-c",
            "p",  # clipping protection: positive gain adjustment
            "-l",
            "-18",  # same target loudness as the no_album Easy preset
            "-q",
        ]
        if skip_existing:
            command.append("-S")
        command.append("--")
        command.extend(str(path) for path in files)
        return command

    def run(
        self,
        root: Path,
        *,
        skip_existing: bool = True,
        read_only: bool = False,
    ) -> None:
        """Apply ReplayGain over the whole ``root`` (Easy mode).

        Raises :class:`ReadOnlyViolation` without invoking the runner when
        ``read_only`` is true.  Otherwise raises :class:`ReplayGainError` if
        the executable is missing, the run times out, or the exit status is
        nonzero.  Returns ``None`` on success.
        """

        if read_only:
            raise ReadOnlyViolation(
                f"ReplayGain tagging is disabled in read-only mode (rsgain would modify files under {root})"
            )

        self._run_command(
            self.command(root, skip_existing=skip_existing),
            context=str(root),
        )

    def run_files(
        self,
        root: Path,
        files: Sequence[Path],
        *,
        skip_existing: bool = True,
        read_only: bool = False,
    ) -> None:
        """Apply ReplayGain to explicit files (Custom mode).

        Only ``files`` are opened/scanned; no directory walk is delegated to
        rsgain.  An empty file list is a no-op and invokes no subprocess.
        Raises :class:`ReadOnlyViolation` before touching the runner in
        read-only mode; any execution failure becomes :class:`ReplayGainError`.
        """

        if read_only:
            raise ReadOnlyViolation(
                f"ReplayGain tagging is disabled in read-only mode (rsgain would modify files under {root})"
            )
        if not files:
            return None
        command = self.command_files(files, skip_existing=skip_existing)
        self._run_command(command, context=f"{len(files)} file(s) under {root}")
        return None

    def _run_command(self, command: list[str], *, context: str) -> None:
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
            raise ReplayGainError(f"rsgain timed out after {self._timeout} seconds for {context}") from exc
        except TimeoutError as exc:
            raise ReplayGainError(f"rsgain timed out after {self._timeout} seconds for {context}") from exc
        except OSError as exc:
            raise ReplayGainError(f"rsgain could not be executed ({self._executable!r}): {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - surface any runner failure as ReplayGainError
            raise ReplayGainError(f"rsgain failed to run ({type(exc).__name__}): {exc}") from exc

        returncode = getattr(completed, "returncode", None)
        if returncode == 0:
            return None

        stderr = getattr(completed, "stderr", None)
        tail = _stderr_tail(stderr)
        message = f"rsgain exited with code {returncode} for {context}"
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
