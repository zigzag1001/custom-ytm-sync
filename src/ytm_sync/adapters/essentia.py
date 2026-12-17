"""CPU Essentia content tagging for newly encoded Opus files.

The tagger is the user's Opus-supporting fork, vendored under
``ytm_sync/vendor/essentia_tagger/`` from its actual temporary-WAV conversion
branch ``origin/copilot/create-wav-for-analysis`` (commit ``d1749f4``; the
fork's ``main`` reverted the earlier merged attempt, and Essentia's CPU
``MonoLoader`` cannot decode Ogg Opus directly).  That tagger converts the
Opus input to a temporary 16 kHz mono WAV with ``ffmpeg`` for analysis and
writes the tags back to the Opus file.  It runs as a separate Python subprocess
in single-file CPU mode (``--auto --single-file -w 1``), so a tagger crash or
OOM cannot take down the sync worker and no GPU is required.  The subprocess
adds ``GENRE`` / ``MOOD`` and ``ESSENTIA_GENRE`` / ``ESSENTIA_MOOD`` Vorbis
comments to the staged ``.opus`` file; the file is validated again by the
publish pipeline before it is committed to the library.

Only the CLI dependency on ``essentia-tensorflow`` lives in the Docker image
(and its model directory); importing this module never imports Essentia or
TensorFlow.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mutagen.oggopus import OggOpus

from ..config import EssentiaSettings
from ..errors import EssentiaTaggingError

logger = logging.getLogger("ytm_sync.essentia")


def bundled_tagger_script() -> Path:
    """Path to the vendored ``tag_music.py`` in this checkout/image."""

    return (
        Path(__file__).resolve().parent.parent
        / "vendor"
        / "essentia_tagger"
        / "tag_music.py"
    )


@dataclass(frozen=True, slots=True)
class EssentiaTagResult:
    """Tags read back from the staged file after the tagger ran."""

    video_id: str
    genres: tuple[str, ...] = ()
    moods: tuple[str, ...] = ()
    essentia_genres: tuple[str, ...] = ()
    essentia_moods: tuple[str, ...] = ()
    wrote_tags: bool = False
    duration_seconds: float = 0.0


def _comment_values(audio: OggOpus, key: str) -> tuple[str, ...]:
    try:
        raw = audio.get(key, [])
    except Exception:
        return ()
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray)):
        raw = [raw]
    values: list[str] = []
    for item in raw:
        if isinstance(item, (bytes, bytearray)):
            text = bytes(item).decode("utf-8", "replace").strip()
        else:
            text = str(item).strip()
        if text:
            values.append(text)
    return tuple(values)


def read_essentia_tags(
    path: Path,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return ``(GENRE, MOOD, ESSENTIA_GENRE, ESSENTIA_MOOD)`` from an Opus file."""

    audio = OggOpus(str(path))
    return (
        _comment_values(audio, "GENRE"),
        _comment_values(audio, "MOOD"),
        _comment_values(audio, "ESSENTIA_GENRE"),
        _comment_values(audio, "ESSENTIA_MOOD"),
    )


def _tail(text: str, limit: int = 800) -> str:
    cleaned = "\n".join(line.rstrip() for line in (text or "").splitlines() if line.strip())
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


class EssentiaTagger:
    """Invoke the vendored tagger in CPU single-file mode for one staged track."""

    def __init__(
        self,
        settings: EssentiaSettings,
        *,
        runner: Callable[..., Any] | None = None,
        python: str | None = None,
        tag_reader: Callable[
            [Path],
            tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]],
        ]
        | None = None,
    ) -> None:
        self.settings = settings
        self._runner = runner if runner is not None else subprocess.run
        self._python = python or settings.python or sys.executable
        self._tag_reader = tag_reader if tag_reader is not None else read_essentia_tags

    def script_path(self) -> Path:
        configured = (self.settings.script or "").strip()
        return Path(configured).expanduser() if configured else bundled_tagger_script()

    def log_dir_for(self, root: Path, video_id: str) -> Path:
        return Path(root) / ".ytm-sync" / "essentia-logs" / video_id

    def build_command(self, audio_path: Path, *, root: Path, video_id: str) -> list[str]:
        s = self.settings
        script = self.script_path()
        command = [
            self._python,
            str(script),
            str(audio_path),
            "--auto",
            "--single-file",
            "-w",
            "1",
            "-g",
            str(s.genres),
            "-gt",
            format(s.genre_threshold, "g"),
            "-mt",
            format(s.mood_threshold, "g"),
            "-gf",
            s.genre_format,
            "--max-duration",
            str(s.max_duration),
            "--log-dir",
            str(self.log_dir_for(root, video_id)),
        ]
        if s.model_dir.strip():
            command.extend(["--model-dir", str(Path(s.model_dir).expanduser())])
        if s.overwrite:
            command.append("--overwrite")
        return command

    def _environment(self) -> dict[str, str]:
        env = os.environ.copy()
        # TensorFlow prints CUDA/cuDNN availability chatter and oneDNN notices
        # to stderr even in pure CPU mode; the tagger's Docker entrypoint
        # suppresses these for clean logs.
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def tag(
        self,
        audio_path: Path,
        *,
        root: Path,
        video_id: str,
        title: str = "",
    ) -> EssentiaTagResult:
        """Tag one staged Opus file in CPU mode; raise EssentiaTaggingError on failure."""

        s = self.settings
        if not s.enabled:
            raise EssentiaTaggingError(
                "Essentia tagging is disabled (YTM_SYNC_ESSENTIA_ENABLED=0)"
            )
        target = Path(audio_path)
        if not target.is_file():
            raise EssentiaTaggingError(
                f"staged audio for Essentia tagging is missing: {target}"
            )
        script = self.script_path()
        if not script.is_file():
            raise EssentiaTaggingError(
                f"Essentia tagger script not found: {script}; install the bundled "
                "tagger or set YTM_SYNC_ESSENTIA_SCRIPT"
            )
        command = self.build_command(target, root=root, video_id=video_id)
        label = title or target.name
        logger.info(
            "Essentia tagging (CPU): %s [%s] (genres<=%d, genre_threshold=%g%%, "
            "mood_threshold=%g%%, format=%s, overwrite=%s, timeout=%gs) ...",
            label,
            video_id,
            s.genres,
            s.genre_threshold,
            s.mood_threshold,
            s.genre_format,
            s.overwrite,
            s.timeout,
        )
        logger.debug("Essentia command: %s", shlex.join(command))
        started = time.monotonic()
        try:
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=s.timeout,
                check=False,
                env=self._environment(),
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            raise EssentiaTaggingError(
                f"Essentia tagger timed out after {s.timeout:g}s for {video_id} "
                f"(elapsed {elapsed:.1f}s); CPU analysis is slow or stuck. "
                "The track was not published and will be retried."
            ) from exc
        except OSError as exc:
            raise EssentiaTaggingError(
                f"could not start Essentia tagger ({self._python!r} {script}): {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - runner failures are retryable
            raise EssentiaTaggingError(
                f"Essentia tagger runner failed for {video_id}: {type(exc).__name__}: {exc}"
            ) from exc
        elapsed = time.monotonic() - started
        returncode = getattr(completed, "returncode", 1)
        stdout = getattr(completed, "stdout", "") or ""
        stderr = getattr(completed, "stderr", "") or ""
        if returncode != 0:
            detail = _tail(stdout + "\n" + stderr)
            raise EssentiaTaggingError(
                f"Essentia tagger exited with code {returncode} for {video_id} "
                f"after {elapsed:.1f}s" + (f": {detail}" if detail else "")
            )
        combined = stdout + "\n" + stderr
        if "Error writing tags" in combined:
            raise EssentiaTaggingError(
                f"Essentia tagger could not write tags for {video_id}: {_tail(combined)}"
            )
        try:
            genres, moods, ess_genres, ess_moods = self._tag_reader(target)
        except Exception as exc:  # noqa: BLE001 - unreadable result is retryable
            raise EssentiaTaggingError(
                f"Essentia tagger finished for {video_id} but tags could not be "
                f"read back from the staged Opus: {type(exc).__name__}: {exc}"
            ) from exc
        wrote_tags = bool(ess_genres or ess_moods)
        if not wrote_tags:
            if not s.overwrite and (
                "Skipping genres" in stdout or "Skipping moods" in stdout
            ):
                logger.info(
                    "Essentia: existing GENRE/MOOD preserved for %s [%s] "
                    "(overwrite disabled); no new Essentia tags written",
                    label,
                    video_id,
                )
                return EssentiaTagResult(
                    video_id=video_id,
                    genres=genres,
                    moods=moods,
                    essentia_genres=ess_genres,
                    essentia_moods=ess_moods,
                    wrote_tags=False,
                    duration_seconds=elapsed,
                )
            raise EssentiaTaggingError(
                f"Essentia tagger exited 0 but wrote no Essentia genre/mood tags "
                f"for {video_id} after {elapsed:.1f}s"
                + (f": {_tail(combined)}" if combined.strip() else "")
            )
        logger.info(
            "Essentia tags written for %s [%s] in %.1fs: GENRE=%s; MOOD=%s",
            label,
            video_id,
            elapsed,
            "; ".join(genres) or "(none)",
            "; ".join(moods) or "(none)",
        )
        logger.debug(
            "Essentia confidence tags for %s: ESSENTIA_GENRE=%s; ESSENTIA_MOOD=%s",
            video_id,
            "; ".join(ess_genres) or "(none)",
            "; ".join(ess_moods) or "(none)",
        )
        return EssentiaTagResult(
            video_id=video_id,
            genres=genres,
            moods=moods,
            essentia_genres=ess_genres,
            essentia_moods=ess_moods,
            wrote_tags=True,
            duration_seconds=elapsed,
        )


__all__ = [
    "EssentiaTagResult",
    "EssentiaTagger",
    "bundled_tagger_script",
    "read_essentia_tags",
]
