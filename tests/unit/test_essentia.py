"""Unit tests for the CPU Essentia tagger adapter (no Essentia import needed)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ytm_sync.adapters.essentia import (
    EssentiaTagResult,
    EssentiaTagger,
    bundled_tagger_script,
    read_essentia_tags,
)
from ytm_sync.config import EssentiaSettings
from ytm_sync.errors import EssentiaTaggingError


def _staged(tmp_path: Path) -> Path:
    work = tmp_path / "music" / ".ytm-sync" / "work" / "run1" / "VID1"
    work.mkdir(parents=True, exist_ok=True)
    audio = work / "ytm-sync-staged.opus"
    audio.write_bytes(b"fake staged opus bytes")
    return audio


def _flag_value(command: list[str], flag: str) -> str:
    index = command.index(flag)
    return command[index + 1]


def _ok_tags(*args: Any) -> tuple[tuple[str, ...], ...]:
    return (
        ("Electronic - House", "Pop - Dance Pop"),
        ("Energetic",),
        ("Electronic---House: 22.00%, Pop---Dance Pop: 12.50%",),
        ("energetic: 2.10%",),
    )


class _Runner:
    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: str = "🎸 Essentia Tagger [LIVE]\n   ✅ Tags written\n",
        stderr: str = "",
        error: BaseException | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.error = error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> Any:
        self.calls.append((command, kwargs))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            returncode=self.returncode, stdout=self.stdout, stderr=self.stderr
        )


def test_bundled_tagger_script_and_license_are_vendored() -> None:
    script = bundled_tagger_script()
    assert script.is_file()
    text = script.read_text(encoding="utf-8")
    assert "Essentia" in text and "ESSENTIA_GENRE" in text and "OggOpus" in text
    vendor = script.parent
    assert (vendor / "LICENSE").is_file()
    assert "MIT License" in (vendor / "LICENSE").read_text(encoding="utf-8")
    downloads = (vendor / "download_models.sh").read_text(encoding="utf-8")
    for model in (
        "discogs-effnet-bs64-1.pb",
        "genre_discogs400-discogs-effnet-1.pb",
        "mtg_jamendo_moodtheme-discogs-effnet-1.pb",
    ):
        assert model in downloads
    note = (vendor / "VENDOR.md").read_text(encoding="utf-8")
    assert "zigzag1001/opus_Essentia-to-Metadata" in note
    assert "d1749f4f7b979e216bbd51be08bd8e03e53b4384" in note
    assert "origin/copilot/create-wav-for-analysis" in note
    assert "_load_audio_for_analysis" in note
    assert "verbatim files" in note


def test_command_defaults_match_manual_run_flags_in_cpu_single_file_mode(
    tmp_path: Path,
) -> None:
    settings = EssentiaSettings(enabled=True, model_dir="/app/essentia_models")
    adapter = EssentiaTagger(settings, python="/usr/local/bin/python")
    audio = _staged(tmp_path)
    command = adapter.build_command(audio, root=tmp_path / "music", video_id="VID1")
    assert command[:3] == [
        "/usr/local/bin/python",
        str(bundled_tagger_script()),
        str(audio),
    ]
    assert "--auto" in command and "--single-file" in command
    assert _flag_value(command, "-w") == "1"
    assert _flag_value(command, "-g") == "5"
    assert _flag_value(command, "-gt") == "10"
    assert _flag_value(command, "-mt") == "0.5"
    assert _flag_value(command, "-gf") == "parent_child"
    assert _flag_value(command, "--max-duration") == "300"
    assert _flag_value(command, "--log-dir") == str(
        tmp_path / "music" / ".ytm-sync" / "essentia-logs" / "VID1"
    )
    # Paths are expanded via pathlib (on Windows ``/x`` becomes ``\x``); the
    # Linux image keeps the POSIX form.
    assert _flag_value(command, "--model-dir") == str(Path("/app/essentia_models"))
    # --overwrite is appended as a flag, last.
    assert command[-1] == "--overwrite"
    for forbidden in ("--dry-run", "--no-genres", "--no-moods", "--library", "--quiet"):
        assert forbidden not in command


def test_command_respects_overrides_and_omits_empty_model_dir(tmp_path: Path) -> None:
    settings = EssentiaSettings(
        enabled=True,
        genres=3,
        genre_threshold=15.5,
        mood_threshold=1.2,
        genre_format="child_only",
        overwrite=False,
        max_duration=0,
        model_dir="",
    )
    adapter = EssentiaTagger(settings, python="/venv/bin/python")
    audio = _staged(tmp_path)
    command = adapter.build_command(audio, root=tmp_path / "music", video_id="VID1")
    assert _flag_value(command, "-g") == "3"
    assert _flag_value(command, "-gt") == "15.5"
    assert _flag_value(command, "-mt") == "1.2"
    assert _flag_value(command, "-gf") == "child_only"
    assert _flag_value(command, "--max-duration") == "0"
    assert "--overwrite" not in command
    assert "--model-dir" not in command
    assert command[0] == "/venv/bin/python"

    custom = EssentiaSettings(
        enabled=True,
        script=str(tmp_path / "my-tagger.py"),
        python="/opt/py",
        model_dir="/models",
    )
    cmd2 = EssentiaTagger(custom).build_command(audio, root=tmp_path / "music", video_id="VID1")
    assert cmd2[0] == "/opt/py"
    assert cmd2[1] == str(tmp_path / "my-tagger.py")
    assert _flag_value(cmd2, "--model-dir") == str(Path("/models"))


def test_tag_success_returns_readback_tags_and_runner_environment(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = EssentiaSettings(enabled=True, model_dir="/app/essentia_models")
    runner = _Runner()
    adapter = EssentiaTagger(settings, python="/usr/local/bin/python", runner=runner, tag_reader=_ok_tags)
    audio = _staged(tmp_path)
    with caplog.at_level(logging.INFO, logger="ytm_sync.essentia"):
        result = adapter.tag(audio, root=tmp_path / "music", video_id="VID1", title="Track One")
    assert isinstance(result, EssentiaTagResult)
    assert result.wrote_tags is True
    assert result.video_id == "VID1"
    assert result.genres == ("Electronic - House", "Pop - Dance Pop")
    assert result.moods == ("Energetic",)
    assert result.essentia_moods == ("energetic: 2.10%",)
    assert result.duration_seconds >= 0.0
    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command == adapter.build_command(audio, root=tmp_path / "music", video_id="VID1")
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["timeout"] == 300.0
    assert kwargs["check"] is False
    env = kwargs["env"]
    assert env["TF_CPP_MIN_LOG_LEVEL"] == "3"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PYTHONUNBUFFERED"] == "1"
    # The tagger is never given cookies/config/network credentials.
    assert not any("NAVI_PASS" in part or "NTFY" in part for part in command)
    assert "Essentia tagging (CPU): Track One [VID1]" in caplog.text
    assert "Essentia tags written for Track One [VID1]" in caplog.text
    assert "Electronic - House" in caplog.text


def test_tag_nonzero_exit_is_retryable_error_with_output_tail(tmp_path: Path) -> None:
    runner = _Runner(returncode=1, stdout="🎵 Processing: x.opus\n   ⚠️ Error analyzing: cannot decode opus\n", stderr="fatal details")
    adapter = EssentiaTagger(EssentiaSettings(enabled=True), runner=runner, tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError) as excinfo:
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")
    message = str(excinfo.value)
    assert "Essentia tagger exited with code 1 for VID1" in message
    assert "cannot decode opus" in message
    assert "fatal details" in message


def test_tag_timeout_is_reported_and_track_is_retried_later(tmp_path: Path) -> None:
    runner = _Runner(error=subprocess.TimeoutExpired(["python", "tag_music.py"], 300.0))
    adapter = EssentiaTagger(EssentiaSettings(enabled=True, timeout=123.0), runner=runner, tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError) as excinfo:
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")
    message = str(excinfo.value)
    assert "timed out after 123s for VID1" in message
    assert "not published and will be retried" in message
    assert len(runner.calls) == 1
    assert runner.calls[0][1]["timeout"] == 123.0


def test_tag_missing_interpreter_or_launch_failure_is_retryable(tmp_path: Path) -> None:
    runner = _Runner(error=FileNotFoundError("No such file or directory: '/missing/python'"))
    adapter = EssentiaTagger(EssentiaSettings(enabled=True), python="/missing/python", runner=runner, tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError, match="could not start Essentia tagger"):
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")


def test_tag_write_error_detected_even_when_exit_code_is_zero(tmp_path: Path) -> None:
    runner = _Runner(
        returncode=0,
        stdout="🎵 Processing: x.opus\n   ⚠️ Error writing tags: Permission denied\n   ✅ Tags written\n",
    )
    adapter = EssentiaTagger(EssentiaSettings(enabled=True), runner=runner, tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError, match="could not write tags for VID1"):
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")


def test_tag_silent_no_write_detected_by_readback(tmp_path: Path) -> None:
    # Exit 0 and the tagger's generic "Tags written" line are not trusted: the
    # staged file itself must carry ESSENTIA_* tags (overwrite enabled).
    runner = _Runner(returncode=0, stdout="🎵 Processing: x.opus\n   ✅ Tags written\n")
    adapter = EssentiaTagger(
        EssentiaSettings(enabled=True),
        runner=runner,
        tag_reader=lambda p: (("Pop",), (), (), ()),
    )
    with pytest.raises(EssentiaTaggingError) as excinfo:
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")
    message = str(excinfo.value)
    assert "exited 0 but wrote no Essentia genre/mood tags for VID1" in message


def test_tag_unreadable_readback_is_retryable(tmp_path: Path) -> None:
    runner = _Runner()

    def broken_reader(path: Path) -> tuple[tuple[str, ...], ...]:
        raise OSError("corrupt opus header")

    adapter = EssentiaTagger(EssentiaSettings(enabled=True), runner=runner, tag_reader=broken_reader)
    with pytest.raises(EssentiaTaggingError, match="tags could not be read back"):
        adapter.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")


def test_overwrite_disabled_preserves_existing_tags_as_success(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runner = _Runner(
        returncode=0,
        stdout="🎵 Processing: x.opus\n     ⏭️  Skipping genres (already has GENRE tag)\n     ⏭️  Skipping moods (already has MOOD tag)\n   ✅ Tags written\n",
    )
    adapter = EssentiaTagger(
        EssentiaSettings(enabled=True, overwrite=False),
        runner=runner,
        tag_reader=lambda p: (("Existing",), ("Calm",), (), ()),
    )
    audio = _staged(tmp_path)
    with caplog.at_level(logging.INFO, logger="ytm_sync.essentia"):
        result = adapter.tag(audio, root=tmp_path / "music", video_id="VID1")
    assert result.wrote_tags is False
    assert result.genres == ("Existing",)
    assert "existing GENRE/MOOD preserved for ytm-sync-staged.opus [VID1]" in caplog.text
    command, _ = runner.calls[0]
    assert "--overwrite" not in command


def test_missing_script_or_disabled_settings_fail_before_launch(tmp_path: Path) -> None:
    runner = _Runner()
    missing = EssentiaTagger(
        EssentiaSettings(enabled=True, script=str(tmp_path / "nope.py")),
        runner=runner,
        tag_reader=_ok_tags,
    )
    with pytest.raises(EssentiaTaggingError, match="Essentia tagger script not found"):
        missing.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")
    assert runner.calls == []
    disabled = EssentiaTagger(EssentiaSettings(enabled=False), runner=runner, tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError, match="Essentia tagging is disabled"):
        disabled.tag(_staged(tmp_path), root=tmp_path / "music", video_id="VID1")
    assert runner.calls == []


def test_missing_staged_file_is_an_error(tmp_path: Path) -> None:
    adapter = EssentiaTagger(EssentiaSettings(enabled=True), runner=_Runner(), tag_reader=_ok_tags)
    with pytest.raises(EssentiaTaggingError, match="staged audio for Essentia tagging is missing"):
        adapter.tag(tmp_path / "gone.opus", root=tmp_path, video_id="VID1")


def test_read_essentia_tags_helper_is_exported() -> None:
    # Actual OggOpus readback is exercised end-to-end in the Docker/live tests;
    # here just guard the public surface.
    assert callable(read_essentia_tags)
