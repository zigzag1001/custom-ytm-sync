"""Essentia CPU content-tagging integration tests (task-14).

New downloads are content-tagged on the *staged* Opus after base metadata /
artwork tagging and before the write-ahead journal / atomic publish.  These
tests drive the real sync + PublishService + CLI pipeline with
``FakeEssentia`` injected through ``Fakes.adapters(essentia=...)`` (no real
Essentia / TensorFlow is imported or executed):

* success: tagger runs once on the staged file, final published bytes/facts/
  ledger/playlist/logs/cold copy all reflect the post-Essentia bytes, existing
  READY tracks are never re-tagged;
* disabled default: no tagger, no marker, unchanged pipeline;
* failure: no publish, no destination file, retryable state + warning + partial
  exit, staged work cleaned, later retry redownloads/tags/publishes;
* repeated failure stays retryable; post-tag validation failure (unreadable or
  wrong embedded id) is retryable instead of publishing corrupted audio;
* reuse-existing destination skips Essentia and never rewrites the file;
* read-only planning never invokes Essentia and creates nothing;
* CLI logging around the hook (fake adapter DEBUG lines; real EssentiaTagger
  adapter with an injected fake runner/tag_reader for the default CPU command
  line and INFO/DEBUG logs, still without importing Essentia/TF);
* deployment static checks for the Docker image, vendored tagger and env docs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import (
    FAKE_ESSENTIA_MARKER,
    FAKE_TAG_MAGIC,
    FakeClock,
    FakeEssentia,
    FakeRsgain,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    listed,
    make_info,
    make_settings,
    playlist_listing,
    snapshot_diff,
    snapshot_tree,
    write_fake_audio,
)

from ytm_sync.adapters.essentia import EssentiaTagger, bundled_tagger_script
from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.state import StateStore
from ytm_sync.domain import naming
from ytm_sync.errors import EssentiaTaggingError
from ytm_sync.exit_codes import EXIT_OK, EXIT_PARTIAL_FAILURE
from ytm_sync.models import ItemState, OutcomeKind, ResolvedMetadata
from ytm_sync.services.publish import PublishService
from ytm_sync.services.sync import run_sync
from ytm_sync.state_paths import root_key

import ytm_sync.cli as cli_module
import ytm_sync.services.sync as sync_module

TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (DEBUG|INFO|WARNING|ERROR)\s+(.*)$",
    re.MULTILINE,
)

CLI_ENV_KEYS = (
    "OUTPUT_DIRS",
    "YTM_SYNC_READ_ONLY",
    "YTM_SYNC_LOG_LEVEL",
    "YTM_SYNC_STATE_DIR",
    "YTM_SYNC_ESSENTIA_ENABLED",
    "YTM_SYNC_ESSENTIA_GENRES",
    "YTM_SYNC_ESSENTIA_GENRE_THRESHOLD",
    "YTM_SYNC_ESSENTIA_MOOD_THRESHOLD",
    "YTM_SYNC_ESSENTIA_GENRE_FORMAT",
    "YTM_SYNC_ESSENTIA_OVERWRITE",
    "YTM_SYNC_ESSENTIA_TIMEOUT",
    "YTM_SYNC_ESSENTIA_MAX_DURATION",
    "YTM_SYNC_ESSENTIA_MODEL_DIR",
    "YTM_SYNC_ESSENTIA_SCRIPT",
    "YTM_SYNC_ESSENTIA_PYTHON",
    "YTM_SYNC_RETRY_MAX_ATTEMPTS",
    "YTM_SYNC_RETRY_BASE_SECONDS",
    "YTM_SYNC_RETRY_MAX_SECONDS",
    "YTM_SYNC_RETRY_JITTER",
    "YTM_SYNC_REPLAYGAIN_MODE",
    "YTM_SYNC_REPLAYGAIN_DISCOVERY",
    "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS",
    "YTM_SYNC_REPLAYGAIN_BATCH_SIZE",
    "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS",
    "YTDL_NO_MUSICBRAINZ",
    "NTFY_URL",
    "NAVI_URL",
    "NAVI_USER",
    "NAVI_PASS",
    "SALT",
    "NAVI_PATH_MAP",
)


@pytest.fixture(autouse=True)
def _restore_logging():
    """Undo process-global console logging after in-process CLI tests."""

    logger = logging.getLogger("ytm_sync")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    yield
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        if handler not in saved_handlers:
            try:
                handler.close()
            except Exception:
                pass
    for handler in saved_handlers:
        if handler not in logger.handlers:
            logger.addHandler(handler)
    logger.setLevel(saved_level)
    logger.propagate = saved_propagate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log_entries(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in TS_RE.finditer(text)]


def _reset_cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in CLI_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YTM_SYNC_ENV_FILE", str(tmp_path / "no-such-env-file.env"))
    monkeypatch.setattr(cli_module, "load_dotenv_file", lambda *args, **kwargs: None)


def make_fixture(
    tmp_path: Path,
    name: str,
    *,
    tracks: list[tuple[str, str]] = (("E1", "Essentia Song"),),
    playlist_id: str = "PLess",
    playlist_title: str = "Essentia Mix",
    artist: str = "Artist A",
    album: str = "Album A",
):
    root = tmp_path / name
    root.mkdir()
    url = f"https://www.youtube.com/playlist?list={playlist_id}"
    listing = playlist_listing(
        playlist_id,
        playlist_title,
        [listed(vid, title) for vid, title in tracks],
        url=url,
    )
    infos = {
        vid: make_info(vid, title, artist=artist, album=album) for vid, title in tracks
    }
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(sources={url: listing}, infos=infos)
    rsgain = FakeRsgain()
    fx = Fakes(ytmusic=yt, rsgain=rsgain)
    rels = {
        vid: naming.build_relative_path(title, album, (artist,)) for vid, title in tracks
    }
    return SimpleNamespace(
        root=root,
        url=url,
        playlist_id=playlist_id,
        playlist_title=playlist_title,
        artist=artist,
        album=album,
        yt=yt,
        rsgain=rsgain,
        fx=fx,
        rels=rels,
    )


def _retry_settings(root: Path, *, state_dir: Path | None = None):
    env = {"YTM_SYNC_ESSENTIA_ENABLED": "1"}
    if state_dir is not None:
        env["YTM_SYNC_STATE_DIR"] = str(state_dir)
    return make_settings(
        [root],
        env_extra=env,
        retry_base_seconds=30.0,
        retry_max_seconds=900.0,
        retry_max_attempts=2,
        retry_jitter=0.0,
    )


def _state_local_facts(root: Path, *, state_dir: Path | None) -> tuple[int, int]:
    with StateStore.open(root, read_only=True, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        local = store.get_local_file("E1")
        assert local is not None
        return local.size_bytes, local.mtime_ns


# ===========================================================================
# 1) Success: tag staged Opus before publish; final facts/logs/ledger/playlist
#    /cold copy all reflect the post-Essentia bytes; existing READY not retagged
# ===========================================================================


def test_essentia_tags_staged_file_before_publish_and_final_facts_follow_tagged_bytes(
    tmp_path: Path,
) -> None:
    f = make_fixture(tmp_path, "library-ess-ok")
    root, rel = f.root, f.rels["E1"]
    state_dir = tmp_path / "host-state-ess"
    settings = _retry_settings(root, state_dir=state_dir)
    assert settings.essentia.enabled is True
    clock = FakeClock()
    essentia = FakeEssentia()
    fx = f.fx

    result = run_sync(
        settings, adapters=fx.adapters(essentia=essentia), clock=clock, run_id="ess-ok-1"
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    rr = result.roots[0]
    assert rr.errors == [] and rr.skipped_reason == ""
    assert len(rr.outcomes) == 1
    outcome = rr.outcomes[0]
    assert outcome.video_id == "E1"
    assert outcome.outcome is OutcomeKind.SAVED
    assert outcome.relative_path == rel
    assert outcome.reason == ""
    assert rr.new_songs == ["Artist A – Essentia Song"]
    assert rr.log_lines and "Essentia Song" in rr.log_lines[0]

    # ---- the fake tagger ran exactly once on the STAGED Opus -----------------
    assert len(essentia.calls) == 1, essentia.calls
    call = essentia.calls[0]
    expected_staged = root / ".ytm-sync" / "work" / "ess-ok-1" / "E1" / "ytm-sync-staged.opus"
    assert call["path"] == expected_staged, call["path"]
    assert call["path"].name == "ytm-sync-staged.opus"
    assert ".ytm-sync" in call["path"].parts and "work" in call["path"].parts
    assert call["path"] != root / rel  # never called on the destination path
    assert call["existed"] is True
    assert Path(call["root"]).resolve() == root.resolve()
    assert call["video_id"] == "E1"
    assert call["title"] == "Essentia Song"
    assert len(fx.encoder.calls) == 1 and len(fx.tagger.calls) == 1
    assert fx.tagger.calls[0]["path"] == call["path"]
    # Base tagger wrote the fake header first; the staged file was readable with
    # the right id BEFORE Essentia appended its marker bytes.
    assert call["bytes_before"].startswith(FAKE_TAG_MAGIC)
    assert call["bytes_after"] == call["bytes_before"] + FAKE_ESSENTIA_MARKER
    assert call["bytes_after"].startswith(FAKE_TAG_MAGIC)
    assert len(call["bytes_after"]) == len(call["bytes_before"]) + len(FAKE_ESSENTIA_MARKER)
    # Staging was cleaned up in finally; no temp Opus remains under the root.
    assert not call["path"].exists()
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]

    # ---- published destination is byte-for-byte the post-Essentia staged file
    dest = root / rel
    assert dest.is_file()
    dest_bytes = dest.read_bytes()
    assert dest_bytes == call["bytes_after"]
    assert FAKE_ESSENTIA_MARKER in dest_bytes
    assert dest_bytes.endswith(FAKE_ESSENTIA_MARKER)
    final_info = fake_audio_info(dest)
    assert final_info.readable is True and final_info.youtube_id == "E1"
    assert final_info.title == "Essentia Song"
    dest_stat = dest.stat()
    assert dest_stat.st_size == len(dest_bytes)

    # ---- state (active + cold mirror) records the final published file facts -
    active_db = state_dir / root_key(root) / "state.sqlite3"
    assert active_db.is_file()
    for label, sd in (("active", state_dir), ("cold", None)):
        with StateStore.open(root, read_only=True, state_dir=sd) as store:
            assert store.integrity_check() == [], label
            item = store.get_item("E1")
            assert item is not None and item.state is ItemState.READY, label
            local = store.get_local_file("E1")
            assert local is not None, label
            assert local.relative_path == rel
            assert local.size_bytes == dest_stat.st_size == len(dest_bytes), label
            assert local.mtime_ns == dest_stat.st_mtime_ns, label
            assert store.list_publish_journal() == []
            rows = store.list_replaygain_files()
            assert [(r.relative_path, r.size_bytes, r.mtime_ns, r.status) for r in rows] == [
                (rel, dest_stat.st_size, dest_stat.st_mtime_ns, "ok")
            ], label
    # The cold copy is the default-location DB and exists after the mutating run.
    assert (root / ".ytm-sync" / "state.sqlite3").is_file()

    # ---- ReplayGain saw the final destination file (size/mtime from it) ------
    assert f.rsgain.invocation_count == 1
    assert len(f.rsgain.file_calls) == 1
    scan = f.rsgain.file_calls[0]
    assert Path(scan.root) == root
    assert scan.relative_paths == (rel,)
    assert scan.skip_existing is True
    assert [p.stat().st_size for p in scan.files] == [len(dest_bytes)]

    # ---- playlist generated from the final file; session log + notification --
    assert rr.playlists and rr.playlists[0]["status"] == "written"
    assert rr.playlists[0]["included_video_ids"] == ["E1"]
    playlist_path = root / "playlists" / "Essentia Mix.m3u8"
    playlist_text = playlist_path.read_text(encoding="utf-8")
    assert "#EXTM3U" in playlist_text
    assert rel in playlist_text
    assert "Artist A - Essentia Song" in playlist_text
    log_bytes = (root / "current.log").read_bytes()
    assert rr.log_lines[0].encode("utf-8") in log_bytes
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Essentia Song"
    record = json.loads((root / ".ytm-sync" / "runs" / "ess-ok-1.json").read_text(encoding="utf-8"))
    assert record["outcomes"][0]["relative_path"] == rel
    assert record["outcomes"][0]["outcome"] == "saved"

    # ---- second pass: READY track skipped, zero Essentia/download/tag calls ---
    clock.advance(minutes=1)
    dest_mtime = dest.stat().st_mtime_ns
    second = run_sync(
        settings, adapters=fx.adapters(essentia=essentia), clock=clock, run_id="ess-ok-2"
    )

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    assert rr2.outcomes[0].outcome is OutcomeKind.SKIPPED
    assert rr2.outcomes[0].reason == "already_present"
    assert len(essentia.calls) == 1, "existing READY track must not be re-tagged"
    assert len(yt_downloads := f.yt.download_calls) == 1 and yt_downloads[0]["video_id"] == "E1"
    assert len(fx.encoder.calls) == 1 and len(fx.tagger.calls) == 1
    assert f.rsgain.invocation_count == 1 and len(f.rsgain.file_calls) == 1
    assert dest.read_bytes() == dest_bytes
    assert dest.stat().st_mtime_ns == dest_mtime
    assert _state_local_facts(root, state_dir=state_dir) == (dest_stat.st_size, dest_mtime)
    assert _state_local_facts(root, state_dir=None) == (dest_stat.st_size, dest_mtime)
    assert rr2.new_songs == [] and rr2.log_lines == []


# ===========================================================================
# 2) Disabled default: no Essentia, no marker, unchanged pipeline
# ===========================================================================


def test_disabled_essentia_is_default_and_leaves_audio_untagged(tmp_path: Path) -> None:
    f = make_fixture(tmp_path, "library-ess-disabled")
    root, rel = f.root, f.rels["E1"]
    settings = make_settings([root])
    assert settings.essentia.enabled is False
    assert make_settings([root], env_extra={"YTM_SYNC_ESSENTIA_ENABLED": "0"}).essentia.enabled is False
    assert make_settings([root], env_extra={"YTM_SYNC_ESSENTIA_ENABLED": "1"}).essentia.enabled is True

    # Even a fake that would fail if called stays untouched: disabled means no
    # tagger is attached to the adapters (Fakes default essentia=None).
    not_attached = FakeEssentia(failures=[EssentiaTaggingError("must not be called")])
    clock = FakeClock()
    result = run_sync(settings, adapters=f.fx.adapters(essentia=None), clock=clock, run_id="ess-off")

    assert result.exit_code == EXIT_OK, result.to_dict()
    rr = result.roots[0]
    assert rr.errors == []
    assert rr.outcomes[0].outcome is OutcomeKind.SAVED
    assert rr.outcomes[0].relative_path == rel
    assert not_attached.calls == []
    assert len(f.fx.encoder.calls) == 1 and len(f.fx.tagger.calls) == 1
    dest = root / rel
    data = dest.read_bytes()
    assert data.startswith(FAKE_TAG_MAGIC)
    assert FAKE_ESSENTIA_MARKER not in data
    assert b"FAKE-ESSENTIA" not in data
    assert fake_audio_info(dest).readable is True and fake_audio_info(dest).youtube_id == "E1"
    # The untagged staged bytes were published as-is and facts match that file.
    assert len(data) == dest.stat().st_size
    with StateStore.open(root, read_only=True) as store:
        assert store.integrity_check() == []
        local = store.get_local_file("E1")
        assert local is not None and local.size_bytes == len(data)
        assert local.mtime_ns == dest.stat().st_mtime_ns
        rows = store.list_replaygain_files()
        assert [(r.relative_path, r.size_bytes, r.status) for r in rows] == [
            (rel, len(data), "ok")
        ]
    assert rr.new_songs == ["Artist A – Essentia Song"]
    assert [c["title"] for c in f.fx.notifier.calls] == ["Downloaded 1 song"]


# ===========================================================================
# 3) Essentia failure -> retryable, not published, cleaned; retry succeeds
# ===========================================================================


def test_essentia_failure_is_retryable_not_published_then_retry_tags_and_publishes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    f = make_fixture(tmp_path, "library-ess-retry")
    root, rel = f.root, f.rels["E1"]
    yt = f.yt
    settings = _retry_settings(root)
    clock = FakeClock()
    t0 = clock.current
    crash = EssentiaTaggingError("simulated Essentia CPU crash")
    essentia = FakeEssentia(failures=[crash])
    fx = f.fx
    dest = root / rel

    caplog.set_level(logging.WARNING)
    first = run_sync(
        settings, adapters=fx.adapters(essentia=essentia), clock=clock, run_id="ess-retry-1"
    )

    # ---- pass 1: failed on the staged file; nothing published ----------------
    assert first.exit_code == EXIT_PARTIAL_FAILURE, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []  # per-track failure, not a root error
    assert len(rr.outcomes) == 1
    outcome = rr.outcomes[0]
    assert outcome.video_id == "E1"
    assert outcome.outcome is OutcomeKind.RETRYABLE_FAILURE
    assert outcome.category == "transient"
    assert outcome.attempts == 1
    assert outcome.relative_path is None
    assert outcome.reason == "Essentia tagging failed: simulated Essentia CPU crash"
    assert rr.new_songs == [] and rr.log_lines == []
    assert fx.notifier.calls == []
    # Tagger was invoked once on the staged file and raised; download/encode/base
    # tagging happened first in the same pass, but no publish happened.
    assert [c["video_id"] for c in yt.download_calls] == ["E1"]
    assert len(fx.encoder.calls) == 1 and len(fx.tagger.calls) == 1
    assert len(essentia.calls) == 1
    call = essentia.calls[0]
    assert call["video_id"] == "E1"
    assert call["path"].name == "ytm-sync-staged.opus"
    assert ".ytm-sync" in call["path"].parts and "work" in call["path"].parts
    assert call["existed"] is True
    assert call["bytes_before"].startswith(FAKE_TAG_MAGIC)
    assert call["raised"] is crash
    assert "bytes_after" not in call
    assert not call["path"].exists()  # staged dir removed in finally
    # No destination, no untagged audio anywhere, no journal, no ledger/local.
    assert not dest.exists()
    assert [p for p in root.rglob("*.opus")] == []
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]
    work = root / ".ytm-sync" / "work"
    assert not work.exists() or [p for p in work.rglob("*") if p.is_file()] == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item is not None and item.state is ItemState.RETRYABLE_FAILURE
        assert item.retry_category == "transient"
        assert item.attempt_count == 1
        assert item.next_retry_at == t0 + timedelta(seconds=30)
        assert "simulated Essentia CPU crash" in (item.last_error or "")
        assert store.get_local_file("E1") is None
        assert store.list_publish_journal() == []
        assert store.list_replaygain_files() == []
        assert store.list_tombstones() == []
    # Maintenance ran but there is no audio file to scan.
    assert rr.maintenance.replaygain == "ok"
    assert rr.maintenance.replaygain_total_files == 0
    assert rr.maintenance.replaygain_processed == 0
    assert fx.rsgain.invocation_count == 0
    assert fx.sleeps == []  # no download-level retry sleep for an Essentia failure
    # WARNING log with retry delay + redacted-safe message.
    warnings = [r.getMessage() for r in caplog.records if r.name == "ytm_sync.sync" and r.levelno == logging.WARNING]
    assert any(
        m.startswith("Essentia tagging failed for Essentia Song [E1]; track was not published and will be retried after 30s: simulated Essentia CPU crash")
        for m in warnings
    ), warnings

    # ---- before the retry delay: skipped, no download, no Essentia call -------
    clock.advance(seconds=15)
    early = run_sync(
        settings, adapters=fx.adapters(essentia=essentia), clock=clock, run_id="ess-retry-early"
    )
    assert early.exit_code == EXIT_PARTIAL_FAILURE, early.to_dict()
    rr_early = early.roots[0]
    assert rr_early.errors == []
    assert rr_early.outcomes[0].outcome is OutcomeKind.SKIPPED
    assert rr_early.outcomes[0].reason == "waiting_retry"
    assert len(yt.download_calls) == 1 and len(essentia.calls) == 1
    assert len(fx.encoder.calls) == 1 and len(fx.tagger.calls) == 1
    assert not dest.exists() and rr_early.log_lines == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        item = store.get_item("E1")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 1
        assert item.next_retry_at == t0 + timedelta(seconds=30)

    # ---- after next_retry_at: redownload, tag again, publish final bytes ------
    clock.advance(seconds=16)  # now = t0 + 31s > t0 + 30s
    second = run_sync(
        settings, adapters=fx.adapters(essentia=essentia), clock=clock, run_id="ess-retry-2"
    )

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["E1", "E1"]
    assert yt.attempts == {"E1": 2}
    assert len(fx.encoder.calls) == 2 and len(fx.tagger.calls) == 2
    assert fx.sleeps == []
    assert len(essentia.calls) == 2
    retry_call = essentia.calls[1]
    assert "raised" not in retry_call
    assert retry_call["video_id"] == "E1"
    assert retry_call["path"].name == "ytm-sync-staged.opus"
    assert ".ytm-sync" in retry_call["path"].parts and "work" in retry_call["path"].parts
    assert retry_call["path"] != dest
    assert retry_call["bytes_before"].startswith(FAKE_TAG_MAGIC)
    assert retry_call["bytes_after"] == retry_call["bytes_before"] + FAKE_ESSENTIA_MARKER
    assert not retry_call["path"].exists()
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]

    outcome2 = rr2.outcomes[0]
    assert outcome2.outcome is OutcomeKind.SAVED
    assert outcome2.relative_path == rel
    assert outcome2.reason == ""
    assert rr2.new_songs == ["Artist A – Essentia Song"]
    assert rr2.log_lines and "Essentia Song" in rr2.log_lines[0]
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]
    assert dest.is_file()
    final_bytes = dest.read_bytes()
    assert final_bytes == retry_call["bytes_after"]
    assert FAKE_ESSENTIA_MARKER in final_bytes
    assert fake_audio_info(dest).readable is True and fake_audio_info(dest).youtube_id == "E1"
    dest_stat = dest.stat()
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item.state is ItemState.READY
        assert item.attempt_count == 0
        assert item.next_retry_at is None
        assert item.retry_category is None
        assert item.last_error is None
        assert store.list_publish_journal() == []
        local = store.get_local_file("E1")
        assert local is not None
        assert local.relative_path == rel
        assert local.size_bytes == dest_stat.st_size == len(final_bytes)
        assert local.mtime_ns == dest_stat.st_mtime_ns
        rows = store.list_replaygain_files()
        assert [(r.relative_path, r.size_bytes, r.mtime_ns, r.status) for r in rows] == [
            (rel, dest_stat.st_size, dest_stat.st_mtime_ns, "ok")
        ]
    assert fx.rsgain.invocation_count == 1
    assert [c.relative_paths for c in fx.rsgain.file_calls] == [(rel,)]
    # The failed pass wrote the header-only playlist first; the retry updates it.
    assert rr2.playlists[0]["status"] == "updated"
    assert rr2.playlists[0]["included_video_ids"] == ["E1"]
    assert rel in (root / "playlists" / "Essentia Mix.m3u8").read_text(encoding="utf-8")


# ===========================================================================
# 4) Repeated Essentia failures: remains retryable/partial, never published
# ===========================================================================


def test_repeated_essentia_failures_stay_retryable_and_never_publish(
    tmp_path: Path,
) -> None:
    f = make_fixture(tmp_path, "library-ess-alwaysfail")
    root, rel = f.root, f.rels["E1"]
    settings = _retry_settings(root)
    clock = FakeClock()
    t0 = clock.current
    essentia = FakeEssentia(
        failures=[
            EssentiaTaggingError("CPU analysis failed: simulated OOM"),
            EssentiaTaggingError("CPU analysis still failing"),
            EssentiaTaggingError("unused third failure"),
        ]
    )
    dest = root / rel

    first = run_sync(settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="always-1")
    assert first.exit_code == EXIT_PARTIAL_FAILURE, first.to_dict()
    rr1 = first.roots[0]
    assert rr1.errors == []
    assert rr1.outcomes[0].outcome is OutcomeKind.RETRYABLE_FAILURE
    assert rr1.outcomes[0].attempts == 1
    assert "simulated OOM" in rr1.outcomes[0].reason
    assert not dest.exists()
    assert [p for p in root.rglob("*.opus")] == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        item = store.get_item("E1")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 1
        assert item.next_retry_at == t0 + timedelta(seconds=30)
        assert store.get_local_file("E1") is None
        assert store.list_publish_journal() == []
        assert store.list_replaygain_files() == []

    clock.advance(seconds=31)  # now = t0 + 31s: retry due
    second = run_sync(settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="always-2")
    assert second.exit_code == EXIT_PARTIAL_FAILURE, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    outcome2 = rr2.outcomes[0]
    assert outcome2.outcome is OutcomeKind.RETRYABLE_FAILURE
    assert outcome2.category == "transient"
    assert outcome2.attempts == 2
    assert "CPU analysis still failing" in outcome2.reason
    assert rr2.new_songs == [] and rr2.log_lines == []
    assert [c["video_id"] for c in f.yt.download_calls] == ["E1", "E1"]
    assert len(essentia.calls) == 2
    assert len(f.fx.encoder.calls) == 2 and len(f.fx.tagger.calls) == 2
    assert f.fx.notifier.calls == []
    assert not dest.exists()
    assert [p for p in root.rglob("*.opus")] == []
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 2
        assert item.retry_category == "transient"
        # second failure delay = base * 2**(2-1) = 60s after now (t0 + 31s)
        assert item.next_retry_at == t0 + timedelta(seconds=91)
        assert "CPU analysis still failing" in (item.last_error or "")
        assert store.get_local_file("E1") is None
        assert store.list_publish_journal() == []
        assert store.list_replaygain_files() == []
    assert f.fx.rsgain.invocation_count == 0
    assert rr2.maintenance.replaygain_total_files == 0


# ===========================================================================
# 5) Post-Essentia validation failure (corrupted or wrong-id staged file)
# ===========================================================================


@pytest.mark.parametrize("mode", ["corrupt", "wrong_id"])
def test_post_essentia_validation_failure_is_retryable_and_never_publishes(
    tmp_path: Path, mode: str
) -> None:
    f = make_fixture(tmp_path, f"library-ess-bad-{mode}")
    root, rel = f.root, f.rels["E1"]
    settings = _retry_settings(root)
    clock = FakeClock()
    t0 = clock.current

    if mode == "corrupt":
        def mutator(target: Path) -> None:
            target.write_bytes(b"this is not a valid fake-tagged Opus after Essentia")

        expected_detail = "readable=False, embedded id=''"
    else:
        def mutator(target: Path) -> None:
            write_fake_audio(
                target,
                "OTHER",
                title="Other Song",
                artists=("Other Artist",),
                album="Other Album",
            )

        expected_detail = "readable=True, embedded id='OTHER'"

    essentia = FakeEssentia(mutator=mutator)
    result = run_sync(
        settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id=f"bad-{mode}-1"
    )

    assert result.exit_code == EXIT_PARTIAL_FAILURE, result.to_dict()
    rr = result.roots[0]
    assert rr.errors == []
    assert len(rr.outcomes) == 1
    outcome = rr.outcomes[0]
    expected_error = (
        f"staged Opus failed validation after Essentia tagging for E1 ({expected_detail})"
    )
    assert outcome.outcome is OutcomeKind.RETRYABLE_FAILURE
    assert outcome.category == "transient"
    assert outcome.attempts == 1
    assert outcome.reason == f"Essentia tagging failed: {expected_error}"
    assert outcome.relative_path is None
    assert rr.new_songs == [] and rr.log_lines == []
    assert f.fx.notifier.calls == []
    # Tagger ran once on the staged Opus and returned without raising; the
    # publish-layer re-validation rejected the corrupted/wrong-id staged file.
    assert len(essentia.calls) == 1
    call = essentia.calls[0]
    assert call["path"].name == "ytm-sync-staged.opus"
    assert "work" in call["path"].parts and ".ytm-sync" in call["path"].parts
    assert call["bytes_after"] != call["bytes_before"]
    assert not call["path"].exists()
    # Nothing reached the library: no destination, no temp/staged Opus, no
    # journal, no local/ledger/ready rows.
    dest = root / rel
    assert not dest.exists()
    assert [p for p in root.rglob("*.opus")] == []
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]
    work = root / ".ytm-sync" / "work"
    assert not work.exists() or [p for p in work.rglob("*") if p.is_file()] == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item is not None and item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 1
        assert item.retry_category == "transient"
        assert item.next_retry_at == t0 + timedelta(seconds=30)
        assert expected_error in (item.last_error or "")
        assert store.get_local_file("E1") is None
        assert store.list_publish_journal() == []
        assert store.list_replaygain_files() == []
    assert f.fx.rsgain.invocation_count == 0
    assert rr.maintenance.replaygain_total_files == 0


# ===========================================================================
# 5b) Only EssentiaTaggingError is retryable; other tagger errors stay local
# ===========================================================================


def test_non_essentia_tagger_error_is_local_failure_requiring_requeue(
    tmp_path: Path,
) -> None:
    f = make_fixture(tmp_path, "library-ess-local")
    root, rel = f.root, f.rels["E1"]
    settings = _retry_settings(root)
    clock = FakeClock()
    # A plain RuntimeError simulates an unexpected bug in an injected tagger.  It
    # is NOT EssentiaTaggingError, so the existing local-failure path must apply:
    # no automatic YouTube retry/backoff, state LOCAL_FAILURE, requires requeue.
    essentia = FakeEssentia(failures=[RuntimeError("simulated unexpected tagger bug")])
    dest = root / rel

    first = run_sync(
        settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="ess-local-1"
    )

    assert first.exit_code == EXIT_PARTIAL_FAILURE, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []
    outcome = rr.outcomes[0]
    assert outcome.outcome is OutcomeKind.LOCAL_FAILURE
    assert outcome.category == "local"
    assert outcome.reason == "local failure: simulated unexpected tagger bug"
    assert outcome.attempts == 1  # one download attempt in this pass; no retry loop
    assert outcome.relative_path is None
    assert rr.new_songs == [] and rr.log_lines == []
    assert [c["video_id"] for c in f.yt.download_calls] == ["E1"]
    assert len(essentia.calls) == 1 and "raised" in essentia.calls[0]
    assert not essentia.calls[0]["path"].exists()
    assert not dest.exists() and [p for p in root.rglob("*.opus")] == []
    assert f.fx.notifier.calls == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item is not None and item.state is ItemState.LOCAL_FAILURE
        assert item.attempt_count == 0
        assert item.next_retry_at is None
        assert item.retry_category is None
        assert "simulated unexpected tagger bug" in (item.last_error or "")
        assert store.get_local_file("E1") is None
        assert store.list_publish_journal() == []
        assert store.list_replaygain_files() == []
    assert f.fx.rsgain.invocation_count == 0

    # Next pass (even long after any retry delay) does NOT redownload/retry: the
    # track is skipped with local_failure_requires_requeue until explicitly requeued.
    clock.advance(hours=2)
    second = run_sync(
        settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="ess-local-2"
    )
    assert second.exit_code == EXIT_PARTIAL_FAILURE, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    assert rr2.outcomes[0].outcome is OutcomeKind.LOCAL_FAILURE
    assert rr2.outcomes[0].reason == "local_failure_requires_requeue"
    assert [c["video_id"] for c in f.yt.download_calls] == ["E1"]  # no second download
    assert len(essentia.calls) == 1  # no second tagging attempt
    assert not dest.exists()
    with StateStore.open(root, read_only=True, clock=clock) as store:
        item = store.get_item("E1")
        assert item.state is ItemState.LOCAL_FAILURE
        assert item.next_retry_at is None and item.attempt_count == 0


# ===========================================================================
# 6) reuse-existing destination: skip Essentia, never rewrite the existing file
# ===========================================================================


def test_existing_tagged_destination_is_adopted_without_essentia_or_rewrite(
    tmp_path: Path,
) -> None:
    """A pre-existing destination matching the embedded id is never retagged."""

    f = make_fixture(tmp_path, "library-ess-reuse")
    root, rel = f.root, f.rels["E1"]
    dest = root / rel
    write_fake_audio(
        dest,
        "E1",
        title="Essentia Song",
        artists=("Artist A",),
        album="Album A",
        duration_seconds=120,
    )
    target_mtime = 1_700_000_000_000_000_000
    os.utime(dest, ns=(target_mtime, target_mtime))
    old_mtime_ns = dest.stat().st_mtime_ns
    existing_bytes = dest.read_bytes()
    assert len(existing_bytes) == dest.stat().st_size
    assert FAKE_ESSENTIA_MARKER not in existing_bytes
    assert fake_audio_info(dest).readable is True and fake_audio_info(dest).youtube_id == "E1"

    settings = make_settings([root])
    clock = FakeClock()
    essentia = FakeEssentia()
    result = run_sync(
        settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="ess-reuse"
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    rr = result.roots[0]
    assert rr.errors == []
    # Reconcile adopts the untracked file (embedded id matches) before planning,
    # so the existing complete track is skipped: no download, no encode, no
    # base tagger, no publish, and therefore no Essentia call.
    outcome = rr.outcomes[0]
    assert outcome.outcome is OutcomeKind.SKIPPED
    assert outcome.reason == "already_present"
    assert outcome.relative_path == rel
    assert f.yt.download_calls == []
    assert f.fx.encoder.calls == [] and f.fx.tagger.calls == []
    assert essentia.calls == [], "existing matching file must never be Essentia-tagged"
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]
    assert rr.new_songs == [] and rr.log_lines == []
    assert f.fx.notifier.calls == []
    # Existing destination is byte- and mtime-identical: no marker, no rewrite.
    assert dest.read_bytes() == existing_bytes
    assert FAKE_ESSENTIA_MARKER not in dest.read_bytes()
    assert dest.stat().st_mtime_ns == old_mtime_ns
    assert dest.stat().st_size == len(existing_bytes)
    # Adopted state records the existing file facts, no journal, READY, ledger.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item is not None and item.state is ItemState.READY
        local = store.get_local_file("E1")
        assert local is not None
        assert local.relative_path == rel
        assert local.size_bytes == len(existing_bytes)
        assert local.mtime_ns == old_mtime_ns
        assert store.list_publish_journal() == []
        rows = store.list_replaygain_files()
        assert [(r.relative_path, r.size_bytes, r.mtime_ns, r.status) for r in rows] == [
            (rel, len(existing_bytes), old_mtime_ns, "ok")
        ]
    assert rr.playlists and rr.playlists[0]["included_video_ids"] == ["E1"]
    assert rel in (root / "playlists" / "Essentia Mix.m3u8").read_text(encoding="utf-8")


def test_publish_service_reuse_existing_path_skips_essentia_and_preserves_file(
    tmp_path: Path,
) -> None:
    """Direct PublishService call: reuse_existing=True returns before Essentia."""

    root = tmp_path / "library-direct-reuse"
    root.mkdir()
    rel = naming.build_relative_path("Essentia Song", "Album A", ("Artist A",))
    dest = root / rel
    write_fake_audio(
        dest,
        "E1",
        title="Essentia Song",
        artists=("Artist A",),
        album="Album A",
        duration_seconds=120,
    )
    target_mtime = 1_700_000_000_000_000_000
    os.utime(dest, ns=(target_mtime, target_mtime))
    old_mtime_ns = dest.stat().st_mtime_ns
    existing_bytes = dest.read_bytes()

    fx = Fakes(ytmusic=FakeYtMusic(), rsgain=FakeRsgain())
    essentia = FakeEssentia()
    clock = FakeClock()
    staging_dir = root / ".ytm-sync" / "work" / "direct-reuse" / "E1"
    staging_dir.mkdir(parents=True)
    raw = staging_dir / "E1.wav"
    raw.write_bytes(b"fake raw audio bytes for direct publish")
    metadata = ResolvedMetadata(
        title="Essentia Song",
        artists=("Artist A",),
        album="Album A",
        album_artist="Artist A",
        date="2021-05-07",
        track_number="1",
        disc_number="1",
        genres=("Pop",),
        description="",
        comment="",
        youtube_id="E1",
        youtube_channel_id="",
        youtube_playlist_id="",
        youtube_view_count="",
        youtube_like_count="",
    )

    with StateStore.open(root, read_only=False, clock=clock) as store:
        gate = WriteGate(read_only=False, root=root)
        publisher = PublishService(
            root,
            store,
            gate,
            run_id="direct-reuse",
            clock=clock,
            encoder=fx.encoder,
            tagger=fx.tagger,
            artwork_resolver=fx.artwork_resolver,
            audio_info=fx.audio_info,
            essentia_tagger=essentia,
        )
        published = publisher.publish(
            video_id="E1",
            staging_dir=staging_dir,
            raw_audio_path=raw,
            metadata=metadata,
        )

        assert published.existing_file_reused is True
        assert published.relative_path == rel
        assert published.local_file.relative_path == rel
        assert published.local_file.size_bytes == len(existing_bytes)
        assert published.local_file.mtime_ns == old_mtime_ns
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item is not None and item.state is ItemState.READY
        local = store.get_local_file("E1")
        assert local is not None
        assert (local.relative_path, local.size_bytes, local.mtime_ns) == (
            rel,
            len(existing_bytes),
            old_mtime_ns,
        )
        assert store.list_publish_journal() == []

    # The staged pipeline ran (encode + base tag), then destination resolution
    # found the matching complete file and returned BEFORE the Essentia hook.
    assert len(fx.encoder.calls) == 1 and len(fx.tagger.calls) == 1
    staged = staging_dir / "ytm-sync-staged.opus"
    assert fx.tagger.calls[0]["path"] == staged
    assert staged.is_file()  # caller/staging cleanup owns it; publish returned early
    assert fake_audio_info(staged).readable is True and fake_audio_info(staged).youtube_id == "E1"
    assert FAKE_ESSENTIA_MARKER not in staged.read_bytes()
    assert essentia.calls == [], "reuse_existing=True must return before Essentia tagging"
    # Destination untouched: same bytes, same mtime, no marker, no journal row.
    assert dest.read_bytes() == existing_bytes
    assert FAKE_ESSENTIA_MARKER not in dest.read_bytes()
    assert dest.stat().st_mtime_ns == old_mtime_ns
    assert dest.stat().st_size == len(existing_bytes)


# ===========================================================================
# 7) Read-only planning: Essentia never invoked, zero writes
# ===========================================================================


def test_readonly_sync_never_invokes_essentia_and_creates_nothing(tmp_path: Path) -> None:
    f = make_fixture(tmp_path, "library-ess-readonly")
    root, rel = f.root, f.rels["E1"]
    settings = make_settings(
        [root], read_only=True, env_extra={"YTM_SYNC_ESSENTIA_ENABLED": "1"}
    )
    assert settings.read_only is True and settings.essentia.enabled is True
    essentia = FakeEssentia(failures=[EssentiaTaggingError("must not be called in read-only")])
    clock = FakeClock()
    before = snapshot_tree(root)

    result = run_sync(
        settings, adapters=f.fx.adapters(essentia=essentia), clock=clock, run_id="ess-ro"
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    assert result.read_only is True
    rr = result.roots[0]
    assert rr.read_only is True and rr.errors == [] and rr.skipped_reason == ""
    assert essentia.calls == []
    assert f.yt.download_calls == []
    assert f.fx.encoder.calls == [] and f.fx.tagger.calls == []
    assert f.fx.notifier.calls == []
    assert rr.new_songs == [] and rr.log_lines == []
    assert not (root / rel).exists()
    assert [p for p in root.rglob("*.opus")] == []
    assert not (root / ".ytm-sync").exists()
    diff = snapshot_diff(before, snapshot_tree(root))
    assert diff == {}, f"read-only sync changed the library: {diff}"
    assert f.fx.rsgain.invocation_count == 0


# ===========================================================================
# 8) CLI logging around the hook with a fake adapter (-v)
# ===========================================================================


def test_cli_verbose_shows_essentia_stage_debug_with_fake_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state-cli-fake"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    monkeypatch.setenv("YTM_SYNC_ESSENTIA_ENABLED", "1")
    f = make_fixture(tmp_path, "library-ess-cli-fake")
    root, rel = f.root, f.rels["E1"]
    essentia = FakeEssentia()
    monkeypatch.setattr(
        sync_module, "default_adapters", lambda settings: f.fx.adapters(essentia=essentia)
    )

    rc = cli_module.main(["-v", "sync", "--root", str(root)])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err

    assert rc == EXIT_OK, (out, err)
    assert err == "", f"run logs belong on stdout: {err!r}"
    assert "Traceback" not in out + err
    entries = _log_entries(out)
    msgs = [m for _, m in entries]
    levels = [lvl for lvl, _ in entries]
    assert set(levels) == {"INFO", "DEBUG"}, set(levels)
    debug = [m for lvl, m in entries if lvl == "DEBUG"]
    info = [m for lvl, m in entries if lvl == "INFO"]
    assert "Running Essentia CPU tagging on staged Opus for E1 before publish" in debug, debug
    assert "Post-Essentia validation passed for E1" in debug, debug
    # The fake adapter does not emit the real adapter's INFO lines.
    assert not any(m.startswith("Essentia tagging (CPU):") for m in info)
    assert not any(m.startswith("Essentia tags written for") for m in info)
    # Hook ordering: base tag validation -> Running Essentia -> Post validation
    # -> publish -> saved outputs, all interleaved timestamped DEBUG/INFO.
    def idx(level: str, fragment: str) -> int:
        hits = [i for i, (lvl, m) in enumerate(entries) if lvl == level and fragment in m]
        assert len(hits) == 1, f"expected one {level} line containing {fragment!r}, got {hits}"
        return hits[0]

    base = idx("DEBUG", "Tag validation passed for E1")
    running = idx("DEBUG", "Running Essentia CPU tagging on staged Opus for E1 before publish")
    post = idx("DEBUG", "Post-Essentia validation passed for E1")
    publishing = idx("INFO", "Publishing E1 -> ")
    published = idx("INFO", "Published Essentia Song [E1] -> ")
    saved = idx("INFO", "Saved Essentia Song [E1] -> ")
    assert base < running < post < publishing < published < saved
    assert len(essentia.calls) == 1
    assert (root / rel).read_bytes() == essentia.calls[0]["bytes_after"]
    assert FAKE_ESSENTIA_MARKER in (root / rel).read_bytes()
    assert "Done. exit=0 (success)" in out


def test_cli_quiet_preserves_essentia_failure_warning_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state-cli-quiet"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    monkeypatch.setenv("YTM_SYNC_ESSENTIA_ENABLED", "1")
    f = make_fixture(tmp_path, "library-ess-cli-quiet")
    root, rel = f.root, f.rels["E1"]
    essentia = FakeEssentia(failures=[EssentiaTaggingError("simulated CPU timeout for quiet run")])
    monkeypatch.setattr(
        sync_module, "default_adapters", lambda settings: f.fx.adapters(essentia=essentia)
    )

    rc = cli_module.main(["-q", "sync", "--root", str(root)])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err

    assert rc == EXIT_PARTIAL_FAILURE, (out, err)
    assert err == "", f"run warnings belong on stdout: {err!r}"
    assert "Traceback" not in out + err
    entries = _log_entries(out)
    assert entries, f"quiet mode dropped the Essentia failure warning: {out!r}"
    assert set(lvl for lvl, _ in entries) == {"WARNING"}, entries
    warning_msgs = [m for _, m in entries]
    assert any(
        m.startswith(
            "Essentia tagging failed for Essentia Song [E1]; track was not published and "
            "will be retried after 30s: simulated CPU timeout for quiet run"
        )
        for m in warning_msgs
    ), warning_msgs
    # INFO/DEBUG progress is suppressed.
    for suppressed in (
        "Sync run ",
        "Processing root ",
        "Planned ",
        "Starting download:",
        "Downloading audio:",
        "Running Essentia CPU tagging",
        "Essentia tagging (CPU)",
        "Publishing E1",
        "cold state copy updated",
    ):
        assert suppressed not in out, f"-q leaked non-warning text: {suppressed!r}\n{out}"
    # Plain summary + Done remain, reporting the retryable outcome and exit 10.
    assert f"Root: {root}" in out
    assert "retryable_failure" in out and "Essentia Song" in out
    assert "Essentia tagging failed" in out
    assert "exit code: 10" in out
    assert "Done. exit=10 (one or more tracks or sources could not be processed)" in out
    assert out.splitlines()[-1] == "Done. exit=10 (one or more tracks or sources could not be processed)"
    # Tagger ran once on the staged file; nothing was published or left behind.
    assert len(essentia.calls) == 1
    assert not (root / rel).exists()
    assert [p for p in root.rglob("*.opus")] == []
    assert not [p for p in root.rglob("ytm-sync-staged.opus")]
    with StateStore.open(root, read_only=True, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        item = store.get_item("E1")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 1
        assert store.get_local_file("E1") is None


# ===========================================================================
# 9) Real EssentiaTagger adapter with injected fake runner/tag_reader:
#    default CPU single-file command line + adapter INFO/DEBUG logs (no TF)
# ===========================================================================


def test_real_essentia_adapter_cpu_command_and_logging_with_fake_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _reset_cli_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state-cli-realadapter"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    monkeypatch.setenv("YTM_SYNC_ESSENTIA_ENABLED", "1")
    f = make_fixture(tmp_path, "library-ess-cli-realadapter")
    root, rel = f.root, f.rels["E1"]

    # Default Settings (no overrides): must mirror the manual CPU run
    # `--auto -gt 10 -w 1 -g 5` plus the tagger defaults.
    settings = make_settings([root], env_extra={"YTM_SYNC_ESSENTIA_ENABLED": "1"})
    es = settings.essentia
    assert es.enabled is True
    assert (es.genres, es.genre_threshold, es.mood_threshold) == (5, 10.0, 0.5)
    assert es.genre_format == "parent_child" and es.overwrite is True
    assert es.timeout == 300.0 and es.max_duration == 300
    assert (es.script, es.python, es.model_dir) == ("", "", "")

    class FakeRunner:
        """Stand-in for subprocess.run: appends marker bytes to the staged Opus."""

        def __init__(self) -> None:
            self.calls: list[tuple[list[str], dict]] = []

        def __call__(self, command, **kwargs):
            command = list(command)
            self.calls.append((command, kwargs))
            target = Path(command[2])
            target.write_bytes(target.read_bytes() + FAKE_ESSENTIA_MARKER)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    runner = FakeRunner()

    def fake_tag_reader(path: Path):
        assert Path(path).read_bytes().endswith(FAKE_ESSENTIA_MARKER)
        return (
            ("Electronic", "Calm"),
            ("Calm",),
            ("Electronic: 0.9", "House: 0.4"),
            ("Calm: 0.8",),
        )

    tagger = EssentiaTagger(es, runner=runner, tag_reader=fake_tag_reader)
    monkeypatch.setattr(
        sync_module, "default_adapters", lambda cli_settings: f.fx.adapters(essentia=tagger)
    )

    rc = cli_module.main(["-v", "sync", "--root", str(root)])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err

    assert rc == EXIT_OK, (out, err)
    assert err == "", err
    assert "Traceback" not in out + err
    entries = _log_entries(out)
    msgs = [m for _, m in entries]
    debug = [m for lvl, m in entries if lvl == "DEBUG"]
    info = [m for lvl, m in entries if lvl == "INFO"]

    # ---- exact production command for the default CPU single-file run --------
    run_files = list((root / ".ytm-sync" / "runs").glob("*.json"))
    assert len(run_files) == 1
    run_id = run_files[0].stem
    staged = root / ".ytm-sync" / "work" / run_id / "E1" / "ytm-sync-staged.opus"
    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    expected_tail = [
        str(staged),
        "--auto",
        "--single-file",
        "-w",
        "1",
        "-g",
        "5",
        "-gt",
        "10",
        "-mt",
        "0.5",
        "-gf",
        "parent_child",
        "--max-duration",
        "300",
        "--log-dir",
        str(root / ".ytm-sync" / "essentia-logs" / "E1"),
        "--overwrite",
    ]
    assert command[0] == sys.executable, command
    assert Path(command[1]) == bundled_tagger_script()
    assert command[2:] == expected_tail, command
    assert "--model-dir" not in command  # only when YTM_SYNC_ESSENTIA_MODEL_DIR is set
    assert command.count("--auto") == 1 and command.count("--single-file") == 1
    assert command.count("-w") == 1 and command[command.index("-w") + 1] == "1"
    assert "--single-file" in command and "--auto" in command and "--overwrite" in command
    # subprocess invocation contract: capture text, timeout, no check, TF quiet env
    assert kwargs["capture_output"] is True and kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8" and kwargs["errors"] == "replace"
    assert kwargs["timeout"] == 300.0 and kwargs["check"] is False
    assert kwargs["env"]["TF_CPP_MIN_LOG_LEVEL"] == "3"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert not staged.exists()  # cleaned after publish

    # ---- adapter + publish INFO/DEBUG lines and their order -------------------
    def occurrence(level: str, fragment: str) -> int:
        hits = [i for i, (lvl, m) in enumerate(entries) if lvl == level and fragment in m]
        assert len(hits) == 1, f"expected one {level} line containing {fragment!r}, got {hits}\n{out}"
        return hits[0]

    start_info = occurrence(
        "INFO",
        "Essentia tagging (CPU): Essentia Song [E1] (genres<=5, genre_threshold=10%, "
        "mood_threshold=0.5%, format=parent_child, overwrite=True, timeout=300s) ...",
    )
    command_debug = occurrence("DEBUG", "Essentia command: ")
    confidence_debug = occurrence(
        "DEBUG",
        "Essentia confidence tags for E1: ESSENTIA_GENRE=Electronic: 0.9; House: 0.4; "
        "ESSENTIA_MOOD=Calm: 0.8",
    )
    written_info = occurrence(
        "INFO",
        "Essentia tags written for Essentia Song [E1] in ",
    )
    running_debug = occurrence("DEBUG", "Running Essentia CPU tagging on staged Opus for E1 before publish")
    post_debug = occurrence("DEBUG", "Post-Essentia validation passed for E1")
    base_debug = occurrence("DEBUG", "Tag validation passed for E1")
    publishing_info = occurrence("INFO", "Publishing E1 -> ")
    published_info = occurrence("INFO", "Published Essentia Song [E1] -> ")
    # Adapter order: start INFO -> command DEBUG -> tags-written INFO -> confidence
    # DEBUG; publish's post-validation DEBUG follows the adapter's return.
    assert base_debug < running_debug < start_info < command_debug < written_info < confidence_debug < post_debug < publishing_info < published_info, (
        f"base={base_debug} running={running_debug} start={start_info} cmd={command_debug} "
        f"conf={confidence_debug} written={written_info} post={post_debug} publishing={publishing_info} "
        f"published={published_info}\n"
        + "\n".join(
            f"{i}: {lvl} {m}"
            for i, (lvl, m) in enumerate(entries)
            if "Essentia" in m or "Tag validation" in m or "Publishing" in m or "Published" in m or "Saved" in m
        )
    )
    # Written-tags INFO includes both GENRE and MOOD values with elapsed time.
    written_msg = entries[written_info][1]
    assert re.fullmatch(
        r"Essentia tags written for Essentia Song \[E1\] in \d+\.\ds: GENRE=Electronic; Calm; MOOD=Calm",
        written_msg,
    ), written_msg
    command_msg = entries[command_debug][1]
    assert "--auto --single-file -w 1 -g 5 -gt 10 -mt 0.5 -gf parent_child --max-duration 300" in command_msg, command_msg
    assert "--overwrite" in command_msg and "--log-dir" in command_msg
    assert any(m.startswith("Saved Essentia Song [E1] -> ") for m in info)

    # ---- final published bytes include the marker appended by the (fake) runner
    dest = root / rel
    final_bytes = dest.read_bytes()
    assert final_bytes.endswith(FAKE_ESSENTIA_MARKER)
    assert dest.stat().st_size == len(final_bytes)
    with StateStore.open(root, read_only=True, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        local = store.get_local_file("E1")
        assert local is not None
        assert local.size_bytes == len(final_bytes) == dest.stat().st_size
        assert local.mtime_ns == dest.stat().st_mtime_ns
        assert store.get_item("E1").state is ItemState.READY
    assert "Done. exit=0 (success)" in out
