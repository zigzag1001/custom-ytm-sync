"""Cold-mirror stall/timeout integration tests (task-13).

The live stall happened right after ``Root <root>: finished exit=0``: the old
mirror built its SQLite backup destination directly in the library's
``.ytm-sync/`` directory (and fsynced that directory), so a library filesystem
stall was invisible and hung the whole run.

The rewritten mirror snapshots SQLite locally, copies plain bytes to the
library temp, fsyncs it and atomically renames it under a hard timeout.  These
tests drive that through the real CLI/services:

* a blocked atomic rename times out after the configured budget, logs an
  ERROR, reports the root error + non-zero summary/exit, leaves the active DB
  intact and the old cold copy unchanged while blocked, continues to a second
  root, and the released worker cleans its temps and makes the cold copy
  eventually consistent;
* sync / control / requeue all pass ``settings.tools.cold_mirror_timeout_seconds``
  (from ``YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS``) to the mirror.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import (
    FakeRsgain,
    FakeSubsonic,
    FakeYtMusic,
    Fakes,
    listed,
    make_info,
    make_settings,
    navidrome_entry,
    navidrome_env,
    playlist_listing,
    seed_playlist,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.domain import naming
from ytm_sync.exit_codes import EXIT_OK, EXIT_ROOT_FAILURE
from ytm_sync.models import ItemState

import ytm_sync.cli as cli_module
import ytm_sync.services.controls as controls_module
import ytm_sync.services.requeue as requeue_module
import ytm_sync.services.sync as sync_module
import ytm_sync.state_copies as state_copies_module

TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (DEBUG|INFO|WARNING|ERROR)\s+(.*)$",
    re.MULTILINE,
)

ENV_KEYS = (
    "OUTPUT_DIRS",
    "YTM_SYNC_READ_ONLY",
    "YTM_SYNC_LOG_LEVEL",
    "YTM_SYNC_STATE_DIR",
    "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS",
    "YTM_SYNC_RETRY_MAX_ATTEMPTS",
    "YTM_SYNC_RETRY_BASE_SECONDS",
    "YTM_SYNC_RETRY_MAX_SECONDS",
    "YTM_SYNC_RETRY_JITTER",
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
    """Keep the process-global console logger tidy after in-process CLI runs."""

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


def _log_entries(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in TS_RE.finditer(text)]


def _reset_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YTM_SYNC_ENV_FILE", str(tmp_path / "no-such-env-file.env"))
    monkeypatch.setattr(cli_module, "load_dotenv_file", lambda *args, **kwargs: None)


def _run_main(capsys, args: list[str]) -> tuple[int, str, str]:
    rc = cli_module.main(args)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _mirror_temps(root: Path, state_dir: Path) -> list[Path]:
    """All mirror temp leftovers under the library root and active state dir."""

    candidates: list[Path] = []
    for base in (root / ".ytm-sync", state_dir):
        if base.exists():
            candidates.extend(p for p in base.rglob("*.tmp") if p.is_file())
    return candidates


def _wait_mirror_worker_done(timeout: float = 10.0) -> list[threading.Thread]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = [t for t in threading.enumerate() if t.name == "ytm-cold-mirror" and t.is_alive()]
        if not alive:
            return []
        time.sleep(0.02)
    return [t for t in threading.enumerate() if t.name == "ytm-cold-mirror" and t.is_alive()]


def _two_root_fixture(tmp_path: Path):
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    root_a.mkdir()
    root_b.mkdir()
    specs = [
        (root_a, "PLmirror-a", "Mirror A Mix", "A1", "Alpha One"),
        (root_b, "PLmirror-b", "Mirror B Mix", "B1", "Beta One"),
    ]
    sources: dict[str, object] = {}
    infos: dict[str, dict] = {}
    rels: dict[str, str] = {}
    for root, playlist_id, title, vid, track_title in specs:
        url = f"https://www.youtube.com/playlist?list={playlist_id}"
        listing = playlist_listing(playlist_id, title, [listed(vid, track_title)], url=url)
        (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
        sources[url] = listing
        infos[vid] = make_info(vid, track_title, artist="Mirror Artist", album="Mirror Album")
        rels[vid] = naming.build_relative_path(track_title, "Mirror Album", ("Mirror Artist",))
    yt = FakeYtMusic(sources=sources, infos=infos)
    fx = Fakes(ytmusic=yt, rsgain=FakeRsgain())
    return SimpleNamespace(root_a=root_a, root_b=root_b, yt=yt, fx=fx, rels=rels)


# ===========================================================================
# 1) Blocked rename -> timeout error, second root continues, old cold intact,
#    released worker cleans temps and makes cold eventually consistent.
# ===========================================================================


def test_mirror_timeout_reports_error_continues_to_second_root_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _reset_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "host-state"
    monkeypatch.setenv("YTM_SYNC_STATE_DIR", str(state_dir))
    monkeypatch.setenv("YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS", "1")
    fixture = _two_root_fixture(tmp_path)
    root_a, root_b, fx, yt = fixture.root_a, fixture.root_b, fixture.fx, fixture.yt
    rel_a, rel_b = fixture.rels["A1"], fixture.rels["B1"]
    monkeypatch.setattr(sync_module, "default_adapters", lambda settings: fx.adapters())
    cold_a = root_a / ".ytm-sync" / "state.sqlite3"
    cold_b = root_b / ".ytm-sync" / "state.sqlite3"

    # ---- seed both roots through the real CLI (mirrors succeed) ---------------
    rc_seed, out_seed, err_seed = _run_main(
        capsys, ["-q", "sync", "--root", str(root_a), "--root", str(root_b)]
    )
    assert rc_seed == EXIT_OK, (out_seed, err_seed)
    assert err_seed == ""
    assert (root_a / rel_a).is_file() and (root_b / rel_b).is_file()
    assert cold_a.is_file() and cold_b.is_file()
    cold_a_before = cold_a.read_bytes()
    with StateStore.open(root_a, read_only=True) as cold_store:
        assert cold_store.get_item("A1").state is ItemState.READY
        assert "External/fresh.opus" not in {
            r.relative_path for r in cold_store.list_replaygain_files()
        }
    with StateStore.open(root_b, read_only=True) as cold_store:
        assert cold_store.get_item("B1").state is ItemState.READY

    # New external audio in root A -> the next pass changes A's ACTIVE ledger, so
    # the new local snapshot differs from the old cold copy.
    (root_a / "External").mkdir()
    (root_a / "External" / "fresh.opus").write_bytes(b"fresh external audio for mirror timeout")

    entered = threading.Event()
    release = threading.Event()
    real_replace = os.replace

    def blocking_replace(src, dst):
        # Block ONLY root A's cold-copy atomic rename; everything else proceeds.
        if Path(dst) == cold_a and not entered.is_set():
            entered.set()
            release.wait(20.0)
        real_replace(src, dst)

    monkeypatch.setattr(state_copies_module.os, "replace", blocking_replace)

    rc = err = out = None
    try:
        started = time.monotonic()
        rc, out, err = _run_main(
            capsys, ["-q", "sync", "--root", str(root_a), "--root", str(root_b)]
        )
        elapsed = time.monotonic() - started
        assert entered.is_set(), "mirror worker never reached the atomic rename"
        # Timed out promptly (~1s budget) instead of hanging on the library stall.
        assert elapsed < 8.0, f"timed out run took {elapsed:.1f}s"

        # ---- ERROR log on stdout, no INFO/DEBUG under -q ----------------------
        assert err == "", f"run logs/errors belong on stdout: {err!r}"
        assert "Traceback" not in out + err
        entries = _log_entries(out)
        assert [level for level, _ in entries] == ["ERROR"], entries
        error_msg = entries[0][1]
        assert error_msg.startswith(f"Root {root_a}: cold state mirror failed: cold state copy ")
        assert "timed out after 1s while atomically replacing cold copy" in error_msg, error_msg
        active_a = state_dir / root_a_key(root_a) / "state.sqlite3"
        assert f"active DB {active_a} is intact" in error_msg, error_msg
        assert "stale temp file may remain" in error_msg
        for info_fragment in ("Sync run ", "Cold mirror for ", "cold state copy updated"):
            assert info_fragment not in out, f"-q leaked INFO text: {info_fragment!r}"

        # ---- summary reports root A's mirror failure + overall exit 13 --------
        lines = out.splitlines()
        assert f"Root: {root_a}" in out and f"Root: {root_b}" in out
        assert f"error: cold state backup failed: cold state copy {cold_a} timed out after 1s while atomically replacing cold copy" in out
        assert "exit code: 13" in out
        assert "Done. exit=13 (one or more library roots could not be processed)" in out
        assert lines[-1] == "Done. exit=13 (one or more library roots could not be processed)"
        # Root B was still processed/finished normally after root A's timeout.
        assert "Alpha One" in out and "Beta One" in out
        root_b_block = out[out.index(f"Root: {root_b}"):]
        assert "error:" not in root_b_block and "exit code: 13" not in root_b_block
        assert rc == EXIT_ROOT_FAILURE, (rc, out, err)

        # ---- while the worker is still blocked ---------------------------------
        # The old cold copy is unchanged; active A has the new committed ledger.
        assert cold_a.read_bytes() == cold_a_before
        with StateStore.open(root_a, read_only=True, state_dir=state_dir) as active_store:
            assert active_store.integrity_check() == []
            assert active_store.get_item("A1").state is ItemState.READY
            assert "External/fresh.opus" in {
                r.relative_path for r in active_store.list_replaygain_files()
            }
        with StateStore.open(root_a, read_only=True) as old_cold:
            assert old_cold.integrity_check() == []
            assert "External/fresh.opus" not in {
                r.relative_path for r in old_cold.list_replaygain_files()
            }
        # Mirror temps exist while the worker is stuck at the rename stage.
        assert len(list((root_a / ".ytm-sync").glob(".state.sqlite3.mirror.*.tmp"))) == 1
        assert len(list(active_a.parent.glob(".state.sqlite3.mirror.*.local.tmp"))) == 1
        # Root B finished and its cold copy is valid/consistent.
        assert cold_b.is_file()
        with StateStore.open(root_b, read_only=True, state_dir=state_dir) as active_b:
            assert active_b.integrity_check() == []
            assert active_b.get_item("B1").state is ItemState.READY
        with StateStore.open(root_b, read_only=True) as cold_b_store:
            assert cold_b_store.integrity_check() == []
            assert cold_b_store.get_item("B1").state is ItemState.READY
    finally:
        # Always unblock the abandoned daemon worker before leaving the test.
        release.set()

    # ---- released worker: no late success log, temps cleaned, cold heals -----
    assert _wait_mirror_worker_done(10.0) == [], "daemon mirror worker still alive after release"
    deadline = time.monotonic() + 8.0
    leftovers: list[Path] = []
    while time.monotonic() < deadline:
        leftovers = _mirror_temps(root_a, state_dir) + _mirror_temps(root_b, state_dir)
        if not leftovers and cold_a.read_bytes() != cold_a_before:
            break
        time.sleep(0.03)
    assert leftovers == [], f"mirror temp leftovers after release: {leftovers}"
    # The blocked rename eventually completed in the abandoned worker, so the
    # cold copy is now the new consistent snapshot (with the fresh ledger row).
    assert cold_a.read_bytes() != cold_a_before
    with StateStore.open(root_a, read_only=True) as new_cold:
        assert new_cold.integrity_check() == []
        assert new_cold.get_item("A1").state is ItemState.READY
        assert "External/fresh.opus" in {
            r.relative_path for r in new_cold.list_replaygain_files()
        }
    with StateStore.open(root_a, read_only=True, state_dir=state_dir) as active_store:
        assert active_store.integrity_check() == []
        assert "External/fresh.opus" in {
            r.relative_path for r in active_store.list_replaygain_files()
        }
    assert not (root_a / ".ytm-sync" / "locks").exists()
    assert not (root_b / ".ytm-sync" / "locks").exists()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(cold_a) + suffix).exists()
        assert not Path(str(cold_b) + suffix).exists()
    # The captured CLI stdout never gained a late "cold copy replaced" INFO line
    # from the abandoned worker (it was already returned/restored).
    assert "cold copy replaced" not in out
    assert out.count("ERROR") == len(_log_entries(out)) == 1


def root_a_key(root: Path) -> str:
    from ytm_sync.state_paths import root_key

    return root_key(root)


# ===========================================================================
# 2) Sync / control / requeue all pass the configured timeout to the mirror.
# ===========================================================================


def test_sync_control_and_requeue_pass_configured_cold_mirror_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "library"
    seed = seed_playlist(
        root,
        [
            {"video_id": "M1", "title": "Mirror One"},
            {"video_id": "M2", "title": "Mirror Two"},
        ],
        playlist_title="Mirror Mix",
    )
    state_dir = tmp_path / "host-state"
    settings = make_settings(
        [root],
        env_extra={
            "YTM_SYNC_STATE_DIR": str(state_dir),
            "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS": "7",
            **navidrome_env([root]),
        },
    )
    assert settings.tools.cold_mirror_timeout_seconds == 7.0
    assert settings.state_dir == state_dir.resolve()

    seen: list[tuple[Path, object, object]] = []
    real_mirror = state_copies_module.mirror_cold_state

    def recording_mirror(root_arg, state_dir_arg=None, **kwargs):
        seen.append((Path(root_arg), state_dir_arg, kwargs.get("library_timeout")))
        return real_mirror(root_arg, state_dir_arg, **kwargs)

    monkeypatch.setattr(sync_module, "mirror_cold_state", recording_mirror)
    monkeypatch.setattr(controls_module, "mirror_cold_state", recording_mirror)
    monkeypatch.setattr(requeue_module, "mirror_cold_state", recording_mirror)

    # 1) sync: cold-seeded root, state_dir fresh -> cold bootstrap + mirror.
    (root / "urls.txt").unlink()
    sync_res = sync_module.run_sync(settings, adapters=seed.fakes.adapters(), run_id="wire-sync")
    assert sync_res.exit_code == EXIT_OK, sync_res.to_dict()
    assert sync_res.roots[0].errors == []
    assert len(seen) == 1
    assert seen[0][0] == root
    assert Path(seen[0][1]) == state_dir.resolve()
    assert seen[0][2] == 7.0

    # 2) control deletion: tombstone M1 in the active DB; end-of-control mirror.
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-m1", "/music/org/" + seed.paths["M1"], title="Mirror One")],
            }
        }
    )
    ctrl_res = controls_module.run_control(
        settings, subsonic=subsonic, adapters=seed.fakes.adapters(), force_sync=False
    )
    assert ctrl_res.exit_code == EXIT_OK, ctrl_res.to_dict()
    assert ctrl_res.errors == []
    assert len(seen) == 2
    assert seen[1][0] == root
    assert Path(seen[1][1]) == state_dir.resolve()
    assert seen[1][2] == 7.0

    # 3) requeue: clears M1's tombstone; end-of-requeue mirror.
    rq_res = requeue_module.run_requeue(settings, ["M1"])
    assert rq_res.exit_code == EXIT_OK, rq_res.to_dict()
    assert rq_res.errors == []
    assert len(seen) == 3
    assert seen[2][0] == root
    assert Path(seen[2][1]) == state_dir.resolve()
    assert seen[2][2] == 7.0
    assert all(timeout == 7.0 for _, _, timeout in seen)

    # All three mirrors succeeded: cold copy matches the final active state.
    with StateStore.open(root, read_only=True) as cold_store:
        assert cold_store.integrity_check() == []
        assert cold_store.get_item("M1") is None
        assert cold_store.get_item("M2").state is ItemState.READY
    assert not list(state_dir.rglob("*.tmp"))
    assert not list((root / ".ytm-sync").glob("*.tmp"))
