"""YTM_SYNC_STATE_DIR relocation tests (task-10).

The live first Docker run failed with SQLite ``database is locked`` on
SMB/NFS/mergerfs/FUSE-backed music mounts.  ``YTM_SYNC_STATE_DIR`` moves each
root's SQLite database and advisory lock files to a local filesystem, keyed by
``root_key(root) = sha256(normcase(resolved root))[:16]``:

    <state_dir>/<key>/state.sqlite3
    <state_dir>/<key>/locks/{job,control}.lock

Logs, run records, playlists, downloads, staging and quarantine/trash stay in
the library root.  These tests drive the real sync, read-only sync, inventory
(service + CLI), requeue CLI, controls and RootJobLock with fakes and verify
both the relocated state and the absence of root-local DB/lock artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from fakes import (
    FakeClock,
    FakeRsgain,
    FakeSubsonic,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    listed,
    make_info,
    make_settings,
    navidrome_entry,
    navidrome_env,
    playlist_listing,
    run_cli,
    snapshot_diff,
    snapshot_tree,
    write_fake_audio,
)

from ytm_sync.adapters.locking import RootJobLock
from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.state import StateStore
from ytm_sync.domain import naming
from ytm_sync.exit_codes import EXIT_CONTROL_FAILURE, EXIT_OK
from ytm_sync.models import ItemState
from ytm_sync.services.controls import run_control
from ytm_sync.services.inventory import build_inventory
from ytm_sync.services.sync import run_sync
from ytm_sync.state_paths import lock_dir, root_key, root_state_dir, state_db_path

import ytm_sync.services.controls as controls_module

URL = "https://www.youtube.com/playlist?list=PLreloc"
ARTIST = "Reloc Artist"
ALBUM = "Reloc Album"
R1_TITLE = "Relocated One"
R2_TITLE = "Relocated Two"
R1_REL = naming.build_relative_path(R1_TITLE, ALBUM, (ARTIST,))
R2_REL = naming.build_relative_path(R2_TITLE, ALBUM, (ARTIST,))


def independent_key(root: Path) -> str:
    """Independent restatement of the documented root_key contract."""

    normalized = os.path.normcase(str(Path(root).resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def configure_source(root: Path, videos: list[tuple[str, str]] | None = None) -> tuple[FakeYtMusic, FakeRsgain, Fakes]:
    videos = videos or [("R1", R1_TITLE), ("R2", R2_TITLE)]
    entries = [listed(vid, title) for vid, title in videos]
    listing = playlist_listing("PLreloc", "Relocated Mix", entries, url=URL)
    infos = {
        vid: make_info(vid, title, artist=ARTIST, album=ALBUM) for vid, title in videos
    }
    (root / "urls.txt").write_text(URL + "\n", encoding="utf-8")
    yt = FakeYtMusic(sources={URL: listing}, infos=infos)
    rsgain = FakeRsgain()
    return yt, rsgain, Fakes(ytmusic=yt, rsgain=rsgain)


def relocated_settings(root: Path, state_dir: Path, *, read_only: bool = False, extra: dict | None = None):
    env: dict[str, str] = {"YTM_SYNC_STATE_DIR": str(state_dir)}
    if read_only:
        env["YTM_SYNC_READ_ONLY"] = "1"
    if extra:
        env.update(extra)
    return make_settings([root], env_extra=env)


def seed_relocated(tmp_path: Path, name: str = "library"):
    """Root with R1+R2 synced through a relocated state dir; fake calls reset."""

    root = tmp_path / name
    root.mkdir()
    state_dir = tmp_path / ("state-" + name)
    yt, rsgain, fx = configure_source(root)
    clock = FakeClock()
    settings = relocated_settings(root, state_dir)
    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-seed")
    assert res.exit_code == EXIT_OK, res.to_dict()
    assert res.roots[0].errors == []
    key = independent_key(root)
    assert root_key(root) == key
    assert state_db_path(root, state_dir) == state_dir / key / "state.sqlite3"
    assert (state_dir / key / "state.sqlite3").is_file()
    assert not (root / ".ytm-sync" / "state.sqlite3").exists()
    rsgain.reset()
    yt.download_calls.clear()
    yt.inspect_calls.clear()
    fx.notifier.calls.clear()
    return {
        "root": root,
        "state_dir": state_dir,
        "key": key,
        "yt": yt,
        "rsgain": rsgain,
        "fx": fx,
        "clock": clock,
        "settings": settings,
        "result": res,
    }


def assert_no_root_local_state(root: Path) -> None:
    control = root / ".ytm-sync"
    assert not (control / "state.sqlite3").exists()
    assert not (control / "state.sqlite3-wal").exists()
    assert not (control / "state.sqlite3-shm").exists()
    assert not (control / "locks").exists()
    assert not (control / "locks" / "job.lock").exists()
    assert not (control / "locks" / "control.lock").exists()


# ===========================================================================
# Writable sync relocation
# ===========================================================================


def test_sync_with_state_dir_relocates_db_and_locks_but_keeps_logs_runs_and_playlists_in_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    state_dir = tmp_path / "local-state"
    assert not state_dir.exists()  # production creates it (and parents) on demand
    yt, rsgain, fx = configure_source(root)
    clock = FakeClock()
    settings = relocated_settings(root, state_dir)
    assert settings.state_dir == state_dir.resolve()

    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-sync-1")

    assert res.exit_code == EXIT_OK, res.to_dict()
    rr = res.roots[0]
    assert rr.errors == [] and rr.skipped_reason == ""
    assert [c["video_id"] for c in yt.download_calls] == ["R1", "R2"]
    assert rr.new_songs == [f"{ARTIST} – {R1_TITLE}", f"{ARTIST} – {R2_TITLE}"]

    # Library content, logs, playlists and run records stay in the root.
    assert (root / R1_REL).is_file()
    assert (root / R2_REL).is_file()
    assert (root / "playlists" / "Relocated Mix.m3u8").is_file()
    assert (root / "current.log").is_file()
    assert (root / ".ytm-sync" / "runs" / "reloc-sync-1.json").is_file()
    # ...but DB/WAL/SHM and lock files are NOT under the library root.
    assert_no_root_local_state(root)

    # Relocated layout: <state_dir>/<root_key>/{state.sqlite3,locks/job.lock}.
    key = independent_key(root)
    assert root_key(root) == key
    assert root_state_dir(root, state_dir) == state_dir / key
    assert state_db_path(root, state_dir) == state_dir / key / "state.sqlite3"
    relocated_db = state_dir / key / "state.sqlite3"
    assert relocated_db.is_file()
    assert lock_dir(root, state_dir) == state_dir / key / "locks"
    assert lock_dir(root, None) == root / ".ytm-sync" / "locks"
    job_lock = state_dir / key / "locks" / "job.lock"
    assert job_lock.is_file()
    assert sorted(p.name for p in (state_dir / key / "locks").iterdir()) == ["job.lock"]
    assert not (state_dir / key / "locks" / "control.lock").exists()
    # Only the state key directory exists directly under the state dir.
    assert sorted(p.name for p in state_dir.iterdir()) == [key]

    # The relocated DB holds the real state: items, local files, ledger, index.
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        for vid, rel in (("R1", R1_REL), ("R2", R2_REL)):
            item = store.get_item(vid)
            assert item is not None and item.state is ItemState.READY
            local = store.get_local_file(vid)
            assert local is not None and local.relative_path == rel
            assert local.size_bytes == (root / rel).stat().st_size
        assert sorted(r.relative_path for r in store.list_replaygain_files()) == sorted(
            [R1_REL, R2_REL]
        )
        assert store.get_meta("replaygain_directory_index")
        source = store.find_source_by_url(URL)
        assert source is not None
        assert [m.video_id for m in store.get_source_members(source.id)] == ["R1", "R2"]
    # No shadow/default-location DB was written: the root-local store is empty.
    with StateStore.open(root, read_only=True, clock=clock) as local:
        assert local.is_new is True
        assert local.get_item("R1") is None
        assert local.list_replaygain_files() == []
    # A default-location lock uses the documented root-local path and does not
    # collide with the relocated job lock.
    default_lock = RootJobLock(root)
    assert default_lock.path == root / ".ytm-sync" / "locks" / "job.lock"
    assert default_lock.path != job_lock


def test_state_dir_keys_are_stable_per_root_and_two_roots_share_one_state_dir(
    tmp_path: Path,
) -> None:
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    root_a.mkdir()
    root_b.mkdir()
    write_fake_audio(root_a / "External" / "a.opus", "EXTA", title="External A", artists=("Ext",), album="Ext")
    write_fake_audio(root_b / "External" / "b.opus", "EXTB", title="External B", artists=("Ext",), album="Ext")
    state_dir = tmp_path / "shared-state"
    settings = make_settings([root_a, root_b], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)})
    assert settings.state_dir == state_dir.resolve()
    yt = FakeYtMusic()
    fx = Fakes(ytmusic=yt, rsgain=FakeRsgain())
    clock = FakeClock()

    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-two-roots")

    assert res.exit_code == EXIT_OK, res.to_dict()
    key_a, key_b = independent_key(root_a), independent_key(root_b)
    assert key_a != key_b
    assert root_key(root_a) == key_a and root_key(root_b) == key_b
    # root_key is stable across trailing separators / Path vs str / relative spelling.
    assert root_key(str(root_a) + os.sep) == key_a
    assert root_key(str(root_a)) == key_a
    assert root_key(root_a / ".") == key_a
    assert state_db_path(root_a, state_dir) == state_dir / key_a / "state.sqlite3"
    assert state_db_path(root_b, state_dir) == state_dir / key_b / "state.sqlite3"
    assert sorted(p.name for p in state_dir.iterdir()) == sorted([key_a, key_b])

    for root, key, own_id, other_id in (
        (root_a, key_a, "EXTA", "EXTB"),
        (root_b, key_b, "EXTB", "EXTA"),
    ):
        db = state_dir / key / "state.sqlite3"
        assert db.is_file()
        assert (state_dir / key / "locks" / "job.lock").is_file()
        assert_no_root_local_state(root)
        assert (root / "current.log").is_file()
        assert (root / ".ytm-sync" / "runs" / "reloc-two-roots.json").is_file()
        # Each relocated DB contains only its own root's items and ledger.
        with StateStore.open(root, read_only=True, clock=clock) as local:
            assert local.is_new is True  # default location sees nothing
        with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
            assert store.integrity_check() == []
            assert store.get_item(own_id) is not None
            assert store.get_item(other_id) is None
            assert [r.relative_path for r in store.list_replaygain_files()] == [f"External/{own_id[-1].lower()}.opus"]


# ===========================================================================
# Read-only sync + inventory use the relocated DB; nothing is written anywhere
# ===========================================================================


def test_readonly_sync_inventory_service_and_cli_read_relocated_state_without_writes(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    settings = b["settings"]
    relocated_db = state_dir / key / "state.sqlite3"
    db_before = relocated_db.read_bytes()
    # Keep the source list out of the way: no URLs -> no network/listing needed.
    (root / "urls.txt").unlink()
    assert_no_root_local_state(root)

    # ---- read-only sync service ------------------------------------------------
    ro_settings = relocated_settings(root, state_dir, read_only=True)
    assert ro_settings.read_only is True and ro_settings.state_dir == state_dir.resolve()
    rsgain.reset()
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    before_root = snapshot_tree(root)
    before_state = snapshot_tree(state_dir)

    ro = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="reloc-ro")

    assert ro.exit_code == EXIT_OK, ro.to_dict()
    assert ro.read_only is True
    rr = ro.roots[0]
    assert rr.read_only is True and rr.errors == []
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert fx.notifier.calls == []
    # Read-only found the existing relocated ledger/index: both tracks up to date.
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_discovery == "fast"
    assert m.replaygain_total_files == 2
    assert m.replaygain_candidates == 0
    assert m.replaygain_processed == 0
    assert m.replaygain_failed_files == 0
    assert m.integrity == "ok"
    assert rr.new_songs == []
    # Neither the library root nor the relocated state dir changed at all.
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"read-only sync changed the library root: {diff_root}"
    assert not diff_state, f"read-only sync changed the relocated state dir: {diff_state}"
    assert relocated_db.read_bytes() == db_before
    assert_no_root_local_state(root)

    # ---- inventory service reads the relocated DB -----------------------------
    inv_settings = make_settings([root], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)})
    before_root = snapshot_tree(root)
    before_state = snapshot_tree(state_dir)
    inv = build_inventory(inv_settings, clock=clock, audio_info=fake_audio_info)

    assert inv.read_only is True
    assert inv.ok is True, inv.errors
    root_inv = inv.root_for(root)
    assert root_inv is not None
    assert root_inv.status == "ok"
    # These two flags prove the DB was found at the relocated state path, not at
    # the absent root/.ytm-sync/state.sqlite3 (which would be simulated new state).
    assert root_inv.state_existed_on_disk is True
    assert root_inv.used_existing_state is True
    assert root_inv.simulated_migration is False
    assert root_inv.state_path == str(relocated_db)
    assert root_inv.state_counts.get("ready", 0) == 2
    assert root_inv.total_items == 2
    assert {e.video_id for e in root_inv.entries} >= {"R1", "R2"}
    assert root_inv.archive_exists is False  # downloaded.txt was never used
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"inventory service changed the library root: {diff_root}"
    assert not diff_state, f"inventory service changed the relocated state dir: {diff_state}"
    assert_no_root_local_state(root)

    # ---- inventory CLI (JSON) with YTM_SYNC_STATE_DIR in the isolated env ------
    before_root = snapshot_tree(root)
    before_state = snapshot_tree(state_dir)
    proc = run_cli(
        tmp_path,
        ["inventory", "--json", "--root", str(root)],
        extra_env={"YTM_SYNC_STATE_DIR": str(state_dir)},
    )

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["read_only"] is True and data["ok"] is True
    root_entry = data["roots"][0]
    assert Path(root_entry["root"]).resolve() == root.resolve()
    assert root_entry["status"] == "ok"
    assert root_entry["state_existed_on_disk"] is True
    assert root_entry["used_existing_state"] is True
    assert Path(root_entry["state_path"]) == relocated_db
    assert root_entry["state_counts"].get("ready") == 2
    assert {entry["video_id"] for entry in root_entry["entries"]} >= {"R1", "R2"}
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"inventory CLI changed the library root: {diff_root}"
    assert not diff_state, f"inventory CLI changed the relocated state dir: {diff_state}"
    assert relocated_db.read_bytes() == db_before

    # ---- read-only sync CLI with YTM_SYNC_STATE_DIR ----------------------------
    before_root = snapshot_tree(root)
    before_state = snapshot_tree(state_dir)
    proc_ro = run_cli(
        tmp_path,
        ["sync", "--read-only", "--root", str(root)],
        extra_env={"YTM_SYNC_STATE_DIR": str(state_dir)},
    )
    assert proc_ro.returncode == EXIT_OK, f"stdout:\n{proc_ro.stdout}\nstderr:\n{proc_ro.stderr}"
    assert "READ-ONLY MODE" in proc_ro.stdout
    assert "Done. exit=0 (success) [read-only]" in proc_ro.stdout
    # It read the relocated DB/ledger (both tracks tracked, 0 candidates)...
    assert (
        "replaygain=ok (incremental; tracked=2, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok"
    ) in proc_ro.stdout, proc_ro.stdout
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"read-only sync CLI changed the library root: {diff_root}"
    assert not diff_state, f"read-only sync CLI changed the relocated state dir: {diff_state}"
    assert relocated_db.read_bytes() == db_before
    assert_no_root_local_state(root)
    # Sanity: the relocated ledger itself is unchanged.
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert len(store.list_replaygain_files()) == 2
        assert store.get_item("R1").state is ItemState.READY
        assert store.get_item("R2").state is ItemState.READY


# ===========================================================================
# Requeue CLI clears a tombstone in the relocated DB
# ===========================================================================


def test_cli_requeue_clears_tombstone_in_relocated_state_and_never_creates_root_local_db(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    clock = b["clock"]
    relocated_db = state_dir / key / "state.sqlite3"

    with StateStore.open(root, read_only=False, clock=clock, state_dir=state_dir) as store:
        store.record_tombstone("R1", relative_path=R1_REL, reason="navidrome_delete", now=clock.current)
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert len(store.list_tombstones()) == 1
    assert_no_root_local_state(root)
    before_root = snapshot_tree(root)

    proc = run_cli(
        tmp_path,
        ["requeue", "R1", "--root", str(root)],
        extra_env={"YTM_SYNC_STATE_DIR": str(state_dir)},
    )

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Traceback" not in proc.stderr
    assert "requeued: R1 in " in proc.stdout
    assert "[was tombstoned]" in proc.stdout
    assert "eligible for download on next sync" in proc.stdout
    assert "Done. exit=0 (success)" in proc.stdout

    # The tombstone was cleared in the relocated DB; R2 is untouched; the
    # ledger/index (also relocated) survived the requeue.
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1") is None
        assert store.get_local_file("R1") is None
        assert store.get_tombstone("R1") is None
        assert store.list_tombstones() == []
        assert store.get_item("R2").state is ItemState.READY
        assert sorted(r.relative_path for r in store.list_replaygain_files()) == sorted(
            [R1_REL, R2_REL]
        )
        assert store.get_meta("replaygain_directory_index")
    # Requeue touched only relocated state: the library root is byte-identical
    # (it never writes session logs or run records) and no root-local DB was made.
    assert_no_root_local_state(root)
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    assert not diff_root, f"requeue CLI changed the library root: {diff_root}"
    assert relocated_db.is_file()
    assert (state_dir / key / "locks" / "job.lock").is_file()
    # Without the env, the default root-local DB does not contain R1/R2 at all.
    with StateStore.open(root, read_only=True, clock=clock) as local:
        assert local.is_new is True
        assert local.get_item("R2") is None


# ===========================================================================
# Controls: deletion store + job/control locks relocated, trash stays in root
# ===========================================================================


def test_control_deletion_uses_relocated_db_and_locks_while_trash_stays_in_library_root(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    relocated_db = state_dir / key / "state.sqlite3"
    original_bytes = (root / R1_REL).read_bytes()

    settings = relocated_settings(
        root,
        state_dir,
        extra=navidrome_env([root]),
    )
    assert settings.state_dir == state_dir.resolve()
    settings.navidrome.require_ready()
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-r1", "/music/org/" + R1_REL, title=R1_TITLE)],
            }
        }
    )
    clock.advance(minutes=5)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    assert result.errors == []
    assert result.sync_result is None  # del-only control did not trigger sync
    assert [r["id"] for r in subsonic.removed] == ["song-r1"]
    assert subsonic.entries("del1") == []
    assert len(result.deletion_outcomes) == 1
    outcome = result.deletion_outcomes[0]
    assert outcome.status == "deleted" and outcome.video_id == "R1"
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs"]

    # Quarantine/trash remains inside the library root (not relocated).
    assert not (root / R1_REL).exists()
    trash_dir = root / ".ytm-sync" / "trash"
    trash_files = [p for p in trash_dir.iterdir() if p.is_file()]
    assert len(trash_files) == 1
    assert trash_files[0].read_bytes() == original_bytes
    assert (root / R2_REL).is_file()
    assert (root / "current.log").is_file()
    assert (root / ".ytm-sync" / "runs").is_dir()

    # Relocated locks: control lock + job lock (used by the deletion phase).
    locks = state_dir / key / "locks"
    assert sorted(p.name for p in locks.iterdir()) == ["control.lock", "job.lock"]
    assert (locks / "control.lock").is_file()
    assert (locks / "job.lock").is_file()
    assert not (root / ".ytm-sync" / "locks").exists()
    # Relocated DB carries the tombstone; root-local DB/locks never appear.
    assert_no_root_local_state(root)
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        r1 = store.get_item("R1")
        assert r1 is not None and r1.state is ItemState.TOMBSTONED
        tombstone = store.get_tombstone("R1")
        assert tombstone is not None and tombstone.relative_path == R1_REL
        assert store.get_local_file("R1") is None
        assert store.list_pending_work() == []
        assert store.get_item("R2").state is ItemState.READY
        assert len(store.list_tombstones()) == 1
    with StateStore.open(root, read_only=True, clock=clock) as local:
        assert local.is_new is True
        assert local.get_item("R1") is None
        assert local.get_item("R2") is None
    assert relocated_db.is_file()


# ===========================================================================
# Relocated RootJobLock: per-root keys, contention, and worker skip
# ===========================================================================


def test_relocated_root_job_lock_is_per_root_and_blocks_second_sync_until_released(
    tmp_path: Path,
) -> None:
    root_a = tmp_path / "root-a"
    root_a.mkdir()
    root_b = tmp_path / "root-b"
    root_b.mkdir()
    state_dir = tmp_path / "state-locks"
    url = "https://www.youtube.com/playlist?list=PLlocked"
    new_rel = naming.build_relative_path("Locked New", "Lock Album", ("Lock Artist",))
    (root_a / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: playlist_listing("PLlocked", "Locked Mix", [listed("N1", "Locked New")], url=url)},
        infos={"N1": make_info("N1", "Locked New", artist="Lock Artist", album="Lock Album")},
    )
    fx = Fakes(ytmusic=yt, rsgain=FakeRsgain())
    clock = FakeClock()
    settings = make_settings([root_a], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)})
    key_a, key_b = independent_key(root_a), independent_key(root_b)
    assert key_a != key_b
    relocated_job_a = state_dir / key_a / "locks" / "job.lock"
    relocated_job_b = state_dir / key_b / "locks" / "job.lock"
    assert not relocated_job_a.exists()

    # One worker/"sync" holds the relocated per-root job lock.
    held = RootJobLock(root_a, state_dir=state_dir)
    assert held.path == relocated_job_a
    assert held.acquire() is True
    assert relocated_job_a.is_file()
    assert not (root_a / ".ytm-sync" / "locks").exists()
    # The lock is created at the relocated location only; no state DB yet.
    assert not (state_dir / key_a / "state.sqlite3").exists()
    assert_no_root_local_state(root_a)

    # A second lock instance for the SAME root contends on the relocated path.
    contender = RootJobLock(root_a, state_dir=state_dir)
    assert contender.path == relocated_job_a
    assert contender.acquire() is False
    # A different root has a different key/path and is NOT blocked by root A.
    other_root = RootJobLock(root_b, state_dir=state_dir)
    assert other_root.path == relocated_job_b
    assert other_root.acquire() is True
    other_root.release()
    assert not other_root.held

    # A sync pass for root A while the relocated job lock is held skips the
    # worker: no listing, no download, no state DB/log/session created.
    blocked = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-blocked")
    assert blocked.exit_code == EXIT_OK, blocked.to_dict()
    blocked_root = blocked.roots[0]
    assert "another sync or control job is running" in blocked_root.skipped_reason
    assert blocked_root.outcomes == [] and blocked_root.errors == []
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert fx.notifier.calls == []
    assert not (root_a / "current.log").exists()
    assert not (state_dir / key_a / "state.sqlite3").exists()
    assert_no_root_local_state(root_a)

    # Release -> the next sync acquires the relocated lock and runs normally.
    held.release()
    assert held.held is False
    clock.advance(minutes=1)
    ran = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-after-release")

    assert ran.exit_code == EXIT_OK, ran.to_dict()
    ran_root = ran.roots[0]
    assert ran_root.skipped_reason == ""
    assert ran_root.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    assert (root_a / new_rel).is_file()
    assert (root_a / "current.log").is_file()
    assert (root_a / ".ytm-sync" / "runs" / "reloc-after-release.json").is_file()
    assert (state_dir / key_a / "state.sqlite3").is_file()
    assert relocated_job_a.is_file()
    assert_no_root_local_state(root_a)
    with StateStore.open(root_a, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("N1").state is ItemState.READY
        assert store.get_local_file("N1").relative_path == new_rel


# ===========================================================================
# Controls: pending cleanup is retried from the relocated DB even with no del
# candidates (roots_to_process must find the relocated state DB).
# ===========================================================================


def test_control_retries_pending_cleanup_in_relocated_state_without_del_candidates(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    fx, clock, yt = b["fx"], b["clock"], b["yt"]
    original_bytes = (root / R1_REL).read_bytes()
    settings = relocated_settings(root, state_dir, extra=navidrome_env([root]))
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-r1", "/music/org/" + R1_REL, title=R1_TITLE)],
            }
        }
    )
    clock.advance(minutes=3)

    # First control run: API removal is acknowledged and the tombstone recorded,
    # but quarantine fails -> tombstoned + pending cleanup row in relocated DB.
    class FailingQuarantineGate(WriteGate):
        def quarantine(self, root_arg, relative_path, *, now, token=None):
            raise OSError(f"simulated quarantine failure for {relative_path}")

    real_gate = controls_module.WriteGate
    controls_module.WriteGate = FailingQuarantineGate
    try:
        first = run_control(
            settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
        )
    finally:
        controls_module.WriteGate = real_gate

    assert first.exit_code == EXIT_CONTROL_FAILURE, first.to_dict()
    assert subsonic.entries("del1") == []  # server side already removed
    assert (root / R1_REL).is_file()
    assert (root / R1_REL).read_bytes() == original_bytes
    assert_no_root_local_state(root)
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        pending = store.list_pending_work()
        assert len(pending) == 1
        assert pending[0].payload["video_id"] == "R1"
        assert pending[0].status.value == "server_removed"
    trash_dir = root / ".ytm-sync" / "trash"
    assert not trash_dir.exists() or list(trash_dir.iterdir()) == []

    # Second control run: del playlist is now EMPTY (no candidates).  The root
    # must still be processed because its relocated state DB holds pending
    # cleanup; otherwise the tombstoned file is never quarantined.
    clock.advance(minutes=1)
    second = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.errors == []
    assert len(second.deletion_outcomes) == 1
    retried = second.deletion_outcomes[0]
    assert retried.status == "deleted"
    assert retried.video_id == "R1"
    assert retried.relative_path == R1_REL
    assert retried.already_missing is False
    assert retried.quarantine_path and Path(retried.quarantine_path).is_file()
    assert Path(retried.quarantine_path).read_bytes() == original_bytes
    assert not (root / R1_REL).exists()
    trash_files = [p for p in trash_dir.iterdir() if p.is_file()]
    assert len(trash_files) == 1
    assert trash_files[0].read_bytes() == original_bytes
    # No new API removal was needed; the server entry was already gone.
    assert subsonic.remove_attempts == [{"playlist_id": "del1", "index": 0}]

    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert store.get_tombstone("R1") is not None
        assert store.get_local_file("R1") is None
        assert store.list_pending_work() == []
        assert store.get_item("R2").state is ItemState.READY
    assert_no_root_local_state(root)
    assert (state_dir / key / "locks" / "control.lock").is_file()
    assert (state_dir / key / "locks" / "job.lock").is_file()
    # Retried deletion report was sent for the now-quarantined track.
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs", "Deleted Songs"]
    assert fx.notifier.calls[1]["body"].splitlines()[:2] == [
        "Deleted 1 song",
        f" - {R1_REL}",
    ]
