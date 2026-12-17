"""Active (host-local) state + in-library cold copy tests (task-10/11).

Architecture: the working SQLite DB and advisory locks live on a local
directory (``YTM_SYNC_STATE_DIR``; Compose bind-mounts the host project's
``./state``), keyed per root::

    <state_dir>/<root-key>/{state.sqlite3,locks/{job,control}.lock}

A *cold* self-contained SQLite snapshot is mirrored into each library at the
fixed path ``<root>/.ytm-sync/state.sqlite3`` after every mutating command
(sync per root, control at end, requeue at end) via SQLite online backup +
atomic replace.  Locks and ``-wal``/``-shm`` sidecars never appear in the
library.  A missing/empty active DB is bootstrapped from the cold copy on the
next writable open (fresh host, moved library, changed container root path);
read-only sync and inventory fall back to snapshotting the cold copy without
writing anything; the active DB wins whenever it exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from fakes import (
    FakeClock,
    FakeRsgain,
    FakeSubsonic,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    file_fingerprint,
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

from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.locking import RootJobLock
from ytm_sync.adapters.state import StateStore
from ytm_sync.domain import naming
from ytm_sync.exit_codes import (
    EXIT_CONTROL_FAILURE,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_ROOT_FAILURE,
)
from ytm_sync.models import ItemState
from ytm_sync.services.controls import run_control
from ytm_sync.services.inventory import build_inventory
from ytm_sync.services.requeue import run_requeue
from ytm_sync.services.sync import run_sync
from ytm_sync.state_copies import (
    cold_state_db_path,
    existing_state_db_path,
    mirror_cold_state as real_mirror_cold_state,
    state_db_exists,
)
from ytm_sync.state_paths import lock_dir, root_key, root_state_dir, state_db_path

import ytm_sync.services.controls as controls_module
import ytm_sync.services.requeue as requeue_module
import ytm_sync.services.sync as sync_module

URL = "https://www.youtube.com/playlist?list=PLreloc"
ARTIST = "Reloc Artist"
ALBUM = "Reloc Album"
R1_TITLE = "Relocated One"
R2_TITLE = "Relocated Two"
R1_REL = naming.build_relative_path(R1_TITLE, ALBUM, (ARTIST,))
R2_REL = naming.build_relative_path(R2_TITLE, ALBUM, (ARTIST,))
COLD_REL = ".ytm-sync/state.sqlite3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def independent_key(root: Path) -> str:
    """Independent restatement of the documented root_key contract."""

    normalized = os.path.normcase(str(Path(root).resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def cold_path(root: Path) -> Path:
    return root / ".ytm-sync" / "state.sqlite3"


def configure_source(
    root: Path, videos: list[tuple[str, str]] | None = None
) -> tuple[FakeYtMusic, FakeRsgain, Fakes]:
    videos = videos or [("R1", R1_TITLE), ("R2", R2_TITLE)]
    entries = [listed(vid, title) for vid, title in videos]
    listing = playlist_listing("PLreloc", "Relocated Mix", entries, url=URL)
    infos = {vid: make_info(vid, title, artist=ARTIST, album=ALBUM) for vid, title in videos}
    (root / "urls.txt").write_text(URL + "\n", encoding="utf-8")
    yt = FakeYtMusic(sources={URL: listing}, infos=infos)
    rsgain = FakeRsgain()
    return yt, rsgain, Fakes(ytmusic=yt, rsgain=rsgain)


def relocated_settings(
    root: Path, state_dir: Path, *, read_only: bool = False, extra: dict | None = None
):
    env: dict[str, str] = {"YTM_SYNC_STATE_DIR": str(state_dir)}
    if read_only:
        env["YTM_SYNC_READ_ONLY"] = "1"
    if extra:
        env.update(extra)
    return make_settings([root], env_extra=env)


def state_view(store: StateStore) -> dict:
    """Logical view of the state tables used to compare cold vs active DBs."""

    return {
        "items": sorted(
            (
                i.video_id,
                i.state.value,
                i.unavailable_reason,
                i.attempt_count,
                i.last_error,
            )
            for i in store.list_items()
        ),
        "local": sorted(
            (
                l.video_id,
                l.relative_path,
                l.size_bytes,
                l.mtime_ns,
                l.artwork_embedded,
                l.artwork_source,
            )
            for l in store.list_local_files()
        ),
        "ledger": sorted(
            (
                r.relative_path,
                r.size_bytes,
                r.mtime_ns,
                r.status,
                r.last_error,
                r.scanned_at,
            )
            for r in store.list_replaygain_files()
        ),
        "tombstones": sorted(
            (t.video_id, t.relative_path, t.reason) for t in store.list_tombstones()
        ),
        "pending": sorted(
            (w.kind.value, w.status.value, w.dedupe_key) for w in store.list_pending_work()
        ),
        "sources": sorted((s.youtube_id, s.kind.value, s.title) for s in store.list_sources()),
        "index": store.get_meta("replaygain_directory_index"),
        "legacy": store.get_meta("legacy_archive_imported_at"),
    }


def assert_cold_disk_clean(root: Path) -> None:
    """The cold copy is a single standalone DB; no sidecars/locks/temp files."""

    control = root / ".ytm-sync"
    cold = control / "state.sqlite3"
    assert cold.is_file(), f"cold state copy missing: {cold}"
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(cold) + suffix).exists(), f"unexpected cold sidecar {suffix}"
    assert not (control / "locks").exists()
    assert not (control / "locks" / "job.lock").exists()
    assert not (control / "locks" / "control.lock").exists()
    leftovers = [p.name for p in control.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == [], f"mirror/bootstrap temp files left in library: {leftovers}"


def assert_cold_matches_active(root: Path, state_dir: Path) -> dict:
    """Cold copy exists, is valid, clean, and logically equals the active DB."""

    assert_cold_disk_clean(root)
    cold = cold_path(root)
    active = state_db_path(root, state_dir)
    assert active.is_file(), f"active state DB missing: {active}"
    with StateStore.open(root, read_only=True) as cold_store:
        assert cold_store.is_new is False
        assert cold_store.integrity_check() == []
        cold_view = state_view(cold_store)
    with StateStore.open(root, read_only=True, state_dir=state_dir) as active_store:
        assert active_store.is_new is False
        assert active_store.integrity_check() == []
        active_view = state_view(active_store)
    assert cold_view == active_view, "cold copy diverged from active state"
    return cold_view


def seed_relocated(tmp_path: Path, name: str = "library"):
    """Root with R1+R2 synced through a relocated state dir; cold copy mirrored."""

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
    view = assert_cold_matches_active(root, state_dir)
    assert [i[0] for i in view["items"]] == ["R1", "R2"]
    assert {r[0] for r in view["ledger"]} == {R1_REL, R2_REL}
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
        "cold_bytes": cold_path(root).read_bytes(),
    }


# ===========================================================================
# Writable sync: active DB + locks in state_dir, cold copy inside the library
# ===========================================================================


def test_sync_mirrors_cold_copy_into_root_while_active_db_and_locks_stay_in_state_dir(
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

    # Library content, playlists, logs and run records stay in the root...
    assert (root / R1_REL).is_file()
    assert (root / R2_REL).is_file()
    assert (root / "playlists" / "Relocated Mix.m3u8").is_file()
    assert (root / "current.log").is_file()
    assert (root / ".ytm-sync" / "runs" / "reloc-sync-1.json").is_file()

    # ...and so does the self-contained COLD DB copy at the fixed path.
    cold = cold_path(root)
    assert cold == root / COLD_REL
    assert cold == cold_state_db_path(root)
    assert cold.is_file()
    assert cold.read_bytes().startswith(b"SQLite format 3\x00")
    # No root-local -wal/-shm/-journal and no lock files/directory in the root.
    assert_cold_disk_clean(root)

    # Active DB + job lock are relocated under <state_dir>/<root_key>/.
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
    assert sorted(p.name for p in state_dir.iterdir()) == [key]
    assert not (root / ".ytm-sync" / "locks").exists()

    # Cold copy is logically equal to the active DB: READY items + local files,
    # 2 ledger rows, directory index, source snapshot.
    view = assert_cold_matches_active(root, state_dir)
    assert [i[0] for i in view["items"]] == ["R1", "R2"]
    assert [(l[0], l[1]) for l in view["local"]] == [("R1", R1_REL), ("R2", R2_REL)]
    assert {r[0] for r in view["ledger"]} == {R1_REL, R2_REL}
    assert view["index"]
    assert view["sources"] == [("PLreloc", "playlist", "Relocated Mix")]
    # Reading the cold copy directly (default StateStore, no state_dir) works and
    # is the same state that would survive a backup/move of the library.
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.is_new is False
        assert cold_store.integrity_check() == []
        for vid, rel in (("R1", R1_REL), ("R2", R2_REL)):
            item = cold_store.get_item(vid)
            assert item is not None and item.state is ItemState.READY
            local = cold_store.get_local_file(vid)
            assert local is not None and local.relative_path == rel
            assert local.size_bytes == (root / rel).stat().st_size
        assert sorted(r.relative_path for r in cold_store.list_replaygain_files()) == sorted(
            [R1_REL, R2_REL]
        )
        assert cold_store.get_meta("replaygain_directory_index")
    # A default-location lock still uses the documented root-local advisory path,
    # but no sync created it.
    default_lock = RootJobLock(root)
    assert default_lock.path == root / ".ytm-sync" / "locks" / "job.lock"
    assert default_lock.path != job_lock
    assert not default_lock.path.exists()
    # The mirror temp file was atomically renamed; only the cold DB remains.
    assert "state.sqlite3" in {p.name for p in (root / ".ytm-sync").iterdir()}
    assert "runs" in {p.name for p in (root / ".ytm-sync").iterdir()}


def test_state_dir_keys_are_stable_per_root_and_two_roots_share_one_state_dir_with_cold_copies(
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
        active_db = state_dir / key / "state.sqlite3"
        assert active_db.is_file()
        assert (state_dir / key / "locks" / "job.lock").is_file()
        # Each root has its own cold copy, valid and clean, matching its active DB.
        assert cold_path(root).is_file()
        assert_cold_disk_clean(root)
        view = assert_cold_matches_active(root, state_dir)
        assert [i[0] for i in view["items"]] == [own_id]
        assert [r[0] for r in view["ledger"]] == [f"External/{own_id[-1].lower()}.opus"]
        # Default-location read sees the cold copy (no root-local active DB).
        with StateStore.open(root, read_only=True, clock=clock) as cold_store:
            assert cold_store.integrity_check() == []
            assert cold_store.get_item(own_id) is not None
            assert cold_store.get_item(other_id) is None
            assert [r.relative_path for r in cold_store.list_replaygain_files()] == [
                f"External/{own_id[-1].lower()}.opus"
            ]
        # Each root keeps its own logs/run record; no root-local locks.
        assert (root / "current.log").is_file()
        assert (root / ".ytm-sync" / "runs" / "reloc-two-roots.json").is_file()
        assert not (root / ".ytm-sync" / "locks").exists()


# ===========================================================================
# Read-only sync + inventory: active used when present; cold unchanged
# ===========================================================================


def test_readonly_sync_inventory_service_and_cli_leave_cold_copy_and_active_state_untouched(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    relocated_db = state_dir / key / "state.sqlite3"
    cold = cold_path(root)
    db_before = relocated_db.read_bytes()
    cold_fp_before = file_fingerprint(cold)
    # Keep the source list out of the way: no URLs -> no network/listing needed.
    (root / "urls.txt").unlink()
    assert_cold_disk_clean(root)

    # ---- read-only sync service: active exists -> active ledger/index read ----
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
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_discovery == "fast"
    assert m.replaygain_total_files == 2
    assert m.replaygain_candidates == 0
    assert m.replaygain_processed == 0
    assert m.integrity == "ok"
    assert rr.new_songs == []
    # Neither the library root (including the cold copy) nor the active state
    # dir changed at all.
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"read-only sync changed the library root: {diff_root}"
    assert not diff_state, f"read-only sync changed the relocated state dir: {diff_state}"
    assert relocated_db.read_bytes() == db_before
    assert file_fingerprint(cold) == cold_fp_before
    assert_cold_disk_clean(root)

    # ---- inventory service: active exists -> reports active path, no writes ---
    inv_settings = make_settings([root], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)})
    before_root = snapshot_tree(root)
    before_state = snapshot_tree(state_dir)
    inv = build_inventory(inv_settings, clock=clock, audio_info=fake_audio_info)

    assert inv.read_only is True
    assert inv.ok is True, inv.errors
    root_inv = inv.root_for(root)
    assert root_inv is not None and root_inv.status == "ok"
    assert existing_state_db_path(root, state_dir) == relocated_db
    assert state_db_exists(root, state_dir) is True
    assert root_inv.state_existed_on_disk is True
    assert root_inv.used_existing_state is True
    assert root_inv.simulated_migration is False
    assert root_inv.state_path == str(relocated_db)
    assert root_inv.state_counts.get("ready", 0) == 2
    assert root_inv.total_items == 2
    assert {e.video_id for e in root_inv.entries} >= {"R1", "R2"}
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"inventory service changed the library root: {diff_root}"
    assert not diff_state, f"inventory service changed the relocated state dir: {diff_state}"
    assert file_fingerprint(cold) == cold_fp_before
    assert relocated_db.read_bytes() == db_before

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
    assert file_fingerprint(cold) == cold_fp_before

    # ---- read-only sync CLI: reads active DB/ledger, writes nothing -----------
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
    assert (
        "replaygain=ok (incremental; tracked=2, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok"
    ) in proc_ro.stdout, proc_ro.stdout
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    diff_state = snapshot_diff(before_state, snapshot_tree(state_dir))
    assert not diff_root, f"read-only sync CLI changed the library root: {diff_root}"
    assert not diff_state, f"read-only sync CLI changed the relocated state dir: {diff_state}"
    assert relocated_db.read_bytes() == db_before
    assert file_fingerprint(cold) == cold_fp_before
    assert_cold_disk_clean(root)


# ===========================================================================
# Cold-only fallback: active state lost; read-only/inventory use the cold copy
# without creating any active state or touching the cold copy
# ===========================================================================


def test_cold_only_readonly_sync_and_inventory_fallback_without_creating_active_state(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir = b["root"], b["state_dir"]
    key = b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    (root / "urls.txt").unlink()
    cold = cold_path(root)
    cold_fp_before = file_fingerprint(cold)

    # Simulate a fresh host / lost active state: the whole host state dir is gone.
    shutil.rmtree(state_dir)
    assert not state_dir.exists()
    assert not state_db_path(root, state_dir).exists()
    assert existing_state_db_path(root, state_dir) == cold
    assert existing_state_db_path(root, state_dir / "elsewhere") == cold
    assert state_db_exists(root, state_dir) is True
    assert existing_state_db_path(root, None) == cold
    assert_cold_disk_clean(root)

    # ---- read-only sync falls back to a snapshot of the cold copy -------------
    ro_settings = relocated_settings(root, state_dir, read_only=True)
    rsgain.reset()
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    before_root = snapshot_tree(root)

    ro = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="cold-ro")

    assert ro.exit_code == EXIT_OK, ro.to_dict()
    assert ro.read_only is True
    rr = ro.roots[0]
    assert rr.read_only is True and rr.errors == []
    assert rr.maintenance.replaygain == "ok"
    assert rr.maintenance.replaygain_total_files == 2  # cold ledger was read
    assert rr.maintenance.replaygain_candidates == 0
    assert rr.maintenance.replaygain_processed == 0
    assert rr.maintenance.integrity == "ok"
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert fx.notifier.calls == []
    # No active state directory was created, and the cold copy was only read.
    assert not state_dir.exists()
    assert not state_db_path(root, state_dir).exists()
    assert not (state_dir / key).exists()
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    assert not diff_root, f"cold-only read-only sync changed the root: {diff_root}"
    assert file_fingerprint(cold) == cold_fp_before
    assert cold.read_bytes() == b["cold_bytes"]
    assert_cold_disk_clean(root)

    # ---- inventory service: reports the cold copy as the existing state ------
    inv_settings = make_settings([root], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)})
    before_root = snapshot_tree(root)
    inv = build_inventory(inv_settings, clock=clock, audio_info=fake_audio_info)

    assert inv.ok is True, inv.errors
    root_inv = inv.root_for(root)
    assert root_inv is not None and root_inv.status == "ok"
    assert root_inv.state_path == str(cold)
    assert root_inv.state_existed_on_disk is True
    assert root_inv.used_existing_state is True
    assert root_inv.simulated_migration is False
    assert root_inv.state_counts.get("ready", 0) == 2
    assert root_inv.total_items == 2
    assert {e.video_id for e in root_inv.entries} >= {"R1", "R2"}
    # Inventory never bootstraps/writes anything: no active dir, cold unchanged.
    assert not state_dir.exists()
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    assert not diff_root, f"inventory service changed the root: {diff_root}"
    assert file_fingerprint(cold) == cold_fp_before
    assert_cold_disk_clean(root)

    # ---- inventory CLI (JSON) with no active state dir ------------------------
    before_root = snapshot_tree(root)
    proc = run_cli(
        tmp_path,
        ["inventory", "--json", "--root", str(root)],
        extra_env={"YTM_SYNC_STATE_DIR": str(state_dir)},
    )
    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["ok"] is True and data["read_only"] is True
    root_entry = data["roots"][0]
    assert Path(root_entry["state_path"]) == cold
    assert root_entry["state_existed_on_disk"] is True
    assert root_entry["used_existing_state"] is True
    assert root_entry["state_counts"].get("ready") == 2
    assert {entry["video_id"] for entry in root_entry["entries"]} >= {"R1", "R2"}
    assert not state_dir.exists()
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    assert not diff_root, f"inventory CLI changed the root: {diff_root}"
    assert file_fingerprint(cold) == cold_fp_before

    # ---- read-only sync CLI also reads the cold copy without creating active --
    before_root = snapshot_tree(root)
    proc_ro = run_cli(
        tmp_path,
        ["sync", "--read-only", "--root", str(root)],
        extra_env={"YTM_SYNC_STATE_DIR": str(state_dir)},
    )
    assert proc_ro.returncode == EXIT_OK, f"stdout:\n{proc_ro.stdout}\nstderr:\n{proc_ro.stderr}"
    assert "Done. exit=0 (success) [read-only]" in proc_ro.stdout
    assert (
        "replaygain=ok (incremental; tracked=2, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok"
    ) in proc_ro.stdout, proc_ro.stdout
    assert not state_dir.exists()
    diff_root = snapshot_diff(before_root, snapshot_tree(root))
    assert not diff_root, f"cold-only read-only sync CLI changed the root: {diff_root}"
    assert file_fingerprint(cold) == cold_fp_before
    assert_cold_disk_clean(root)


# ===========================================================================
# Writable bootstrap from cold-only (fresh host / host state lost)
# ===========================================================================


def test_writable_bootstrap_from_cold_only_restores_active_and_prevents_redownload(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    settings = b["settings"]
    cold = cold_path(root)
    (root / "urls.txt").unlink()

    # Host state completely lost; only the in-library cold copy remains.
    shutil.rmtree(state_dir)
    assert not state_dir.exists()
    assert not state_db_path(root, state_dir).exists()
    assert existing_state_db_path(root, state_dir) == cold
    cold_before = cold.read_bytes()
    assert_cold_disk_clean(root)

    # ---- writable sync bootstraps active from cold before opening it ---------
    rsgain.reset()
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    restored = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="cold-bootstrap")

    assert restored.exit_code == EXIT_OK, restored.to_dict()
    rr = restored.roots[0]
    assert rr.errors == [] and rr.skipped_reason == ""
    # No source list -> nothing downloaded; the restored state (R1/R2 READY and
    # the ledger/index) came from the cold copy, not from a fresh DB.
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert rr.outcomes == [] and rr.new_songs == []
    assert rr.maintenance.replaygain == "ok"
    assert rr.maintenance.replaygain_total_files == 2
    assert rr.maintenance.replaygain_candidates == 0
    assert rr.maintenance.replaygain_processed == 0
    assert rr.maintenance.integrity == "ok"
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert fx.notifier.calls == []
    # Active DB and job lock were recreated under the same key; cold re-mirrored.
    assert state_db_path(root, state_dir) == state_dir / key / "state.sqlite3"
    assert (state_dir / key / "state.sqlite3").is_file()
    assert (state_dir / key / "locks" / "job.lock").is_file()
    assert_cold_matches_active(root, state_dir)
    assert (root / "current.log").is_file()
    assert (root / ".ytm-sync" / "runs" / "cold-bootstrap.json").is_file()
    assert not (root / ".ytm-sync" / "locks").exists()

    # ---- write the same source list back: restored items prevent redownload --
    (root / "urls.txt").write_text(URL + "\n", encoding="utf-8")
    clock.advance(minutes=1)
    rsgain.reset()
    again = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="cold-bootstrap-2")

    assert again.exit_code == EXIT_OK, again.to_dict()
    rr2 = again.roots[0]
    assert rr2.errors == []
    assert yt.inspect_calls == [URL]
    assert yt.download_calls == []  # cold-restored READY items were not re-downloaded
    outcomes = {o.video_id: o for o in rr2.outcomes}
    assert outcomes["R1"].outcome.value == "skipped"
    assert outcomes["R1"].reason == "already_present"
    assert outcomes["R2"].reason == "already_present"
    assert rr2.new_songs == [] and fx.notifier.calls == []
    assert rsgain.invocation_count == 0  # restored ledger/index => up to date
    assert rr2.maintenance.replaygain == "ok"
    assert rr2.maintenance.replaygain_total_files == 2
    assert rr2.maintenance.replaygain_candidates == 0
    assert_cold_matches_active(root, state_dir)
    view = assert_cold_matches_active(root, state_dir)
    assert [i[0] for i in view["items"]] == ["R1", "R2"]


# ===========================================================================
# Moved library / changed container root path: cold bootstraps under a new key
# ===========================================================================


def test_moved_library_bootstraps_from_cold_under_new_root_key_without_rekeying(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path, name="library-old")
    old_root, state_dir, old_key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    old_active = state_dir / old_key / "state.sqlite3"
    old_active_before = old_active.read_bytes()
    old_cold_before = file_fingerprint(cold_path(old_root))

    # The whole library (including its cold copy under .ytm-sync/) is moved to a
    # new path, e.g. a different mount point / container root path.
    moved_root = tmp_path / "moved" / "music"
    moved_root.parent.mkdir(parents=True)
    shutil.copytree(old_root, moved_root)
    new_key = independent_key(moved_root)
    assert new_key != old_key
    assert state_db_path(moved_root, state_dir) == state_dir / new_key / "state.sqlite3"
    assert not (state_dir / new_key / "state.sqlite3").exists()  # no active state yet
    assert cold_path(moved_root).is_file()
    assert cold_path(moved_root).read_bytes() == cold_path(old_root).read_bytes()

    # ---- changed root path (same host state dir): new key bootstraps from cold
    moved_settings = make_settings(
        [moved_root], env_extra={"YTM_SYNC_STATE_DIR": str(state_dir)}
    )
    rsgain.reset()
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    res = run_sync(moved_settings, adapters=fx.adapters(), clock=clock, run_id="moved-run")

    assert res.exit_code == EXIT_OK, res.to_dict()
    rr = res.roots[0]
    assert rr.errors == [] and rr.skipped_reason == ""
    # Cold-bootstrapped state: R1/R2 READY -> nothing downloaded, not even listed?
    # The copied urls.txt is read, so the listing is flat-inspected, but existing
    # READY items from the cold copy are skipped and never re-downloaded.
    assert yt.download_calls == []
    outcomes = {o.video_id: o for o in rr.outcomes}
    assert outcomes["R1"].reason == "already_present"
    assert outcomes["R2"].reason == "already_present"
    assert rr.new_songs == [] and fx.notifier.calls == []
    assert rsgain.invocation_count == 0  # copied ledger/index in cold -> up to date
    assert rr.maintenance.replaygain == "ok"
    assert rr.maintenance.replaygain_total_files == 2
    assert rr.maintenance.replaygain_candidates == 0
    # New active DB created under the NEW key by bootstrapping from the cold copy.
    new_active = state_dir / new_key / "state.sqlite3"
    assert new_active.is_file()
    assert (state_dir / new_key / "locks" / "job.lock").is_file()
    view = assert_cold_matches_active(moved_root, state_dir)
    assert [i[0] for i in view["items"]] == ["R1", "R2"]
    assert view["index"]
    assert (moved_root / "current.log").is_file()
    assert (moved_root / ".ytm-sync" / "runs" / "moved-run.json").is_file()
    assert not (moved_root / ".ytm-sync" / "locks").exists()
    # No rekey/mutation of the old key or old library happened.
    assert old_active.read_bytes() == old_active_before
    assert file_fingerprint(cold_path(old_root)) == old_cold_before
    assert old_root.exists() and not (old_root / ".ytm-sync" / "locks").exists()

    # ---- fresh host state + moved root: read-only/inventory use the cold copy --
    fresh_state = tmp_path / "fresh-host-state"
    assert not fresh_state.exists()
    inv_settings = make_settings(
        [moved_root], env_extra={"YTM_SYNC_STATE_DIR": str(fresh_state)}
    )
    inv = build_inventory(inv_settings, clock=clock, audio_info=fake_audio_info)
    assert inv.ok is True, inv.errors
    root_inv = inv.root_for(moved_root)
    assert root_inv is not None and root_inv.status == "ok"
    assert root_inv.state_path == str(cold_path(moved_root))
    assert root_inv.state_existed_on_disk is True
    assert root_inv.used_existing_state is True
    assert root_inv.state_counts.get("ready", 0) == 2
    assert not fresh_state.exists()  # inventory/lookup never creates active state
    assert not (fresh_state / new_key).exists()
    # Read-only sync with the fresh (missing) state dir also uses the cold copy.
    ro_settings = make_settings(
        [moved_root],
        env_extra={"YTM_SYNC_READ_ONLY": "1", "YTM_SYNC_STATE_DIR": str(fresh_state)},
    )
    rsgain.reset()
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    ro = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="moved-ro")
    assert ro.exit_code == EXIT_OK, ro.to_dict()
    assert ro.roots[0].errors == []
    assert ro.roots[0].maintenance.replaygain_total_files == 2
    assert ro.roots[0].maintenance.replaygain_candidates == 0
    assert yt.download_calls == []
    assert rsgain.invocation_count == 0
    assert not fresh_state.exists()
    assert_cold_matches_active(moved_root, state_dir)


# ===========================================================================
# Cold copy with non-empty WAL fails closed (no silent data loss)
# ===========================================================================


def test_bootstrap_refuses_cold_copy_with_nonempty_wal_and_touches_nothing(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path, name="library-wal")
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    settings = b["settings"]
    cold = cold_path(root)
    (root / "urls.txt").unlink()
    # Simulate host state loss plus a stale non-empty WAL next to the cold copy.
    shutil.rmtree(state_dir)
    cold_wal = Path(str(cold) + "-wal")
    cold_wal.write_bytes(b"stale non-empty cold wal -- committed pages may be lost")
    cold_before = cold.read_bytes()
    wal_before = cold_wal.read_bytes()
    # seed_relocated's baseline sync already wrote/rotated current.log; the
    # failed cold-WAL attempt must leave it byte-for-byte untouched.
    log_path = root / "current.log"
    assert log_path.is_file()
    log_before = (log_path.read_bytes(), log_path.stat().st_mtime_ns)
    assert not state_dir.exists()

    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="cold-wal-fail")

    assert res.exit_code == EXIT_ROOT_FAILURE, res.to_dict()
    rr = res.roots[0]
    assert rr.exit_code == EXIT_ROOT_FAILURE
    assert rr.errors and "non-empty WAL sidecar exists" in rr.errors[0]
    assert "cannot restore working state from cold copy" in rr.errors[0]
    assert "stale cold copy before retrying" in rr.errors[0]
    assert rr.outcomes == []
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert rsgain.invocation_count == 0
    # Fail closed: active state dir not created, cold DB/WAL untouched, no logs.
    # (The relocated job lock may be created before the store open fails, but no
    # active state DB is ever created.)
    assert not state_db_path(root, state_dir).exists()
    assert list(state_dir.glob("*/state.sqlite3")) == []
    assert cold.read_bytes() == cold_before
    assert cold_wal.read_bytes() == wal_before
    assert (log_path.read_bytes(), log_path.stat().st_mtime_ns) == log_before
    assert not (root / ".ytm-sync" / "runs" / "cold-wal-fail.json").exists()
    assert not (root / ".ytm-sync" / "locks").exists()
    # Read-only fallback refuses the same cold copy with a non-empty WAL too.
    ro_settings = relocated_settings(root, state_dir, read_only=True)
    ro = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="cold-wal-ro")
    assert ro.exit_code == EXIT_ROOT_FAILURE, ro.to_dict()
    assert "non-empty WAL sidecar exists" in ro.roots[0].errors[0]
    assert not state_db_path(root, state_dir).exists()
    assert cold.read_bytes() == cold_before
    assert cold_wal.read_bytes() == wal_before
    assert (log_path.read_bytes(), log_path.stat().st_mtime_ns) == log_before


# ===========================================================================
# Requeue CLI: active DB cleared, cold copy re-mirrored, no root-local locks
# ===========================================================================


def test_cli_requeue_clears_tombstone_in_active_and_mirrors_the_cold_copy(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    clock = b["clock"]
    relocated_db = state_dir / key / "state.sqlite3"
    cold = cold_path(root)

    # Tombstone in the active DB, then mirror the cold copy to match (as a
    # mutating command would).
    with StateStore.open(root, read_only=False, clock=clock, state_dir=state_dir) as store:
        store.record_tombstone("R1", relative_path=R1_REL, reason="navidrome_delete", now=clock.current)
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert len(store.list_tombstones()) == 1
    real_mirror_cold_state(root, state_dir)
    view_before = assert_cold_matches_active(root, state_dir)
    assert [t[0] for t in view_before["tombstones"]] == ["R1"]
    cold_before = cold.read_bytes()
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

    # Active DB: tombstone cleared; R2 READY; ledger/index survived.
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
    # Cold copy was re-mirrored by the requeue service: tombstone cleared there
    # too and it matches active; no sidecars/locks/temp files.
    view_after = assert_cold_matches_active(root, state_dir)
    assert view_after["tombstones"] == []
    assert [i[0] for i in view_after["items"]] == ["R2"]
    assert cold.read_bytes() != cold_before
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.integrity_check() == []
        assert cold_store.get_item("R1") is None
        assert cold_store.get_tombstone("R1") is None
        assert cold_store.get_item("R2").state is ItemState.READY
    # Root-local changes are limited to the cold copy (+ its parent dir mtime):
    # no logs/runs/audio were touched, no locks created in the root.
    diff = snapshot_diff(before_root, snapshot_tree(root))
    assert set(diff) <= {".ytm-sync", COLD_REL}, f"unexpected root changes: {sorted(diff)}"
    assert not (root / ".ytm-sync" / "locks").exists()
    assert relocated_db.is_file()
    assert (state_dir / key / "locks" / "job.lock").is_file()


# ===========================================================================
# Controls: cold mirror after deletion; trash stays local; pending retry
# ===========================================================================


def test_control_deletion_mirrors_cold_copy_and_keeps_trash_in_library_root(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    fx, clock = b["fx"], b["clock"]
    original_bytes = (root / R1_REL).read_bytes()

    settings = relocated_settings(root, state_dir, extra=navidrome_env([root]))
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
    assert result.sync_result is None
    assert [r["id"] for r in subsonic.removed] == ["song-r1"]
    assert subsonic.entries("del1") == []
    assert len(result.deletion_outcomes) == 1
    outcome = result.deletion_outcomes[0]
    assert outcome.status == "deleted" and outcome.video_id == "R1"
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs"]

    # Quarantine/trash stays inside the library root; R2 stays in place.
    assert not (root / R1_REL).exists()
    trash_files = [p for p in (root / ".ytm-sync" / "trash").iterdir() if p.is_file()]
    assert len(trash_files) == 1 and trash_files[0].read_bytes() == original_bytes
    assert (root / R2_REL).is_file()
    assert (root / "current.log").is_file()
    assert (root / ".ytm-sync" / "runs").is_dir()

    # Locks only in the relocated state dir (control lock + deletion job lock).
    locks = state_dir / key / "locks"
    assert sorted(p.name for p in locks.iterdir()) == ["control.lock", "job.lock"]
    assert not (root / ".ytm-sync" / "locks").exists()

    # Active DB and mirrored cold copy both carry the tombstone; trash/locks are
    # NOT inside the cold SQLite file and no sidecars are left in the root.
    view = assert_cold_matches_active(root, state_dir)
    assert view["tombstones"] == [("R1", R1_REL, "navidrome_delete")]
    # list_items includes tombstoned R1 (state tombstoned) alongside READY R2;
    # R1 has no local-file row and R2 remains on disk.
    assert {i[0]: i[1] for i in view["items"]} == {"R1": "tombstoned", "R2": "ready"}
    assert [l[0] for l in view["local"]] == ["R2"]
    assert view["pending"] == []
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
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.integrity_check() == []
        assert cold_store.get_item("R1").state is ItemState.TOMBSTONED
        assert cold_store.get_item("R2").state is ItemState.READY
    assert (state_dir / key / "state.sqlite3").is_file()


def test_control_retries_pending_cleanup_from_cold_only_after_host_state_loss(
    tmp_path: Path,
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    fx, clock = b["fx"], b["clock"]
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

    class FailingQuarantineGate(WriteGate):
        def quarantine(self, root_arg, relative_path, *, now, token=None):
            raise OSError(f"simulated quarantine failure for {relative_path}")

    # First control run: API ack + tombstone recorded, quarantine fails ->
    # tombstoned + pending cleanup row; the end-of-control mirror still copies
    # that committed state into the cold copy inside the library.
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
    cold = cold_path(root)
    assert cold.is_file()
    assert_cold_disk_clean(root)
    view_first = assert_cold_matches_active(root, state_dir)
    assert view_first["tombstones"] == [("R1", R1_REL, "navidrome_delete")]
    assert view_first["pending"] == [("delete", "server_removed", "del:del1:song:song-r1:0")]
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        pending = store.list_pending_work()
        assert len(pending) == 1
        assert pending[0].payload["video_id"] == "R1"
        assert pending[0].status.value == "server_removed"
        assert store.get_item("R2").state is ItemState.READY
    trash_dir = root / ".ytm-sync" / "trash"
    assert not trash_dir.exists() or list(trash_dir.iterdir()) == []
    cold_before_loss = cold.read_bytes()

    # ---- host state loss: the whole active state dir disappears.  The second
    # control run has an EMPTY del playlist (no candidates); it must still find
    # the root via the COLD copy, bootstrap active from it, retry cleanup and
    # re-mirror the updated cold copy. -----------------------------------------
    shutil.rmtree(state_dir)
    assert not state_dir.exists()
    assert not state_db_path(root, state_dir).exists()
    assert state_db_exists(root, state_dir) is True
    assert existing_state_db_path(root, state_dir) == cold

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
    assert len(trash_files) == 1 and trash_files[0].read_bytes() == original_bytes
    # No new API removal was needed; the server entry was already gone.
    assert subsonic.remove_attempts == [{"playlist_id": "del1", "index": 0}]
    # Active DB was recreated from cold; cold was re-mirrored with cleanup done.
    assert (state_dir / key / "state.sqlite3").is_file()
    assert (state_dir / key / "locks" / "control.lock").is_file()
    assert (state_dir / key / "locks" / "job.lock").is_file()
    assert not (root / ".ytm-sync" / "locks").exists()
    assert cold.read_bytes() != cold_before_loss
    view_after = assert_cold_matches_active(root, state_dir)
    assert view_after["pending"] == []
    assert view_after["tombstones"] == [("R1", R1_REL, "navidrome_delete")]
    assert {i[0]: i[1] for i in view_after["items"]} == {"R1": "tombstoned", "R2": "ready"}
    assert [l[0] for l in view_after["local"]] == ["R2"]
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert store.get_local_file("R1") is None
        assert store.list_pending_work() == []
        assert store.get_item("R2").state is ItemState.READY
    # Retried deletion report was sent for the now-quarantined track.
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs", "Deleted Songs"]
    assert fx.notifier.calls[1]["body"].splitlines()[:2] == [
        "Deleted 1 song",
        f" - {R1_REL}",
    ]


# ===========================================================================
# Relocated RootJobLock: per-root keys, contention, worker skip, cold mirror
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
    assert not (root_a / ".ytm-sync").exists()
    assert not (state_dir / key_a / "state.sqlite3").exists()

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
    # worker: no listing, no download, no state DB/cold copy/logs created.
    blocked = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="reloc-blocked")
    assert blocked.exit_code == EXIT_OK, blocked.to_dict()
    blocked_root = blocked.roots[0]
    assert "another sync or control job is running" in blocked_root.skipped_reason
    assert blocked_root.outcomes == [] and blocked_root.errors == []
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert fx.notifier.calls == []
    assert not (root_a / "current.log").exists()
    assert not (root_a / ".ytm-sync").exists()  # no cold copy either: nothing mutated
    assert not (state_dir / key_a / "state.sqlite3").exists()
    # Root B's lock file exists from the probe above, but root B was never synced
    # (no cold copy / no state DB / no logs) and root A's skip did not touch it.
    assert relocated_job_b.is_file()
    assert not (root_b / ".ytm-sync").exists()
    assert not (state_dir / key_b / "state.sqlite3").exists()

    # Release -> the next sync acquires the relocated lock, runs, and mirrors
    # the cold copy into the root; root-local locks still never appear.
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
    assert not (root_a / ".ytm-sync" / "locks").exists()
    view = assert_cold_matches_active(root_a, state_dir)
    assert [i[0] for i in view["items"]] == ["N1"]
    with StateStore.open(root_a, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("N1").state is ItemState.READY
        assert store.get_local_file("N1").relative_path == new_rel
    with StateStore.open(root_a, read_only=True, clock=clock) as cold_store:
        assert cold_store.integrity_check() == []
        assert cold_store.get_item("N1").state is ItemState.READY


# ===========================================================================
# Mirror failures surface as errors/nonzero exits; active state stays valid;
# the old cold copy is untouched until a later successful mirror heals it.
# ===========================================================================


def test_mirror_failures_surface_for_sync_control_and_requeue_and_heal_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = seed_relocated(tmp_path)
    root, state_dir, key = b["root"], b["state_dir"], b["key"]
    yt, rsgain, fx, clock = b["yt"], b["rsgain"], b["fx"], b["clock"]
    settings = relocated_settings(root, state_dir, extra=navidrome_env([root]))
    cold = cold_path(root)
    cold_before = cold.read_bytes()

    # ---- sync: a mutating pass commits to active, but the cold mirror fails ---
    # New external audio -> the active ledger/index change in this pass.
    fresh_rel = "External/fresh.opus"
    (root / "External").mkdir()
    (root / fresh_rel).write_bytes(b"fresh external audio after seed")
    rsgain.reset()
    clock.advance(minutes=2)
    fail_message = "simulated cold mirror failure"

    def failing_mirror(root_arg, state_dir_arg=None, **kwargs):
        raise OSError(fail_message)

    monkeypatch.setattr(sync_module, "mirror_cold_state", failing_mirror)
    failed = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="mirror-fail-sync")

    assert failed.exit_code == EXIT_ROOT_FAILURE, failed.to_dict()
    rr = failed.roots[0]
    assert rr.exit_code == EXIT_ROOT_FAILURE
    assert len(rr.errors) == 1
    assert "cold state backup failed" in rr.errors[0]
    assert fail_message in rr.errors[0]
    # The sync itself still completed and committed to the ACTIVE DB...
    assert {o.video_id: o.reason for o in rr.outcomes} == {
        "R1": "already_present",
        "R2": "already_present",
    }
    assert rr.new_songs == []
    assert (root / fresh_rel).is_file()
    assert rr.maintenance.replaygain == "ok"
    assert rr.maintenance.replaygain_processed == 1
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert fresh_rel in {r.relative_path for r in store.list_replaygain_files()}
        assert store.get_item("R1").state is ItemState.READY
    # ...but the on-disk cold copy is still the previous consistent snapshot.
    assert cold.read_bytes() == cold_before
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.integrity_check() == []
        assert fresh_rel not in {r.relative_path for r in cold_store.list_replaygain_files()}
    assert_cold_disk_clean(root)
    assert not (root / ".ytm-sync" / "locks").exists()

    # ---- control: deletion commits to active, mirror fails -> error + exit 13 --
    monkeypatch.setattr(controls_module, "mirror_cold_state", failing_mirror)
    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-r1", "/music/org/" + R1_REL, title=R1_TITLE)],
            }
        }
    )
    clock.advance(minutes=2)
    ctrl = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert ctrl.exit_code == EXIT_ROOT_FAILURE, ctrl.to_dict()
    assert any("cold state backup failed" in e and fail_message in e for e in ctrl.errors)
    # Deletion itself completed against the active DB / library.
    assert subsonic.entries("del1") == []
    assert [o.status for o in ctrl.deletion_outcomes] == ["deleted"]
    assert not (root / R1_REL).exists()
    trash_files = [p for p in (root / ".ytm-sync" / "trash").iterdir() if p.is_file()]
    assert len(trash_files) == 1
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert store.get_item("R2").state is ItemState.READY
    # Old cold snapshot untouched: still no tombstone, R1 READY, no fresh ledger.
    assert cold.read_bytes() == cold_before
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.get_item("R1").state is ItemState.READY
        assert cold_store.list_tombstones() == []
        assert fresh_rel not in {r.relative_path for r in cold_store.list_replaygain_files()}
    assert_cold_disk_clean(root)

    # ---- requeue: active cleared, mirror fails -> partial failure exit 10 ------
    monkeypatch.setattr(requeue_module, "mirror_cold_state", failing_mirror)
    clock.advance(minutes=1)
    rq = run_requeue(settings, ["R1"], clock=clock)

    assert rq.exit_code == EXIT_PARTIAL_FAILURE, rq.to_dict()
    assert any("cold state backup failed" in e and fail_message in e for e in rq.errors)
    assert [(o.video_id, o.status, o.previous_state) for o in rq.outcomes] == [
        ("R1", "requeued", "tombstoned")
    ]
    with StateStore.open(root, read_only=True, clock=clock, state_dir=state_dir) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1") is None
        assert store.list_tombstones() == []
        assert store.get_item("R2").state is ItemState.READY
    # Still the seed-time cold copy: R1 READY with its local row, no tombstone,
    # fresh ledger absent (control/requeue never reached the cold copy).
    assert cold.read_bytes() == cold_before
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.integrity_check() == []
        assert cold_store.get_item("R1").state is ItemState.READY
        assert cold_store.get_item("R2").state is ItemState.READY
        assert cold_store.get_local_file("R1") is not None
        assert cold_store.list_tombstones() == []
        assert fresh_rel not in {r.relative_path for r in cold_store.list_replaygain_files()}
    assert_cold_disk_clean(root)

    # ---- a later successful mirror (next sync) heals the cold copy ------------
    monkeypatch.setattr(sync_module, "mirror_cold_state", real_mirror_cold_state)
    # Drop the source list so the requeued R1 is not re-downloaded in this pass;
    # the point is only that the next successful sync re-mirrors active state.
    (root / "urls.txt").unlink()
    clock.advance(minutes=1)
    rsgain.reset()
    healed = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="mirror-heal-sync")

    assert healed.exit_code == EXIT_OK, healed.to_dict()
    assert healed.roots[0].errors == []
    assert healed.roots[0].maintenance.replaygain_pruned == 1  # stale R1_REL ledger row
    assert cold.read_bytes() != cold_before
    view = assert_cold_matches_active(root, state_dir)
    # Active state is now faithfully in the cold copy: R1 gone (requeued and its
    # stale ledger row pruned), R2 READY, fresh external ledger row present, no
    # tombstones/pending.
    assert [i[0] for i in view["items"]] == ["R2"]
    assert view["tombstones"] == []
    assert view["pending"] == []
    assert fresh_rel in {r[0] for r in view["ledger"]}
    assert {r[0] for r in view["ledger"]} == {R2_REL, fresh_rel}
    with StateStore.open(root, read_only=True, clock=clock) as cold_store:
        assert cold_store.get_item("R1") is None
        assert cold_store.get_item("R2").state is ItemState.READY
        assert fresh_rel in {r.relative_path for r in cold_store.list_replaygain_files()}
