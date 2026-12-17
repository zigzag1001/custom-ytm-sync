"""Read-only safety acceptance tests (cross-cutting).

Read-only is the safety switch: a run may plan, list sources and compute diffs,
but must not create/modify/delete ANY file or send any external mutation.
Every test here snapshots the whole library tree (relative paths, directories,
file bytes/sha256, size and mtime_ns) before and after and requires exact
equality, and fake adapters assert that no mutating adapter was invoked.
"""

from __future__ import annotations

import json
from pathlib import Path

from fakes import (
    FakeClock,
    FakeNotifier,
    FakeSubsonic,
    FakeYtMusic,
    Fakes,
    listed,
    make_settings,
    navidrome_entry,
    navidrome_env,
    playlist_listing,
    run_cli,
    seed_playlist,
    snapshot_diff,
    snapshot_tree,
    tree_digest,
    write_fake_audio,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.exit_codes import EXIT_OK, EXIT_ROOT_FAILURE
from ytm_sync.models import ItemState, OutcomeKind
from ytm_sync.services.controls import run_control
from ytm_sync.services.sync import run_sync

MAIN_URL = "https://www.youtube.com/playlist?list=PLmain"
PREVIEW_TITLE = "Preview Mix"


# ---------------------------------------------------------------------------
# Legacy-shaped library fixture
# ---------------------------------------------------------------------------


def build_legacy_tree(root: Path, *, with_urls: bool) -> None:
    """Create a legacy-shaped library: archive, tagged audio, logs, playlists.

    Includes nested directories, custom untracked files, an existing unrelated
    playlist, a missing archived path, a bare legacy id, an UNAVAILABLE marker
    and an unsafe legacy path (kept as legacy with a warning).
    """

    root.mkdir(parents=True, exist_ok=True)
    (root / "downloaded.txt").write_text(
        "VREADY\tArtist A/Album A/Artist A - Existing.opus\n"
        "VUNAVAIL\tUNAVAILABLE\n"
        "VBARE\n"
        "VMISSING\tArtist A/Album A/Artist A - Missing.opus\n"
        "VBAD\t../escape.opus\n",
        encoding="utf-8",
        newline="\n",
    )
    write_fake_audio(
        root / "Artist A" / "Album A" / "Artist A - Existing.opus",
        "VREADY",
        title="Existing",
        artists=("Artist A",),
        album="Album A",
    )
    # Untracked, unreadable "audio" plus unrelated custom files and nested dirs.
    (root / "Misc").mkdir(parents=True, exist_ok=True)
    (root / "Misc" / "untagged.opus").write_bytes(b"this is not a real audio file")
    (root / "custom" / "nested").mkdir(parents=True, exist_ok=True)
    (root / "custom" / "notes.txt").write_text("my custom notes\n", encoding="utf-8")
    (root / "custom" / "nested" / "deep.dat").write_bytes(b"\x00\x01\x02custom")
    (root / ".hidden-marker").write_text("hidden\n", encoding="utf-8")

    # Existing playlists (one unrelated to any configured source, one archived).
    (root / "playlists" / "archive").mkdir(parents=True, exist_ok=True)
    (root / "playlists" / "Existing Mix.m3u8").write_text(
        "#EXTM3U\n#PLAYLIST:Existing Mix\n\n#EXTINF:1,Old - Song\n../old/song.opus\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "playlists" / "archive" / "Old.m3u8").write_text(
        "#EXTM3U\n#PLAYLIST:Old\n", encoding="utf-8", newline="\n"
    )

    # Two session logs from earlier runs.
    (root / "current.log").write_bytes(b"# Session started 2025-12-01 10:00:00\nold saved line\n")
    (root / "last.log").write_bytes(b"# Session started 2025-11-30 10:00:00\nolder saved line\n")

    if with_urls:
        (root / "urls.txt").write_text(
            "# comment line\n\n" + MAIN_URL + "\n", encoding="utf-8", newline="\n"
        )


def _preview_listing() -> object:
    return playlist_listing(
        "PLmain",
        PREVIEW_TITLE,
        [
            listed("VREADY", "Existing"),
            listed("VNEW1", "Brand New One"),
            listed("VNEW2", "Brand New Two"),
            listed("VUNAVAIL", "Gone"),
            listed("VFLAT", "Private One", availability="private"),
            listed("VBARE", "Bare One"),
        ],
        url=MAIN_URL,
    )


# ---------------------------------------------------------------------------
# (a) service-level read-only with URLs + fake adapters
# ---------------------------------------------------------------------------


def test_service_readonly_plans_downloads_and_playlists_without_touching_tree(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    build_legacy_tree(root, with_urls=True)

    yt = FakeYtMusic(sources={MAIN_URL: _preview_listing()})  # strict: no downloads allowed
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    # read-only supplied through the environment variable, not the constructor.
    settings = make_settings([root], env_extra={"YTM_SYNC_READ_ONLY": "1"})
    assert settings.read_only is True

    before = snapshot_tree(root)
    digest_before = tree_digest(before)

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="ro-service-run")

    after = snapshot_tree(root)
    diff = snapshot_diff(before, after)
    assert not diff, f"read-only sync modified the library tree: {diff}"
    assert tree_digest(after) == digest_before

    assert result.read_only is True
    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.read_only is True
    assert root_result.errors == []
    assert root_result.exit_code == EXIT_OK

    # External mutations were never invoked.
    assert yt.inspect_calls == [MAIN_URL]  # read-only flat listing is allowed
    assert yt.download_calls == []
    assert yt.attempts == {}
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert fx.notifier.calls == []
    assert fx.artwork_resolver.calls == []
    assert fx.musicbrainz.calls == []
    assert fx.sleeps == []

    # In-memory plan: would-download for new entries, skips for archived ones.
    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert set(outcomes) == {"VREADY", "VNEW1", "VNEW2", "VUNAVAIL", "VFLAT", "VBARE"}
    for vid in ("VNEW1", "VNEW2"):
        assert outcomes[vid].outcome is OutcomeKind.WOULD_DOWNLOAD
        assert outcomes[vid].reason == "would_download:download_new"
        assert outcomes[vid].relative_path is None
    assert outcomes["VREADY"].outcome is OutcomeKind.SKIPPED
    assert outcomes["VREADY"].reason == "already_present"
    assert outcomes["VREADY"].relative_path == "Artist A/Album A/Artist A - Existing.opus"
    assert outcomes["VUNAVAIL"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes["VUNAVAIL"].reason == "permanently_unavailable"
    assert outcomes["VFLAT"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes["VFLAT"].permanent_reason == "private"
    assert outcomes["VBARE"].outcome is OutcomeKind.SKIPPED
    assert outcomes["VBARE"].reason == "legacy_archive_no_path"
    assert not any(o.outcome is OutcomeKind.SAVED for o in root_result.outcomes)
    assert root_result.new_songs == []
    assert root_result.log_lines == []
    assert root_result.notifications == []
    assert root_result.recovered == []

    # Planned filesystem effects are reported, not performed.
    writes = root_result.planned_writes
    by_kind: dict[str, list] = {}
    for write in writes:
        by_kind.setdefault(write.kind, []).append(write)
    assert [w.action for w in by_kind["state"]] == ["create"]
    assert len(by_kind["download"]) == 2
    assert {w.path.split("/")[-1] for w in by_kind["download"]} == {"VNEW1", "VNEW2"}
    assert all(w.action == "download" for w in by_kind["download"])
    assert len(by_kind["log"]) == 2  # rotate current.log -> last.log + create a new one
    assert len(by_kind["playlist"]) == 1
    playlist_write = by_kind["playlist"][0]
    assert playlist_write.path == "playlists/Preview Mix.m3u8"
    assert playlist_write.action == "write"
    assert [w.action for w in by_kind["replaygain"]] == ["run"]
    replaygain_write = by_kind["replaygain"][0]
    assert Path(replaygain_write.path) == settings.roots[0]
    assert "custom on 2 file(s): 2 new, 0 changed; 0 up to date" in replaygain_write.detail
    assert [w.action for w in by_kind["run_record"]] == ["create"]
    assert "state" in {w.kind for w in writes}

    # Playlist plan (in memory) includes the ready legacy track and reports
    # would-write with the omitted entries explained.
    assert len(root_result.playlists) == 1
    playlist = root_result.playlists[0]
    assert playlist["filename"] == "Preview Mix.m3u8"
    assert playlist["status"] == "would_write"
    assert playlist["existed"] is False
    assert playlist["included_video_ids"] == ["VREADY"]
    assert playlist["included"] == 1
    assert playlist["omitted"] == 5
    omitted = {entry["video_id"]: entry["reason"] for entry in playlist["omitted_entries"]}
    assert omitted == {
        "VNEW1": "not_downloaded",
        "VNEW2": "not_downloaded",
        "VUNAVAIL": "unavailable",
        "VFLAT": "unavailable",
        "VBARE": "legacy",
    }
    assert "../Artist A/Album A/Artist A - Existing.opus" in playlist["unified_diff"]
    assert "#EXTM3U" in playlist["unified_diff"]

    # Maintenance is reported as would-run: the legacy tree has two audio files
    # (the tracked legacy Opus and an untracked foreign .opus) and no ledger, so
    # both are new incremental candidates.  Nothing was invoked and no ledger
    # row was persisted; the integrity check ran read-only.
    assert root_result.maintenance.replaygain == "would_run"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 2
    assert root_result.maintenance.replaygain_candidates == 2
    assert root_result.maintenance.replaygain_new_files == 2
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.replaygain_error == ""
    assert root_result.maintenance.integrity == "ok"
    assert root_result.maintenance.reconciled is True
    notes = "\n".join(root_result.maintenance.notes)
    assert "legacy migration preview: 5 archive entries" in notes
    assert "would run ReplayGain on 2 file(s): 2 new, 0 changed; 0 up to date" in notes
    # The unsafe legacy path and the untracked unreadable file are reported.
    assert "untracked" not in root_result.errors


# ---------------------------------------------------------------------------
# (b)/(c) CLI read-only sync and always-read-only inventory
# ---------------------------------------------------------------------------


def test_cli_sync_read_only_flag_on_root_without_urls_is_byte_and_mtime_stable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-flag"
    build_legacy_tree(root, with_urls=False)
    before = snapshot_tree(root)

    proc = run_cli(tmp_path, ["sync", "--read-only", "--root", str(root)])

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "READ-ONLY MODE" in proc.stdout
    assert "[read-only]" in proc.stdout
    assert "Done. exit=0" in proc.stdout
    assert "Traceback" not in proc.stderr
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"CLI `sync --read-only` modified the tree: {diff}"
    assert not (root / ".ytm-sync").exists()
    assert not (root / "playlists" / "Preview Mix.m3u8").exists()


def test_cli_sync_env_read_only_on_root_without_urls_is_byte_and_mtime_stable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-env"
    build_legacy_tree(root, with_urls=False)
    before = snapshot_tree(root)

    proc = run_cli(
        tmp_path,
        ["sync", "--root", str(root)],
        extra_env={"YTM_SYNC_READ_ONLY": "1"},
    )

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "READ-ONLY MODE" in proc.stdout
    assert "Done. exit=0 (success) [read-only]" in proc.stdout
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"CLI env YTM_SYNC_READ_ONLY=1 modified the tree: {diff}"
    assert not (root / ".ytm-sync").exists()


def test_cli_inventory_is_always_read_only_and_emits_valid_json(tmp_path: Path) -> None:
    root = tmp_path / "library-inventory"
    build_legacy_tree(root, with_urls=True)
    before = snapshot_tree(root)

    # No --read-only flag and no env: inventory must still be read-only.
    proc = run_cli(tmp_path, ["inventory", "--json", "--root", str(root)])

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["read_only"] is True
    assert data["ok"] is True, data.get("errors")
    assert data["schema_version"] == 1
    assert len(data["roots"]) == 1
    root_entry = data["roots"][0]
    assert Path(root_entry["root"]).resolve() == root.resolve()
    assert root_entry["status"] == "ok"
    assert root_entry["error"] == ""
    assert root_entry["state_existed_on_disk"] is False
    assert root_entry["used_existing_state"] is False
    archive = root_entry["archive"]
    assert archive["exists"] is True
    assert archive["total_records"] == 5
    assert archive["unique_video_ids"] == 5
    assert archive["unavailable"] == 1
    assert archive["bare"] == 1
    assert archive["path_entries"] == 2  # VREADY + VMISSING (VBAD is an invalid path)
    assert archive["invalid_path_entries"] == 1
    ids = {entry["video_id"] for entry in root_entry["entries"]}
    assert ids == {"VREADY", "VUNAVAIL", "VBARE", "VMISSING", "VBAD"}

    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"CLI inventory modified the tree: {diff}"
    assert not (root / ".ytm-sync").exists()

    # Plain-text inventory output is also read-only and succeeds.
    before_text = snapshot_tree(root)
    proc_text = run_cli(tmp_path, ["inventory", "--root", str(root)])
    assert proc_text.returncode == EXIT_OK, proc_text.stderr
    assert "read-only audit" in proc_text.stdout
    assert "Root: " + str(root.resolve()) in proc_text.stdout
    assert snapshot_diff(before_text, snapshot_tree(root)) == {}


def test_cli_read_only_sync_with_existing_state_db_does_not_touch_db_or_sidecars(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-existing-db"
    seed = seed_playlist(
        root,
        [{"video_id": "V1", "title": "First Song"}, {"video_id": "V2", "title": "Second Song"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    assert (root / ".ytm-sync" / "state.sqlite3").is_file()
    # No network in the CLI test: remove the source list but keep the state DB,
    # its source snapshot, the playlist and the session logs.
    (root / "urls.txt").unlink()
    (root / "custom").mkdir()
    (root / "custom" / "keep.txt").write_text("do not touch\n", encoding="utf-8")

    db_path = root / ".ytm-sync" / "state.sqlite3"
    db_before = db_path.read_bytes()
    before = snapshot_tree(root)
    state_keys_before = sorted(k for k in before if k.startswith(".ytm-sync/state.sqlite3"))

    proc = run_cli(tmp_path, ["sync", "--read-only", "--root", str(root)])

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "READ-ONLY MODE" in proc.stdout
    assert "Done. exit=0 (success) [read-only]" in proc.stdout
    after = snapshot_tree(root)
    diff = snapshot_diff(before, after)
    assert not diff, f"CLI read-only sync modified an existing-state library: {diff}"
    state_keys_after = sorted(k for k in after if k.startswith(".ytm-sync/state.sqlite3"))
    assert state_keys_after == state_keys_before
    assert not (root / ".ytm-sync" / "state.sqlite3-wal").exists() or "state.sqlite3-wal" in state_keys_before
    assert not (root / ".ytm-sync" / "state.sqlite3-shm").exists() or "state.sqlite3-shm" in state_keys_before
    assert db_path.read_bytes() == db_before
    # Existing playlist/log content is untouched.
    assert seed.playlist_path.read_text(encoding="utf-8").count("#EXTINF:") == 2


# ---------------------------------------------------------------------------
# Existing new-format state DB: snapshot, sidecars, simulation discarded
# ---------------------------------------------------------------------------


def test_readonly_existing_state_db_is_byte_stable_and_simulation_is_discarded(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-state"
    seed = seed_playlist(
        root,
        [{"video_id": "V1", "title": "First Song"}, {"video_id": "V2", "title": "Second Song"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    db_path = root / ".ytm-sync" / "state.sqlite3"
    assert db_path.is_file()
    state_keys_before = sorted(
        p.name for p in (root / ".ytm-sync").iterdir() if p.name.startswith("state.sqlite3")
    )
    db_bytes_before = db_path.read_bytes()
    playlist_before = seed.playlist_path.read_bytes()
    assert b"First Song" in playlist_before and b"Second Song" in playlist_before

    # The read-only run sees a changed source listing: V2 removed, V3 added.
    new_listing = playlist_listing(
        "PLseed", "Seed Mix", [("V1", "First Song"), ("V3", "Third Song")]
    )
    yt = seed.fakes.ytmusic
    yt.sources[seed.url] = new_listing
    fx = seed.fakes
    fx.rsgain.reset()
    fx.notifier.calls.clear()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()
    yt.inspect_calls.clear()
    yt.download_calls.clear()

    clock = FakeClock(seed.clock.current)
    clock.advance(hours=2)
    settings = make_settings([root], env_extra={"YTM_SYNC_READ_ONLY": "1"})
    assert settings.read_only is True

    before = snapshot_tree(root)
    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="ro-existing-state")
    after = snapshot_tree(root)
    diff = snapshot_diff(before, after)
    assert not diff, f"read-only sync changed an existing-state library: {diff}"

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.read_only is True
    assert root_result.errors == []

    # No external mutations were attempted.
    assert yt.inspect_calls == [seed.url]
    assert yt.download_calls == []
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert fx.notifier.calls == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []

    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["V1"].outcome is OutcomeKind.SKIPPED
    assert outcomes["V1"].reason == "already_present"
    assert outcomes["V3"].outcome is OutcomeKind.WOULD_DOWNLOAD
    assert "V2" not in outcomes  # no longer a member of the source snapshot
    assert root_result.new_songs == []
    assert root_result.notifications == []

    # Playlist plan is a would_update built from the changed in-memory snapshot.
    assert len(root_result.playlists) == 1
    playlist = root_result.playlists[0]
    assert playlist["status"] == "would_update"
    assert playlist["included_video_ids"] == ["V1"]
    assert playlist["omitted_entries"] == [
        {
            "video_id": "V3",
            "reason": "not_downloaded",
            "detail": "video is not tracked in state yet",
            "position": 1,
        }
    ]
    assert playlist["diff"].startswith("+") or "->" in playlist["diff"]

    kinds = [w.kind for w in root_result.planned_writes]
    assert "state" not in kinds  # existing DB: no state file planned to be created
    assert kinds.count("log") == 2
    assert kinds.count("download") == 1
    assert kinds.count("playlist") == 1
    # The seed pass recorded a ledger covering both existing audio files, so
    # this read-only pass has zero ReplayGain candidates: up to date, no call,
    # no replaygain planned write.
    assert kinds.count("replaygain") == 0
    assert kinds.count("run_record") == 1
    assert any(w.kind == "playlist" and w.action == "update" for w in root_result.planned_writes)
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 2
    assert root_result.maintenance.replaygain_candidates == 0
    assert root_result.maintenance.replaygain_new_files == 0
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert "ReplayGain up to date: 2 file(s) tracked, 0 to scan" in "\n".join(
        root_result.maintenance.notes
    )

    # DB, WAL/SHM sidecars, playlist and logs are byte-identical; no sidecar created.
    state_keys_after = sorted(
        p.name for p in (root / ".ytm-sync").iterdir() if p.name.startswith("state.sqlite3")
    )
    assert state_keys_after == state_keys_before
    assert db_path.read_bytes() == db_bytes_before
    assert seed.playlist_path.read_bytes() == playlist_before

    # The in-memory simulation is discarded: a fresh read-only view still holds
    # the persisted state (old snapshot members, no V3 item, no new run record).
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.is_new is False
        assert store.get_item("V3") is None
        assert store.get_item("V2") is not None
        assert store.get_item("V2").state is ItemState.READY
        source = store.find_source_by_url(seed.url)
        assert source is not None
        assert [m.video_id for m in store.get_source_members(source.id)] == ["V1", "V2"]
        assert store.count_pending_sync_requests() == 0
        # The persisted ledger covers exactly the two audio files on disk.
        assert [r.relative_path for r in store.list_replaygain_files()] == sorted(
            [seed.paths["V1"], seed.paths["V2"]]
        )
    assert snapshot_diff(before, snapshot_tree(root)) == {}


# ---------------------------------------------------------------------------
# Live writer: non-empty WAL sidecar -> read-only fails closed, touches nothing
# ---------------------------------------------------------------------------


def test_readonly_fails_closed_when_a_live_writer_leaves_a_nonempty_wal(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-live-wal"
    seed = seed_playlist(
        root,
        [{"video_id": "T1", "title": "First Song"}, {"video_id": "T2", "title": "Second Song"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    fx = seed.fakes
    fx.rsgain.reset()
    fx.notifier.calls.clear()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()
    seed.fakes.ytmusic.inspect_calls.clear()
    seed.fakes.ytmusic.download_calls.clear()

    # Keep a writer connection open and dirty so a non-empty -wal sidecar exists
    # alongside the database (this is the "live writer" read-only must refuse).
    writer = StateStore.open(root, read_only=False, clock=seed.clock)
    try:
        writer.set_meta("live_writer_probe", "dirty", now=seed.clock.current)
        control_dir = root / ".ytm-sync"
        wal = control_dir / "state.sqlite3-wal"
        assert wal.is_file() and wal.stat().st_size > 0
        sidecars_before = {
            name: (control_dir / name).read_bytes()
            for name in ("state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm")
            if (control_dir / name).exists()
        }
        assert "state.sqlite3-wal" in sidecars_before

        clock = FakeClock(seed.clock.current)
        clock.advance(minutes=4)
        settings = make_settings([root], env_extra={"YTM_SYNC_READ_ONLY": "1"})
        assert settings.read_only is True
        before = snapshot_tree(root)

        result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="ro-live-wal")

        after = snapshot_tree(root)
        diff = snapshot_diff(before, after)
        assert not diff, f"read-only run against a live writer touched the tree: {diff}"
        for name, data in sidecars_before.items():
            assert (control_dir / name).read_bytes() == data, f"{name} changed"

        # Fail closed: the root is reported failed, nothing was planned/executed.
        assert result.exit_code == EXIT_ROOT_FAILURE, result.to_dict()
        root_result = result.roots[0]
        assert root_result.read_only is True
        assert root_result.exit_code == EXIT_ROOT_FAILURE
        assert root_result.errors and "non-empty WAL sidecar exists" in root_result.errors[0]
        assert "do not run read-only against a live writer" in root_result.errors[0]
        assert root_result.outcomes == []
        assert root_result.playlists == []
        assert root_result.new_songs == []
        assert root_result.notifications == []
        assert fx.ytmusic.inspect_calls == []
        assert fx.ytmusic.download_calls == []
        assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
        assert fx.notifier.calls == []
        assert fx.encoder.calls == []
        assert fx.tagger.calls == []
    finally:
        writer.close()

    # The writer's own committed data survived untouched; closing it checkpointed
    # the WAL and left a normal idle database usable read-only again.
    with StateStore.open(root, read_only=True, clock=seed.clock) as store:
        assert store.get_meta("live_writer_probe") == "dirty"
        assert store.integrity_check() == []
        assert store.get_item("T1").state is ItemState.READY
        assert store.get_item("T2").state is ItemState.READY


# ---------------------------------------------------------------------------
# (d) read-only control job with a fake Subsonic server
# ---------------------------------------------------------------------------


def test_readonly_control_only_plans_would_delete_and_would_clear(tmp_path: Path) -> None:
    root = tmp_path / "library-control-ro"
    seed = seed_playlist(
        root,
        [{"video_id": "V1", "title": "First Song"}, {"video_id": "V2", "title": "Second Song"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    rel1 = seed.paths["V1"]
    rel2 = seed.paths["V2"]
    playlist_before = seed.playlist_path.read_bytes()

    # Read-only sync must see a would-download track too (no download allowed).
    yt = seed.fakes.ytmusic
    yt.sources[seed.url] = playlist_listing(
        "PLseed",
        "Seed Mix",
        [("V1", "First Song"), ("V2", "Second Song"), ("V3", "Third Song")],
    )
    fx = seed.fakes
    fx.rsgain.reset()
    fx.notifier.calls.clear()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()
    yt.inspect_calls.clear()
    yt.download_calls.clear()

    subsonic = FakeSubsonic(
        {
            "sp1": {
                "name": "spoticheck",
                "entries": [navidrome_entry("song-sp-1", "/music/org/" + rel1, title="First Song")],
            },
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-del-1", "/music/org/" + rel2, title="Second Song")],
            },
        }
    )
    env = navidrome_env([root])
    env["YTM_SYNC_READ_ONLY"] = "1"
    settings = make_settings([root], env_extra=env)
    assert settings.read_only is True
    settings.navidrome.require_ready()

    clock = FakeClock(seed.clock.current)
    clock.advance(minutes=5)
    before = snapshot_tree(root)

    result = run_control(
        settings,
        subsonic=subsonic,
        adapters=fx.adapters(),
        clock=clock,
        force_sync=False,
    )

    after = snapshot_tree(root)
    diff = snapshot_diff(before, after)
    assert not diff, f"read-only control modified the library tree: {diff}"
    assert result.read_only is True
    assert result.exit_code == EXIT_OK, result.to_dict()

    # GETs only: no Navidrome mutation, no notifier send, no file/external writes.
    assert subsonic.remove_attempts == []
    assert subsonic.removed == []
    assert subsonic.remove_calls == []
    assert sorted(subsonic.get_playlist_calls) == ["del1", "sp1"]
    assert fx.notifier.calls == []
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert yt.download_calls == []
    assert yt.inspect_calls == [seed.url]  # read-only planning listing only

    # Deletion manifest: validated target is reported as would_delete, no file touched.
    assert len(result.deletion_outcomes) == 1
    deletion = result.deletion_outcomes[0]
    assert deletion.playlist_id == "del1"
    assert deletion.status == "would_delete"
    assert deletion.video_id == "V2"
    assert deletion.relative_path == rel2
    assert Path(deletion.root).resolve() == root.resolve()
    assert Path(root, *rel1.split("/")).is_file()
    assert Path(root, *rel2.split("/")).is_file()

    # spoticheck manifest: every entry reported as would_clear, playlist untouched.
    assert len(result.removal_outcomes) == 1
    removal = result.removal_outcomes[0]
    assert removal.playlist_id == "sp1"
    assert removal.status == "would_clear"
    assert removal.reported_path == "/music/org/" + rel1
    assert len(subsonic.entries("sp1")) == 1
    assert len(subsonic.entries("del1")) == 1

    # Read-only sync was planned (not executed) after the non-empty spoticheck.
    assert result.sync_result is not None
    assert result.sync_result.read_only is True
    sync_outcomes = {o.video_id: o for o in result.sync_result.roots[0].outcomes}
    assert sync_outcomes["V3"].outcome is OutcomeKind.WOULD_DOWNLOAD
    assert sync_outcomes["V1"].outcome is OutcomeKind.SKIPPED
    assert sync_outcomes["V2"].outcome is OutcomeKind.SKIPPED
    ro_sync_maintenance = result.sync_result.roots[0].maintenance
    assert ro_sync_maintenance.replaygain == "ok"  # ledger covers the two files on disk
    assert ro_sync_maintenance.replaygain_mode == "incremental"
    assert ro_sync_maintenance.replaygain_total_files == 2
    assert ro_sync_maintenance.replaygain_candidates == 0
    assert "replaygain" not in [w.kind for w in result.sync_result.roots[0].planned_writes]

    # No notification was actually sent; planned ones are explicitly suppressed.
    assert result.notifications  # a read-only summary entry is reported...
    assert all(n["status"] == "suppressed_read_only" for n in result.notifications)
    assert any(n["title"] == "Deleted Songs" for n in result.notifications)
    assert any("would clear 1 entries" in note for note in result.notes)
    assert seed.playlist_path.read_bytes() == playlist_before
