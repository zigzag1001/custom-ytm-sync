"""End-to-end Navidrome control tests against a stateful fake Subsonic client.

The fake returns real-Navidrome-shaped playlist entries (``id`` song id +
``path``, no ``playlistEntryId``) and mutates its in-memory playlists on
``remove_entry`` exactly like ``updatePlaylist`` with ``songIndexToRemove``
would.  Sync work is driven through the real ``run_control`` -> ``run_sync``
path with fake external adapters.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import (
    FakeClock,
    FakeNotifier,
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
    seed_playlist,
    sha256_file,
    snapshot_tree,
)

import ytm_sync.services.controls as controls_module
from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.locking import RootJobLock
from ytm_sync.adapters.state import StateStore
from ytm_sync.adapters.ytmusic import TrackDownloadError
from ytm_sync.exit_codes import (
    EXIT_CONTROL_FAILURE,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
)
from ytm_sync.models import FailureCategory, ItemState, OutcomeKind, WorkKind, WorkStatus
from ytm_sync.services.controls import run_control

DEL_PLAYLIST_ID = "del1"
SPOT_PLAYLIST_ID = "sp1"


def control_settings(root: Path, *, extra: dict[str, str] | None = None):
    env = navidrome_env([root])
    if extra:
        env.update(extra)
    return make_settings([root], env_extra=env)


def expected_playlist(title: str, tracks: list[tuple[str, str, int]]) -> str:
    lines = ["#EXTM3U", f"#PLAYLIST:{title}", ""]
    for rel, display, seconds in tracks:
        lines.append(f"#EXTINF:{seconds},{display}")
        lines.append(f"../{rel}")
        lines.append("")
    return "\n".join(lines)


def remote(rel: str) -> str:
    return "/music/org/" + rel


# ===========================================================================
# spoticheck / --forcesync
# ===========================================================================


def test_spoticheck_triggers_one_sync_and_clears_only_original_identities_after_success(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-spoticheck"
    seed = seed_playlist(
        root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock()
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    path_a = seed.paths["A"]
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock

    # A new track is added to the subscribed playlist; the triggered pass must
    # fetch it once.  Playlist snapshot order: A then N1.
    yt.infos["N1"] = make_info("N1", "New One", artist="Artist A", album="Album A")
    yt.sources[seed.url] = playlist_listing(
        "PLseed", "Seed Mix", [("A", "Track A"), ("N1", "New One")]
    )
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()

    # Real Navidrome shape: song id + path only, with a duplicate song id (and
    # no playlistEntryId anywhere).
    spot_entries = [
        navidrome_entry("S-A", remote(path_a), title="Track A"),
        navidrome_entry("S-B", remote("Artist A/Album A/Artist A - Track B.opus"), title="Track B"),
        navidrome_entry("S-A", remote(path_a), title="Track A"),
    ]
    subsonic = FakeSubsonic({SPOT_PLAYLIST_ID: {"name": "spoticheck", "entries": spot_entries}})

    during_download: dict[str, object] = {}

    def on_download(video_id, url, staging, ytmusic):
        # Simulate another entry being prepended to spoticheck while sync runs.
        # Clearing must happen only after the pass succeeds, and must target the
        # original entries by identity (not by fixed index).
        subsonic.playlists[SPOT_PLAYLIST_ID]["entries"].insert(
            0, navidrome_entry("S-CONCURRENT", "/music/org/concurrent.opus", title="Concurrent")
        )
        during_download["video_id"] = video_id
        during_download["entries"] = [e["id"] for e in subsonic.entries(SPOT_PLAYLIST_ID)]
        during_download["removed_so_far"] = list(subsonic.removed)

    yt.download_callback = on_download
    clock.advance(minutes=2)
    settings = control_settings(root)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    # ---- exactly one sync execution ------------------------------------------
    assert result.exit_code == EXIT_OK, result.to_dict()
    assert result.sync_result is not None
    assert result.sync_result.exit_code == EXIT_OK
    assert len(result.sync_result.roots) == 1
    assert result.sync_result.roots[0].errors == []
    assert yt.inspect_calls == [seed.url]  # one listing = one pass
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    assert yt.attempts == {"N1": 1}
    sync_outcomes = {o.video_id: o for o in result.sync_result.roots[0].outcomes}
    assert sync_outcomes["A"].outcome is OutcomeKind.SKIPPED
    assert sync_outcomes["N1"].outcome is OutcomeKind.SAVED
    assert result.sync_result.roots[0].new_songs == ["Artist A – New One"]
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]

    # ---- entries were still present while the sync pass was running ----------
    assert during_download == {
        "video_id": "N1",
        "entries": ["S-CONCURRENT", "S-A", "S-B", "S-A"],
        "removed_so_far": [],
    }

    # ---- cleared by identity, not by index zero; concurrent entry survives ---
    assert subsonic.entries(SPOT_PLAYLIST_ID) == [
        navidrome_entry("S-CONCURRENT", "/music/org/concurrent.opus", title="Concurrent")
    ]
    assert [r["id"] for r in subsonic.removed] == ["S-A", "S-B", "S-A"]
    assert subsonic.remove_calls == [
        (SPOT_PLAYLIST_ID, 3),
        (SPOT_PLAYLIST_ID, 2),
        (SPOT_PLAYLIST_ID, 1),
    ]
    assert [o.status for o in result.removal_outcomes] == ["removed", "removed", "removed"]
    assert [o.reported_path for o in result.removal_outcomes] == [
        remote(path_a),
        remote("Artist A/Album A/Artist A - Track B.opus"),
        remote(path_a),
    ]
    assert any(
        "cleared 3 entries from spoticheck playlist 'sp1' after sync completed" in note
        for note in result.notes
    )

    # ---- coalesced trigger consumed, state and playlist updated --------------
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        work = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
        assert work is not None
        assert work.status is WorkStatus.DONE
        assert work.attempts == 1
        assert work.run_id == result.run_id
        assert store.count_pending_sync_requests() == 0
        assert store.get_item("A").state is ItemState.READY
        assert store.get_item("N1").state is ItemState.READY
        local_n1 = store.get_local_file("N1")
        assert local_n1 is not None
        assert local_n1.relative_path == "Artist A/Album A/Artist A - New One.opus"
    assert (root / "playlists" / "Seed Mix.m3u8").read_text(encoding="utf-8") == expected_playlist(
        "Seed Mix",
        [
            (path_a, "Artist A - Track A", 120),
            ("Artist A/Album A/Artist A - New One.opus", "Artist A - New One", 120),
        ],
    )
    # No deletion outcomes/manifest -> no deletion report.
    assert result.deletion_outcomes == []
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]


def test_spoticheck_partial_sync_failure_leaves_entries_and_exits_nonzero(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-spot-fail"
    seed = seed_playlist(root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    path_a = seed.paths["A"]

    # A new entry fails transiently twice -> the triggered sync exits partial.
    yt.infos["FLAKY"] = make_info("FLAKY", "Flaky New", artist="Artist A", album="Album A")
    yt.sources[seed.url] = playlist_listing(
        "PLseed", "Seed Mix", [("A", "Track A"), ("FLAKY", "Flaky New")]
    )
    diag = "HTTP Error 503: Service Unavailable"
    yt.download_behaviors["FLAKY"] = [
        TrackDownloadError(FailureCategory.TRANSIENT, "server_error", diag),
        TrackDownloadError(FailureCategory.TRANSIENT, "server_error", diag),
    ]
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.sleeps.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()

    spot_entries = [
        navidrome_entry("S-A", remote(path_a), title="Track A"),
        navidrome_entry("S-B", remote("Artist A/Album A/Artist A - Track B.opus"), title="Track B"),
    ]
    subsonic = FakeSubsonic({SPOT_PLAYLIST_ID: {"name": "spoticheck", "entries": spot_entries}})
    clock.advance(minutes=2)
    settings = control_settings(root)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert result.exit_code == EXIT_PARTIAL_FAILURE, result.to_dict()
    assert result.sync_result is not None
    assert result.sync_result.exit_code == EXIT_PARTIAL_FAILURE
    assert result.sync_result.roots[0].exit_code == EXIT_PARTIAL_FAILURE
    assert [c["video_id"] for c in yt.download_calls] == ["FLAKY", "FLAKY"]
    assert fx.sleeps == [30.0]

    # Entries untouched: nothing was removed or attempted.
    assert subsonic.remove_attempts == []
    assert subsonic.removed == []
    assert subsonic.remove_calls == []
    assert subsonic.entry_keys(SPOT_PLAYLIST_ID) == [
        ("S-A", remote(path_a)),
        ("S-B", remote("Artist A/Album A/Artist A - Track B.opus")),
    ]
    assert result.removal_outcomes == []
    assert any(
        "spoticheck entries left in place because the triggered sync did not complete successfully"
        in note
        for note in result.notes
    )
    # No track was saved, so no download digest was sent; no deletion report.
    assert fx.notifier.calls == []

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("A").state is ItemState.READY
        flaky = store.get_item("FLAKY")
        assert flaky.state is ItemState.RETRYABLE_FAILURE
        assert flaky.attempt_count == 2
        assert store.get_local_file("FLAKY") is None
        assert store.get_local_file("A").relative_path == path_a


def test_spoticheck_with_missing_root_fails_without_running_sync_or_clearing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-spot-missing-root"
    seed = seed_playlist(root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    path_a = seed.paths["A"]
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()

    subsonic = FakeSubsonic(
        {
            SPOT_PLAYLIST_ID: {
                "name": "spoticheck",
                "entries": [navidrome_entry("S-A", remote(path_a), title="Track A")],
            }
        }
    )
    missing_root = tmp_path / "missing-root"
    env = navidrome_env([root])
    settings = make_settings([root, missing_root], env_extra=env)
    before_missing_exists = missing_root.exists()
    clock.advance(minutes=2)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert result.exit_code == EXIT_CONTROL_FAILURE, result.to_dict()
    assert result.sync_result is None  # no sync was started at all
    assert yt.inspect_calls == []
    assert yt.download_calls == []
    assert subsonic.remove_attempts == []
    assert subsonic.remove_calls == []
    assert subsonic.entry_keys(SPOT_PLAYLIST_ID) == [("S-A", remote(path_a))]
    assert any("configured root(s) are unavailable" in err for err in result.errors)
    assert any("no sync was started" in note for note in result.notes)
    assert fx.notifier.calls == []
    assert missing_root.exists() == before_missing_exists is False


def test_forcesync_with_spoticheck_coalesces_to_a_single_execution(tmp_path: Path) -> None:
    root = tmp_path / "library-force-with-spot"
    seed = seed_playlist(root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    path_a = seed.paths["A"]

    yt.infos["N1"] = make_info("N1", "New One", artist="Artist A", album="Album A")
    yt.sources[seed.url] = playlist_listing(
        "PLseed", "Seed Mix", [("A", "Track A"), ("N1", "New One")]
    )
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()

    subsonic = FakeSubsonic(
        {
            SPOT_PLAYLIST_ID: {
                "name": "spoticheck",
                "entries": [navidrome_entry("S-A", remote(path_a), title="Track A")],
            }
        }
    )
    clock.advance(minutes=2)
    settings = control_settings(root)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=True
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    # One spoticheck trigger + --forcesync must coalesce into ONE pass.
    assert yt.inspect_calls == [seed.url]
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    assert yt.attempts == {"N1": 1}
    assert result.sync_result is not None
    assert len(result.sync_result.roots) == 1
    assert result.sync_result.roots[0].new_songs == ["Artist A – New One"]
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]

    # Trigger entries were cleared after the single successful pass.
    assert subsonic.entries(SPOT_PLAYLIST_ID) == []
    assert [r["id"] for r in subsonic.removed] == ["S-A"]
    assert [o.status for o in result.removal_outcomes] == ["removed"]
    with StateStore.open(root, read_only=True, clock=clock) as store:
        work = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
        assert work is not None
        assert work.status is WorkStatus.DONE
        assert work.attempts == 1
        assert work.run_id == result.run_id
        assert store.count_pending_sync_requests() == 0


def test_forcesync_alone_runs_exactly_one_pass_without_touching_spoticheck(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-force-alone"
    seed = seed_playlist(root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock

    yt.infos["N1"] = make_info("N1", "New One", artist="Artist A", album="Album A")
    yt.sources[seed.url] = playlist_listing(
        "PLseed", "Seed Mix", [("A", "Track A"), ("N1", "New One")]
    )
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()

    subsonic = FakeSubsonic({SPOT_PLAYLIST_ID: {"name": "spoticheck", "entries": []}})
    clock.advance(minutes=2)
    settings = control_settings(root)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=True
    )

    assert result.exit_code == EXIT_OK, result.to_dict()
    assert yt.inspect_calls == [seed.url]
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    assert result.sync_result is not None
    assert result.sync_result.roots[0].new_songs == ["Artist A – New One"]
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]

    # Empty spoticheck: no entries, no clearing calls, no removal outcomes.
    assert subsonic.remove_attempts == []
    assert subsonic.removed == []
    assert subsonic.entries(SPOT_PLAYLIST_ID) == []
    assert result.removal_outcomes == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        work = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
        assert work is not None
        assert work.status is WorkStatus.DONE
        assert work.attempts == 1
        assert work.run_id == result.run_id
        assert store.count_pending_sync_requests() == 0


def test_sync_already_holding_root_lock_skips_worker_and_next_run_processes_trigger(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-locked"
    seed = seed_playlist(root, [{"video_id": "A", "title": "Track A"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    path_a = seed.paths["A"]

    yt.infos["N1"] = make_info("N1", "New One", artist="Artist A", album="Album A")
    yt.sources[seed.url] = playlist_listing(
        "PLseed", "Seed Mix", [("A", "Track A"), ("N1", "New One")]
    )
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()
    fx.sleeps.clear()

    spot_entries = [
        navidrome_entry("S-A", remote(path_a), title="Track A"),
        navidrome_entry("S-B", remote("Artist A/Album A/Artist A - Track B.opus"), title="Track B"),
    ]
    subsonic = FakeSubsonic({SPOT_PLAYLIST_ID: {"name": "spoticheck", "entries": spot_entries}})
    clock.advance(minutes=2)
    settings = control_settings(root)

    # Another sync worker holds the per-root job lock.
    held = RootJobLock(settings.roots[0])
    assert held.acquire() is True
    try:
        first = run_control(
            settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
        )
    finally:
        held.release()

    # The worker skipped: no duplicate sync, no downloads, entries left in place.
    assert first.exit_code == EXIT_CONTROL_FAILURE, first.to_dict()
    assert first.sync_result is not None
    skipped_root = first.sync_result.roots[0]
    assert "another sync or control job is running" in skipped_root.skipped_reason
    assert skipped_root.exit_code == EXIT_OK
    assert first.sync_result.exit_code == EXIT_OK
    assert yt.inspect_calls == []
    assert yt.download_calls == []
    assert yt.attempts == {}
    assert subsonic.remove_attempts == []
    assert subsonic.removed == []
    assert subsonic.entry_keys(SPOT_PLAYLIST_ID) == [
        ("S-A", remote(path_a)),
        ("S-B", remote("Artist A/Album A/Artist A - Track B.opus")),
    ]
    assert first.removal_outcomes == []
    assert fx.notifier.calls == []
    assert any(
        "spoticheck entries left in place because the triggered sync did not complete successfully"
        in note
        for note in first.notes
    )
    # The trigger request stays pending for the next run.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        work = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
        assert work is not None
        assert work.status is WorkStatus.PENDING
        assert work.attempts == 0
        assert work.run_id is None
        assert store.count_pending_sync_requests() == 1

    # With the lock free, the next control run executes exactly one pass and clears.
    clock.advance(minutes=1)
    second = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.sync_result is not None
    assert second.sync_result.exit_code == EXIT_OK
    assert yt.inspect_calls == [seed.url]
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    assert yt.attempts == {"N1": 1}
    assert second.sync_result.roots[0].new_songs == ["Artist A – New One"]
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]
    assert subsonic.entry_keys(SPOT_PLAYLIST_ID) == []
    assert [r["id"] for r in subsonic.removed] == ["S-B", "S-A"]
    assert [o.status for o in second.removal_outcomes] == ["removed", "removed"]
    with StateStore.open(root, read_only=True, clock=clock) as store:
        work = store.get_pending_work(WorkKind.SYNC_REQUEST, "sync")
        assert work is not None
        assert work.status is WorkStatus.DONE
        assert work.attempts == 1
        assert work.run_id == second.run_id
        assert store.count_pending_sync_requests() == 0


# ===========================================================================
# del: identity-correct deletion, safety, quarantine, tombstones, reporting
# ===========================================================================


def test_del_identity_duplicates_missing_unsafe_and_api_failure_semantics(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-del"
    seed = seed_playlist(
        root,
        [
            {"video_id": "D1", "title": "Track D1"},
            {"video_id": "D2", "title": "Track D2"},
            {"video_id": "D3", "title": "Track D3"},
            {"video_id": "D4", "title": "Track D4"},
        ],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    rels = seed.paths
    rel_d1, rel_d2, rel_d3, rel_d4 = rels["D1"], rels["D2"], rels["D3"], rels["D4"]
    for rel in (rel_d1, rel_d3, rel_d4):
        assert (root / rel).is_file()

    # Snapshot the bytes/facts of the files involved before anything happens.
    bytes_d1 = (root / rel_d1).read_bytes()
    bytes_d4 = (root / rel_d4).read_bytes()
    fp_d3_before = file_fingerprint(root / rel_d3)

    # D2's local file is missing (state still READY).  The other three exist.
    (root / rel_d2).unlink()
    assert not (root / rel_d2).exists()

    # Clear calls from seeding.
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()

    # Real-Navidrome-shaped entries: duplicate song id for D1 (two occurrences),
    # a missing local file, an API-failing song (D3), and two unsafe entries.
    del_entries = [
        navidrome_entry("song-d1", remote(rel_d1), title="Track D1"),
        navidrome_entry("song-d2", remote(rel_d2), title="Track D2"),
        navidrome_entry("song-d3", remote(rel_d3), title="Track D3"),
        navidrome_entry("song-d1", remote(rel_d1), title="Track D1"),
        navidrome_entry("song-d4", remote(rel_d4), title="Track D4"),
        navidrome_entry("song-outside", "/other-library/evil.opus", title="Outside"),
        navidrome_entry("song-traversal", "/music/org/../../evil.opus", title="Traversal"),
    ]
    subsonic = FakeSubsonic({DEL_PLAYLIST_ID: {"name": "del", "entries": del_entries}})
    subsonic.fail_remove_ids = {"song-d3"}

    clock.advance(minutes=5)
    settings = control_settings(root)

    result = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    # ---- nonzero exit for failed deletions; no sync triggered -----------------
    assert result.exit_code == EXIT_CONTROL_FAILURE, result.to_dict()
    assert result.sync_result is None
    assert yt.inspect_calls == []
    assert yt.download_calls == []
    assert fx.rsgain.invocation_count == 0
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []

    # ---- fake Navidrome: exact surviving vs removed entries -------------------
    assert subsonic.entry_keys(DEL_PLAYLIST_ID) == [
        ("song-d2", remote(rel_d2)),
        ("song-d3", remote(rel_d3)),  # API removal failed -> the entry stays
        ("song-outside", "/other-library/evil.opus"),
        ("song-traversal", "/music/org/../../evil.opus"),
    ]
    # Removed by identity: D4 (idx 4), D1's second occurrence (idx 3), D1's first
    # occurrence (idx 0).  D3's removal raised and removed nothing; unsafe/missing
    # entries were never targeted.
    assert [r["id"] for r in subsonic.removed] == ["song-d4", "song-d1", "song-d1"]
    assert [r["path"] for r in subsonic.removed] == [
        remote(rel_d4),
        remote(rel_d1),
        remote(rel_d1),
    ]
    assert subsonic.remove_calls == [
        (DEL_PLAYLIST_ID, 4),
        (DEL_PLAYLIST_ID, 3),
        (DEL_PLAYLIST_ID, 0),
    ]
    assert subsonic.remove_attempts == [
        {"playlist_id": DEL_PLAYLIST_ID, "index": 4},
        {"playlist_id": DEL_PLAYLIST_ID, "index": 3},
        {"playlist_id": DEL_PLAYLIST_ID, "index": 2},
        {"playlist_id": DEL_PLAYLIST_ID, "index": 0},
    ]

    # ---- deletion outcomes: exact deleted / already-missing / failed sets ----
    deleted = [o for o in result.deletion_outcomes if o.status == "deleted"]
    already_missing = [o for o in result.deletion_outcomes if o.status == "already_missing"]
    failed = [o for o in result.deletion_outcomes if o.status == "failed"]
    assert len(deleted) == 2
    assert len(already_missing) == 1
    assert len(failed) == 4
    assert result.deleted_count == 2
    assert result.failed_deletion_count == 4
    assert len(result.deletion_outcomes) == 7

    quarantined = [o for o in deleted if o.quarantine_path]
    assert {o.video_id for o in quarantined} == {"D1", "D4"}
    assert {o.relative_path for o in quarantined} == {rel_d1, rel_d4}
    for outcome in quarantined:
        assert outcome.already_missing is False
        assert Path(outcome.root).resolve() == root.resolve()
        qpath = Path(outcome.quarantine_path)
        assert qpath.is_file()
        assert qpath.is_relative_to((root / ".ytm-sync" / "trash").resolve()) or str(qpath).startswith(
            str(root / ".ytm-sync" / "trash")
        )
        expected_bytes = bytes_d1 if outcome.video_id == "D1" else bytes_d4
        assert qpath.read_bytes() == expected_bytes
    # The duplicate D1 entry was already gone by the time the first occurrence
    # was processed: it is reported as its own "already_missing" status (the
    # server entry was removed, nothing left to quarantine), not re-quarantined.
    assert len(already_missing) == 1
    assert already_missing[0].already_missing is True
    assert already_missing[0].video_id == "D1"
    assert already_missing[0].relative_path == rel_d1
    assert already_missing[0].quarantine_path == ""
    assert already_missing[0].error == ""

    failed_by_path = {o.reported_path: o for o in failed}
    assert set(failed_by_path) == {
        remote(rel_d2),
        "/other-library/evil.opus",
        "/music/org/../../evil.opus",
        remote(rel_d3),
    }
    missing_outcome = failed_by_path[remote(rel_d2)]
    assert missing_outcome.relative_path == rel_d2
    assert "does not exist" in missing_outcome.error
    assert "path mapping rejected" in failed_by_path["/other-library/evil.opus"].error
    assert "path mapping rejected" in failed_by_path["/music/org/../../evil.opus"].error
    d3_outcome = failed_by_path[remote(rel_d3)]
    assert d3_outcome.video_id == "D3"
    assert d3_outcome.relative_path == rel_d3
    assert "Navidrome playlist removal failed" in d3_outcome.error
    assert "simulated updatePlaylist failure for song song-d3" in d3_outcome.error

    # ---- local files: right ones quarantined, everything else untouched ------
    assert not (root / rel_d1).exists()
    assert not (root / rel_d4).exists()
    assert not (root / rel_d2).exists()  # was already missing, never touched
    assert (root / rel_d3).is_file()
    assert file_fingerprint(root / rel_d3) == fp_d3_before
    trash_dir = root / ".ytm-sync" / "trash"
    trash_names = sorted(p.name for p in trash_dir.iterdir() if p.is_file())
    assert len(trash_names) == 2
    assert any(name.endswith(Path(rel_d1).name) for name in trash_names)
    assert any(name.endswith(Path(rel_d4).name) for name in trash_names)
    assert not (root / "evil.opus").exists()

    # ---- state: tombstones + pending cleanup retry for D3 only ---------------
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert {t.video_id for t in store.list_tombstones()} == {"D1", "D4"}
        for vid, rel in (("D1", rel_d1), ("D4", rel_d4)):
            item = store.get_item(vid)
            assert item.state is ItemState.TOMBSTONED
            tombstone = store.get_tombstone(vid)
            assert tombstone is not None
            assert tombstone.relative_path == rel
            assert tombstone.reason == "navidrome_delete"
            assert store.get_local_file(vid) is None
        d3_item = store.get_item("D3")
        assert d3_item.state is ItemState.READY
        assert store.get_tombstone("D3") is None
        d3_local = store.get_local_file("D3")
        assert d3_local is not None
        assert d3_local.relative_path == rel_d3
        # D2: missing file but not deleted -> no tombstone, frozen local row kept.
        assert store.get_item("D2").state is ItemState.READY
        assert store.get_tombstone("D2") is None
        d2_local = store.get_local_file("D2")
        assert d2_local is not None
        assert d2_local.relative_path == rel_d2
        # Only the API-failed entry remains as pending cleanup, with its error.
        pending = store.list_pending_work(kind=WorkKind.DELETE)
        assert len(pending) == 1
        work = pending[0]
        # The API removal raised: the intent stays pending for a fresh retry.
        assert work.status is WorkStatus.PENDING
        assert work.attempts == 1
        assert work.last_error is not None and "Navidrome playlist removal failed" in work.last_error
        assert work.payload["video_id"] == "D3"
        assert work.payload["relative_path"] == rel_d3
        assert work.payload["root"] == str(root.resolve())
        # Both D1 occurrences' pending rows were consumed.
        assert all(
            "song-d1" not in work.dedupe_key
            for work in store.list_pending_work(kind=WorkKind.DELETE)
        )

    # ---- playlist export omits tombstones and missing files, keeps D3 --------
    assert len(result.playlist_results) == 1
    playlist_report = result.playlist_results[0]
    assert playlist_report["status"] == "updated"
    assert playlist_report["included_video_ids"] == ["D3"]
    assert playlist_report["included"] == 1
    assert playlist_report["omitted"] == 3
    assert [(e["video_id"], e["reason"]) for e in playlist_report["omitted_entries"]] == [
        ("D1", "tombstoned"),
        ("D2", "file_missing"),
        ("D4", "tombstoned"),
    ]
    assert seed.playlist_path.read_text(encoding="utf-8") == expected_playlist(
        "Seed Mix", [(rel_d3, "Artist A - Track D3", 120)]
    )

    # ---- ntfy "Deleted Songs" report: count, deleted paths, failures ----------
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs"]
    note = fx.notifier.calls[0]
    assert note["body"].startswith(
        f"Deleted 2 songs\n - {rel_d4}\n - {rel_d1}\nFailed to delete 4 songs:\n"
    )
    assert f" - {rel_d2}: " in note["body"]
    assert " - /other-library/evil.opus: " in note["body"]
    assert " - /music/org/../../evil.opus: " in note["body"]
    assert f" - {rel_d3}: " in note["body"]
    assert "Navidrome playlist removal failed" in note["body"]
    assert len(fx.notifier.calls) == 1
    assert len(result.notifications) == 1
    assert result.notifications[0]["title"] == "Deleted Songs"
    assert result.notifications[0]["status"] == "sent"


def test_quarantine_failure_after_api_ack_tombstones_then_next_control_retries_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "library-quarantine"
    seed = seed_playlist(root, [{"video_id": "Q1", "title": "Track Q1"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    rel_q1 = seed.paths["Q1"]
    original_bytes = (root / rel_q1).read_bytes()
    assert fake_audio_info(root / rel_q1).youtube_id == "Q1"

    yt.inspect_calls.clear()
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()

    subsonic = FakeSubsonic(
        {
            DEL_PLAYLIST_ID: {
                "name": "del",
                "entries": [navidrome_entry("song-q1", remote(rel_q1), title="Track Q1")],
            }
        }
    )
    clock.advance(minutes=3)
    settings = control_settings(root)

    real_gate = controls_module.WriteGate
    gate_calls: list[tuple[str, str]] = []

    class FailingQuarantineGate(WriteGate):
        def quarantine(self, root_arg, relative_path, *, now, token=None):
            gate_calls.append(("quarantine", str(relative_path)))
            raise OSError(f"simulated quarantine failure for {relative_path}")

    monkeypatch.setattr(controls_module, "WriteGate", FailingQuarantineGate)
    try:
        first = run_control(
            settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
        )
    finally:
        monkeypatch.setattr(controls_module, "WriteGate", real_gate)

    # ---- API ack happened, tombstone recorded, quarantine failed -> pending ---
    assert first.exit_code == EXIT_CONTROL_FAILURE, first.to_dict()
    assert subsonic.entries(DEL_PLAYLIST_ID) == []  # server side already removed
    assert [r["id"] for r in subsonic.removed] == ["song-q1"]
    assert subsonic.remove_calls == [(DEL_PLAYLIST_ID, 0)]
    assert gate_calls == [("quarantine", rel_q1)]
    assert len(first.deletion_outcomes) == 1
    outcome = first.deletion_outcomes[0]
    assert outcome.status == "failed"
    assert outcome.video_id == "Q1"
    assert outcome.relative_path == rel_q1
    assert "tombstone recorded, but quarantine failed (will retry)" in outcome.error
    assert "simulated quarantine failure" in outcome.error
    assert first.deleted_count == 0
    assert first.failed_deletion_count == 1

    # The local file was NOT moved/deleted; nothing in trash yet.
    assert (root / rel_q1).is_file()
    assert (root / rel_q1).read_bytes() == original_bytes
    trash_dir = root / ".ytm-sync" / "trash"
    assert not trash_dir.exists() or list(trash_dir.iterdir()) == []

    # Tombstone already durable + pending cleanup intent retained for retry.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("Q1")
        assert item.state is ItemState.TOMBSTONED
        tombstone = store.get_tombstone("Q1")
        assert tombstone is not None
        assert tombstone.relative_path == rel_q1
        assert tombstone.reason == "navidrome_delete"
        assert store.get_local_file("Q1") is None
        pending = store.list_pending_work(kind=WorkKind.DELETE)
        assert len(pending) == 1
        work = pending[0]
        # The API acknowledgement was durably recorded before quarantine failed;
        # the row stays in the "server_removed" cleanup stage for the retry.
        assert work.status is WorkStatus.SERVER_REMOVED
        # attempts counts the acknowledged removal stage + the failed cleanup try.
        assert work.attempts == 2
        assert work.last_error is not None and "simulated quarantine failure" in work.last_error
        assert work.payload["video_id"] == "Q1"
        assert work.payload["relative_path"] == rel_q1
        assert work.payload["root"] == str(root.resolve())

    # Playlist export already omits the tombstoned track even though the file is
    # physically still present, and no new track digest was sent.
    assert len(first.playlist_results) == 1
    assert first.playlist_results[0]["status"] == "updated"
    assert first.playlist_results[0]["included"] == 0
    assert first.playlist_results[0]["omitted"] == 1
    assert [(e["video_id"], e["reason"]) for e in first.playlist_results[0]["omitted_entries"]] == [
        ("Q1", "tombstoned")
    ]
    assert seed.playlist_path.read_text(encoding="utf-8") == "#EXTM3U\n#PLAYLIST:Seed Mix\n"
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs"]
    assert fx.notifier.calls[0]["body"].startswith(
        "Deleted 0 songs\nFailed to delete 1 song:\n"
        f" - {rel_q1}: playlist entry removed and tombstone recorded, but quarantine failed (will retry): simulated quarantine failure"
    )
    assert yt.inspect_calls == []  # no sync triggered by del-only control

    # ======================= next control run retries cleanup ==================
    clock.advance(minutes=1)
    second = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )

    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.errors == []
    # The server entry is already gone: no fresh removal request was needed.
    assert subsonic.remove_calls == [(DEL_PLAYLIST_ID, 0)]
    assert len(subsonic.remove_attempts) == 1
    assert subsonic.entries(DEL_PLAYLIST_ID) == []
    assert yt.inspect_calls == []
    assert yt.download_calls == []

    # Cleanup retried: file moved to quarantine, pending row cleared.
    assert len(second.deletion_outcomes) == 1
    retried = second.deletion_outcomes[0]
    assert retried.status == "deleted"
    assert retried.video_id == "Q1"
    assert retried.relative_path == rel_q1
    assert retried.already_missing is False
    assert retried.quarantine_path and Path(retried.quarantine_path).is_file()
    assert Path(retried.quarantine_path).read_bytes() == original_bytes
    assert not (root / rel_q1).exists()
    trash_files = [p for p in trash_dir.iterdir() if p.is_file()]
    assert len(trash_files) == 1
    assert trash_files[0].name.endswith(Path(rel_q1).name)
    assert trash_files[0].read_bytes() == original_bytes

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("Q1").state is ItemState.TOMBSTONED
        assert store.get_tombstone("Q1") is not None
        assert store.get_local_file("Q1") is None
        assert store.list_pending_work(kind=WorkKind.DELETE) == []

    # Playlist already header-only and unchanged; deletion digest reports the
    # retried deletion now.
    assert len(second.playlist_results) == 1
    assert second.playlist_results[0]["status"] == "unchanged"
    assert second.playlist_results[0]["included"] == 0
    assert second.playlist_results[0]["omitted"] == 1
    assert seed.playlist_path.read_text(encoding="utf-8") == "#EXTM3U\n#PLAYLIST:Seed Mix\n"
    assert len(fx.notifier.calls) == 2
    assert fx.notifier.calls[1]["title"] == "Deleted Songs"
    assert fx.notifier.calls[1]["body"].splitlines()[:2] == [
        "Deleted 1 song",
        f" - {rel_q1}",
    ]
    assert "Failed to delete" not in fx.notifier.calls[1]["body"]
    assert second.notifications[-1]["title"] == "Deleted Songs"
    assert second.notifications[-1]["status"] == "sent"
