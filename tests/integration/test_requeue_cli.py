"""`ytm-sync requeue` CLI tests: explicit state clearing semantics.

* requeue clears a tombstone and cancels pending delete cleanup, so a retained
  tagged file is re-adopted by the next sync instead of being quarantined by a
  later control run;
* requeue refuses READY items (they have an authoritative local file), reports
  unknown ids without inventing state, and exits partial-failure when any id
  could not be requeued;
* requeue in read-only mode is refused with the dedicated exit code and touches
  nothing.
"""

from __future__ import annotations

from pathlib import Path

from fakes import (
    FakeClock,
    FakeSubsonic,
    fake_audio_info,
    file_fingerprint,
    make_settings,
    navidrome_entry,
    navidrome_env,
    run_cli,
    seed_playlist,
    snapshot_diff,
    snapshot_tree,
)

import ytm_sync.services.controls as controls_module
from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.state import StateStore
from ytm_sync.exit_codes import (
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_READ_ONLY_REFUSED,
)
from ytm_sync.models import ItemState, WorkKind, WorkStatus
from ytm_sync.services.controls import run_control
from ytm_sync.services.sync import run_sync


def _remote(rel: str) -> str:
    return "/music/org/" + rel


def test_cli_requeue_clears_tombstone_cancels_pending_cleanup_and_sync_readopts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-requeue"
    seed = seed_playlist(root, [{"video_id": "Q1", "title": "Track Q1"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    fx = seed.fakes
    yt = fx.ytmusic
    clock = seed.clock
    rel = seed.paths["Q1"]
    original_bytes = (root / rel).read_bytes()
    original_fingerprint = file_fingerprint(root / rel)
    assert fake_audio_info(root / rel).youtube_id == "Q1"

    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    fx.notifier.calls.clear()
    fx.rsgain.calls.clear()

    subsonic = FakeSubsonic(
        {
            "del1": {
                "name": "del",
                "entries": [navidrome_entry("song-q1", _remote(rel), title="Track Q1")],
            }
        }
    )
    settings = make_settings([root], env_extra=navidrome_env([root]))
    clock.advance(minutes=3)

    # Produce the "tombstoned + pending cleanup" state through the real control
    # flow by failing quarantine after the API acknowledged the removal.
    real_gate = controls_module.WriteGate

    class FailingQuarantineGate(WriteGate):
        def quarantine(self, root_arg, relative_path, *, now, token=None):
            raise OSError(f"simulated quarantine failure for {relative_path}")

    controls_module.WriteGate = FailingQuarantineGate
    try:
        blocked = run_control(
            settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
        )
    finally:
        controls_module.WriteGate = real_gate

    assert blocked.exit_code != EXIT_OK
    assert (root / rel).is_file()
    assert fake_audio_info(root / rel).youtube_id == "Q1"
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.get_item("Q1").state is ItemState.TOMBSTONED
        assert store.get_tombstone("Q1") is not None
        pending = store.list_pending_work(kind=WorkKind.DELETE)
        assert len(pending) == 1
        assert pending[0].status is WorkStatus.SERVER_REMOVED
        assert pending[0].payload["video_id"] == "Q1"
    assert [c["title"] for c in fx.notifier.calls] == ["Deleted Songs"]  # failure report

    # ---- run the CLI requeue (isolated subprocess, --root override) ----------
    proc = run_cli(tmp_path, ["requeue", "Q1", "--root", str(root)])

    assert proc.returncode == EXIT_OK, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Traceback" not in proc.stderr
    assert "Requeue" in proc.stdout
    assert "requeued: Q1 in " in proc.stdout
    assert "[was tombstoned]" in proc.stdout
    assert "eligible for download on next sync" in proc.stdout
    assert "cancelled 1 pending delete cleanup" in proc.stdout
    assert "Done. exit=0 (success)" in proc.stdout
    assert proc.stderr == ""

    # Tombstone, item and pending cleanup are gone; the file was NOT quarantined.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("Q1") is None
        assert store.get_local_file("Q1") is None
        assert store.get_tombstone("Q1") is None
        assert store.list_tombstones() == []
        assert store.list_pending_work(kind=WorkKind.DELETE) == []
        assert store.list_publish_journal() == []
    assert (root / rel).is_file()
    assert (root / rel).read_bytes() == original_bytes
    assert file_fingerprint(root / rel) == original_fingerprint
    trash_dir = root / ".ytm-sync" / "trash"
    assert not trash_dir.exists() or list(trash_dir.iterdir()) == []

    # ---- next control run: pending cleanup was cancelled, file stays put ------
    notifier_calls_before = len(fx.notifier.calls)
    clock.advance(minutes=1)
    later_control = run_control(
        settings, subsonic=subsonic, adapters=fx.adapters(), clock=clock, force_sync=False
    )
    assert later_control.exit_code == EXIT_OK, later_control.to_dict()
    assert later_control.deletion_outcomes == []
    assert later_control.sync_result is None
    assert len(fx.notifier.calls) == notifier_calls_before  # no deletion report
    assert (root / rel).is_file()
    assert file_fingerprint(root / rel) == original_fingerprint
    assert not trash_dir.exists() or list(trash_dir.iterdir()) == []
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.get_item("Q1") is None
        assert store.get_tombstone("Q1") is None
        assert store.list_pending_work(kind=WorkKind.DELETE) == []

    # ---- next sync: tombstone is cleared, so the retained tagged file is
    # re-adopted (no re-download, no quarantine) and playlisted again. --------
    clock.advance(minutes=1)
    yt.inspect_calls.clear()
    yt.download_calls.clear()
    yt.attempts.clear()
    notifier_calls_before = len(fx.notifier.calls)
    resynced = run_sync(seed.settings, adapters=fx.adapters(), clock=clock, run_id="after-requeue")

    assert resynced.exit_code == EXIT_OK, resynced.to_dict()
    root_result = resynced.roots[0]
    assert root_result.errors == []
    assert yt.download_calls == []  # adopted from the retained tagged file
    assert yt.attempts == {}
    assert len(yt.inspect_calls) == 1
    assert len(fx.notifier.calls) == notifier_calls_before  # adoption is not a new song
    assert root_result.new_songs == []
    outcome = root_result.outcomes[0]
    assert outcome.video_id == "Q1"
    assert outcome.outcome.value == "skipped"
    assert outcome.reason == "already_present"
    assert outcome.relative_path == rel
    notes = "\n".join(root_result.maintenance.notes)
    assert f"adopted untracked tagged file(s): Q1->{rel}" in notes
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("Q1")
        assert item.state is ItemState.READY
        local = store.get_local_file("Q1")
        assert local is not None and local.relative_path == rel
        assert store.get_tombstone("Q1") is None
        assert store.list_tombstones() == []
        assert store.list_pending_work(kind=WorkKind.DELETE) == []
    assert file_fingerprint(root / rel) == original_fingerprint
    assert (root / rel).read_bytes() == original_bytes
    assert root_result.playlists[0]["status"] == "updated"
    assert root_result.playlists[0]["included_video_ids"] == ["Q1"]
    assert seed.playlist_path.read_text(encoding="utf-8") == (
        "#EXTM3U\n#PLAYLIST:Seed Mix\n\n"
        "#EXTINF:120,Artist A - Track Q1\n"
        f"../{rel}\n"
    )


def test_cli_requeue_read_only_is_refused_and_leaves_state_untouched(tmp_path: Path) -> None:
    root = tmp_path / "library-requeue-readonly"
    seed = seed_playlist(root, [{"video_id": "R1", "title": "Track R1"}], clock=FakeClock())
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    clock = seed.clock
    rel = seed.paths["R1"]
    with StateStore.open(root, read_only=False, clock=clock) as store:
        store.record_tombstone("R1", relative_path=rel, reason="navidrome_delete", now=clock.current)
        store.create_pending_work(
            WorkKind.DELETE,
            "del:del1:song:song-r1:0",
            {
                "video_id": "R1",
                "relative_path": rel,
                "root": str(root.resolve()),
                "playlist_id": "del1",
                "reported_path": _remote(rel),
            },
            status=WorkStatus.SERVER_REMOVED,
            now=clock.current,
        )

    before = snapshot_tree(root)
    proc = run_cli(tmp_path, ["requeue", "R1", "--read-only", "--root", str(root)])

    assert proc.returncode == EXIT_READ_ONLY_REFUSED, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Requeue (read-only: no state was changed)" in proc.stdout
    assert "cannot run in read-only mode" in proc.stdout
    assert "Done. exit=15" in proc.stdout
    assert "Traceback" not in proc.stderr
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"read-only requeue modified the tree: {diff}"

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("R1").state is ItemState.TOMBSTONED
        assert store.get_tombstone("R1") is not None
        pending = store.list_pending_work(kind=WorkKind.DELETE)
        assert len(pending) == 1
        assert pending[0].status is WorkStatus.SERVER_REMOVED
        assert pending[0].payload["video_id"] == "R1"
    assert (root / rel).is_file()


def test_cli_requeue_refuses_ready_reports_unknown_and_clears_tombstones(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-requeue-mixed"
    seed = seed_playlist(
        root,
        [{"video_id": "R1", "title": "Track R1"}, {"video_id": "R2", "title": "Track R2"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    clock = seed.clock
    rel1 = seed.paths["R1"]
    rel2 = seed.paths["R2"]
    fingerprint1 = file_fingerprint(root / rel1)
    fingerprint2 = file_fingerprint(root / rel2)
    with StateStore.open(root, read_only=False, clock=clock) as store:
        store.record_tombstone("R2", relative_path=rel2, reason="navidrome_delete", now=clock.current)

    proc = run_cli(tmp_path, ["requeue", "R1", "NO-SUCH-ID", "R2", "--root", str(root)])

    # Refused READY + unknown id are problems -> partial-failure exit code.
    assert proc.returncode == EXIT_PARTIAL_FAILURE, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Traceback" not in proc.stderr
    assert "refused_ready: R1" in proc.stdout
    assert "[was ready]" in proc.stdout
    assert "not_found: NO-SUCH-ID" in proc.stdout
    assert "no state entry" in proc.stdout
    assert "requeued: R2" in proc.stdout
    assert "[was tombstoned]" in proc.stdout
    assert "Done. exit=10" in proc.stdout
    assert proc.stderr == ""

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        # READY item is untouched: still ready with its authoritative local file.
        r1 = store.get_item("R1")
        assert r1.state is ItemState.READY
        local1 = store.get_local_file("R1")
        assert local1 is not None and local1.relative_path == rel1
        # Tombstoned item is gone: item, tombstone and local-file row cleared.
        assert store.get_item("R2") is None
        assert store.get_tombstone("R2") is None
        assert store.get_local_file("R2") is None
        assert store.list_tombstones() == []
        # Unknown id never got state.
        assert store.get_item("NO-SUCH-ID") is None
        assert len(store.list_local_files()) == 1
    # Requeue only clears state: it never moves, deletes or rewrites files.
    assert file_fingerprint(root / rel1) == fingerprint1
    assert file_fingerprint(root / rel2) == fingerprint2
    assert (root / rel2).is_file()
    assert fake_audio_info(root / rel2).youtube_id == "R2"
