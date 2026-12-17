"""Writable fake end-to-end sync tests.

Real ``StateStore``, ``WriteGate``, playlists, publish, reconciliation, logs and
reporting run against a real ``tmp_path`` library.  External systems are
explicit fakes (YouTube, MusicBrainz, artwork, rsgain, ntfy); media is either
the fast fake-tag format understood by ``fake_audio_info`` or, in one test, the
real ffmpeg/mutagen Opus pipeline.
"""

from __future__ import annotations

import io
import json
import shutil
from datetime import timedelta
from pathlib import Path

import pytest
from fakes import (
    FakeArtworkResolver,
    FakeClock,
    FakeEncoder,
    FakeNotifier,
    FakeRsgain,
    FakeTagger,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    file_fingerprint,
    listed,
    make_info,
    make_settings,
    playlist_listing,
    seed_playlist,
    write_fake_audio,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.adapters.ytmusic import TrackDownloadError
from ytm_sync.domain import naming
from ytm_sync.exit_codes import (
    EXIT_MAINTENANCE_FAILURE,
    EXIT_OK,
    EXIT_PARTIAL_FAILURE,
    EXIT_ROOT_FAILURE,
)
from ytm_sync.models import Artwork, FailureCategory, ItemState, OutcomeKind
from ytm_sync.services.requeue import run_requeue
from ytm_sync.services.sync import run_sync
from ytm_sync.timeutil import format_local_timestamp

MAIN_URL = "https://www.youtube.com/playlist?list=PLmain"


# ---------------------------------------------------------------------------
# Local expectations helpers
# ---------------------------------------------------------------------------


def expected_playlist(title: str, tracks: list[tuple[str, str, int]]) -> str:
    """Build the exact M3U8 content from ``(relative_path, display, seconds)``."""

    lines = ["#EXTM3U", f"#PLAYLIST:{title}", ""]
    for rel, display, seconds in tracks:
        lines.append(f"#EXTINF:{seconds},{display}")
        lines.append(f"../{rel}")
        lines.append("")
    return "\n".join(lines)


def session_log(now, lines: list[str]) -> bytes:
    header = f"# Session started {format_local_timestamp(now)}\n"
    return (header + "".join(line + "\n" for line in lines)).encode("utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Full writable pass + idempotent second pass
# ---------------------------------------------------------------------------


def test_full_fake_sync_pass_then_idempotent_second_pass(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()

    # Legacy archive state: one ready tagged file, one UNAVAILABLE, one bare id.
    rel_archived = "Artist A/Album A/Artist A - Archived.opus"
    write_fake_audio(
        root / rel_archived,
        "VARCH",
        title="Archived",
        artists=("Artist A",),
        album="Album A",
    )
    (root / "downloaded.txt").write_bytes(
        (
            f"VARCH\t{rel_archived}\n"
            "VUNAVAIL\tUNAVAILABLE\n"
            "VBARE\n"
        ).encode("utf-8")
    )
    (root / "current.log").write_bytes(b"# Session started 2025-12-01 09:00:00\nprevious pass\n")
    (root / "last.log").write_bytes(b"# Session started 2025-11-30 09:00:00\nolder pass\n")

    titles = ["Song One", "Song Two", "Song Three", "Song Four", "Song Five", "Song Six"]
    vids = [f"T{i}" for i in range(1, 7)]
    infos = {vid: make_info(vid, title, artist="Artist A", album="Album A") for vid, title in zip(vids, titles)}
    rels = {
        vid: f"Artist A/Album A/Artist A - {title}.opus" for vid, title in zip(vids, titles)
    }
    entries = (
        [listed("VARCH", "Archived")]
        + [listed(vid, title) for vid, title in zip(vids, titles)]
        + [
            listed("VUNAVAIL", "Gone"),
            listed("VFLAT", "Private One", availability="private"),
            listed("VBARE", "Bare One"),
        ]
    )
    listing = playlist_listing("PLmain", "Main Mix", entries, url=MAIN_URL)
    (root / "urls.txt").write_text(
        f"# playlists to sync\n\n{MAIN_URL}\n{MAIN_URL}\n", encoding="utf-8", newline="\n"
    )

    yt = FakeYtMusic(sources={MAIN_URL: listing}, infos=infos)
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])
    assert settings.read_only is False

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="run-one")

    # ---- result / maintenance ------------------------------------------------
    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert root_result.skipped_reason == ""
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 7
    assert root_result.maintenance.replaygain_candidates == 7
    assert root_result.maintenance.replaygain_new_files == 7
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 7
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.replaygain_error == ""
    assert root_result.maintenance.integrity == "ok"
    assert root_result.maintenance.reconciled is True
    # No ledger existed: every audio file on disk (legacy archived + six new
    # tracks) is a new incremental candidate, scanned in ONE explicit-file batch
    # with -S (skip_existing=True).  No full-root rsgain easy sweep.
    assert fx.rsgain.full_calls == []
    assert len(fx.rsgain.file_calls) == 1
    scan_call = fx.rsgain.file_calls[0]
    assert scan_call.root == settings.roots[0]
    assert scan_call.skip_existing is True
    assert scan_call.relative_paths == tuple(sorted([rel_archived, *rels.values()]))
    assert len(fx.rsgain.scanned_paths) == 7
    assert fx.notifier.calls and len(fx.notifier.calls) == 1
    assert fx.sleeps == []

    # ---- source listing + download order ------------------------------------
    assert yt.inspect_calls == [MAIN_URL]  # duplicate URL + comments collapsed
    assert [c["video_id"] for c in yt.download_calls] == vids
    for call, vid in zip(yt.download_calls, vids):
        assert call["url"] == f"https://www.youtube.com/watch?v={vid}"
    # Only the six new videos were downloaded; archived/unavailable/bare were skipped.
    assert set(yt.attempts) == set(vids)
    assert all(count == 1 for count in yt.attempts.values())
    assert len(fx.encoder.calls) == 6
    assert len(fx.tagger.calls) == 6
    assert len(fx.artwork_resolver.calls) == 6
    assert fx.musicbrainz.calls == []  # YTDL_NO_MUSICBRAINZ=1

    # ---- outcomes -------------------------------------------------------------
    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["VARCH"].outcome is OutcomeKind.SKIPPED
    assert outcomes["VARCH"].reason == "already_present"
    assert outcomes["VARCH"].relative_path == rel_archived
    assert outcomes["VUNAVAIL"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes["VUNAVAIL"].reason == "permanently_unavailable"
    assert outcomes["VUNAVAIL"].permanent_reason == "legacy_unavailable"
    assert outcomes["VFLAT"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes["VFLAT"].permanent_reason == "private"
    assert outcomes["VFLAT"].reason == "permanently unavailable (private)"
    assert outcomes["VBARE"].outcome is OutcomeKind.SKIPPED
    assert outcomes["VBARE"].reason == "legacy_archive_no_path"
    for vid, title in zip(vids, titles):
        outcome = outcomes[vid]
        assert outcome.outcome is OutcomeKind.SAVED, outcome
        assert outcome.relative_path == rels[vid]
        assert outcome.title == title
        assert outcome.artists == ("Artist A",)
        assert outcome.album == "Album A"
        assert outcome.attempts == 1
        assert outcome.category == ""
    assert root_result.new_songs == [f"Artist A – {title}" for title in titles]
    assert root_result.new_songs == [f"Artist A – {title}" for title in titles]
    assert len(root_result.log_lines) == 6

    # ---- saved files + state --------------------------------------------------
    for vid, title in zip(vids, titles):
        dest = root / rels[vid]
        assert dest.is_file(), f"missing saved file {dest}"
        info = fake_audio_info(dest)
        assert info.readable is True
        assert info.youtube_id == vid
        assert info.title == title
        assert info.artists == ("Artist A",)
        assert info.has_artwork is False
    # The tagger received the resolved album metadata for every new track.
    assert [c["metadata"].album for c in fx.tagger.calls] == ["Album A"] * 6
    assert [c["metadata"].title for c in fx.tagger.calls] == titles

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.list_tombstones() == []
        assert len(store.list_local_files()) == 7
        for vid, title in zip(vids, titles):
            item = store.get_item(vid)
            assert item is not None
            assert item.state is ItemState.READY
            assert item.attempt_count == 0
            assert item.next_retry_at is None
            assert item.last_error is None
            assert item.unavailable_reason is None
            local = store.get_local_file(vid)
            assert local is not None
            dest = root / rels[vid]
            stat = dest.stat()
            assert local.relative_path == rels[vid]
            assert local.format == "opus"
            assert local.size_bytes == stat.st_size
            assert local.mtime_ns == stat.st_mtime_ns
            assert local.artwork_embedded is False
            assert local.artwork_source == "none"
            assert local.published_at == clock.current
            assert local.tagged_at == clock.current

        archived = store.get_item("VARCH")
        assert archived is not None and archived.state is ItemState.READY
        archived_local = store.get_local_file("VARCH")
        assert archived_local is not None
        assert archived_local.relative_path == rel_archived
        assert archived_local.size_bytes == (root / rel_archived).stat().st_size

        unavailable = store.get_item("VUNAVAIL")
        assert unavailable is not None and unavailable.state is ItemState.UNAVAILABLE
        assert unavailable.unavailable_reason == "legacy_unavailable"
        assert store.get_local_file("VUNAVAIL") is None

        flat = store.get_item("VFLAT")
        assert flat is not None and flat.state is ItemState.UNAVAILABLE
        assert flat.unavailable_reason == "private"
        assert flat.unavailable_at == clock.current
        assert flat.unavailable_checked_at == clock.current
        assert flat.last_error == "flat listing reports availability=private"
        assert store.get_local_file("VFLAT") is None

        bare = store.get_item("VBARE")
        assert bare is not None and bare.state is ItemState.LEGACY
        assert store.get_local_file("VBARE") is None

        # ReplayGain ledger: one ok row per audio file on disk with post-scan
        # fingerprints (FakeRsgain is non-mutating here, so they equal the stat
        # facts after the pass).
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {rel_archived, *rels.values()}
        for rel in (rel_archived, *rels.values()):
            stat = (root / rel).stat()
            row = ledger[rel]
            assert row.status == "ok"
            assert row.size_bytes == stat.st_size
            assert row.mtime_ns == stat.st_mtime_ns
            assert row.last_error is None
            assert row.scanned_at == clock.current

    # ---- session logs ---------------------------------------------------------
    names = [f"Artist A – {title}" for title in titles]
    expected_lines = [
        f"{name} [Album A]  {vid}  → {rels[vid]}" for name, vid in zip(names, vids)
    ]
    # last.log is the old current.log bytes verbatim (not a re-rendered header).
    assert (root / "last.log").read_bytes() == (
        b"# Session started 2025-12-01 09:00:00\nprevious pass\n"
    )
    assert (root / "current.log").read_bytes() == session_log(clock.current, expected_lines)
    assert root_result.log_lines == expected_lines

    # ---- M3U8 playlist: relative paths, order, omissions ---------------------
    playlist = root / "playlists" / "Main Mix.m3u8"
    assert playlist.is_file()
    expected_tracks = [(rel_archived, "Artist A - Archived", 120)] + [
        (rels[vid], f"Artist A - {title}", 120) for vid, title in zip(vids, titles)
    ]
    expected_content = expected_playlist("Main Mix", expected_tracks)
    assert playlist.read_text(encoding="utf-8") == expected_content
    assert "\r" not in playlist.read_text(encoding="utf-8")
    assert [line for line in expected_content.splitlines() if line.startswith("../")] == [
        "../" + rel for rel, _, _ in expected_tracks
    ]
    assert len(root_result.playlists) == 1
    playlist_report = root_result.playlists[0]
    assert playlist_report["filename"] == "Main Mix.m3u8"
    assert playlist_report["status"] == "written"
    assert playlist_report["included"] == 7
    assert playlist_report["omitted"] == 3
    assert playlist_report["included_video_ids"] == ["VARCH", *vids]
    assert playlist_report["omitted_entries"] == [
        {
            "video_id": "VUNAVAIL",
            "reason": "unavailable",
            "detail": "legacy_unavailable",
            "position": 7,
        },
        {
            "video_id": "VFLAT",
            "reason": "unavailable",
            "detail": "private",
            "position": 8,
        },
        {
            "video_id": "VBARE",
            "reason": "legacy",
            "detail": "",
            "position": 9,
        },
    ]

    # ---- ntfy notification: count + five numbered + "and N more" -------------
    assert len(fx.notifier.calls) == 1
    note = fx.notifier.calls[0]
    assert note["title"] == "Downloaded 6 songs"
    assert note["body"] == (
        "1. Artist A – Song One\n"
        "2. Artist A – Song Two\n"
        "3. Artist A – Song Three\n"
        "4. Artist A – Song Four\n"
        "5. Artist A – Song Five\n"
        "and 1 more"
    )
    assert root_result.notifications == [
        {"title": "Downloaded 6 songs", "body": note["body"], "status": "sent"}
    ]

    # ---- structured run record, staging cleanup ------------------------------
    record_path = root / ".ytm-sync" / "runs" / "run-one.json"
    assert record_path.is_file()
    record = read_json(record_path)
    assert record["run_id"] == "run-one"
    assert record["root"] == str(settings.roots[0])
    assert record["read_only"] is False
    assert record["exit_code"] == 0
    assert record["counts"]["saved"] == 6
    assert record["counts"]["skipped"] == 2
    assert record["counts"]["unavailable"] == 2
    assert record["counts"]["new_songs"] == 6
    assert record["counts"]["sources_ok"] == 1
    assert record["counts"]["sources_failed"] == 0
    assert record["maintenance"]["replaygain"] == "ok"
    assert record["maintenance"]["replaygain_mode"] == "incremental"
    assert record["maintenance"]["replaygain_total_files"] == 7
    assert record["maintenance"]["replaygain_candidates"] == 7
    assert record["maintenance"]["replaygain_new_files"] == 7
    assert record["maintenance"]["replaygain_changed_files"] == 0
    assert record["maintenance"]["replaygain_processed"] == 7
    assert record["maintenance"]["replaygain_failed_files"] == 0
    assert record["maintenance"]["replaygain_pruned"] == 0
    assert record["maintenance"]["replaygain_error"] == ""
    assert record["maintenance"]["replaygain_mode"] == "incremental"
    assert record["playlists"][0]["included"] == 7
    assert len(record["outcomes"]) == 10
    work_dir = root / ".ytm-sync" / "work"
    assert not work_dir.exists() or list(work_dir.rglob("*")) == []
    assert list((root / ".ytm-sync").rglob("*.wav")) == []
    assert list((root / ".ytm-sync").rglob("*staged*")) == []

    # ======================= second pass: idempotent ==========================
    clock.advance(minutes=1)
    playlist_bytes_first = playlist.read_bytes()
    playlist_mtime_first = playlist.stat().st_mtime_ns
    files_first = {vid: file_fingerprint(root / rels[vid]) for vid in vids}
    archived_first = file_fingerprint(root / rel_archived)
    current_after_first = (root / "current.log").read_bytes()
    downloads_before = len(yt.download_calls)
    inspect_before = len(yt.inspect_calls)
    rsgain_before = fx.rsgain.invocation_count
    notifier_before = len(fx.notifier.calls)
    encoder_before = len(fx.encoder.calls)
    tagger_before = len(fx.tagger.calls)

    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="run-two")

    assert second.exit_code == EXIT_OK, second.to_dict()
    second_root = second.roots[0]
    assert second_root.errors == []
    assert second_root.maintenance.replaygain == "ok"
    assert second_root.maintenance.replaygain_mode == "incremental"
    assert second_root.maintenance.replaygain_total_files == 7
    assert second_root.maintenance.replaygain_candidates == 0
    assert second_root.maintenance.replaygain_new_files == 0
    assert second_root.maintenance.replaygain_changed_files == 0
    assert second_root.maintenance.replaygain_processed == 0
    assert second_root.maintenance.replaygain_failed_files == 0
    assert second_root.maintenance.replaygain_pruned == 0
    assert "ReplayGain up to date: 7 file(s) tracked, 0 scanned" in "\n".join(
        second_root.maintenance.notes
    )
    assert second_root.maintenance.integrity == "ok"
    assert len(yt.download_calls) == downloads_before  # no download at all
    assert len(yt.inspect_calls) == inspect_before + 1
    # Up to date: rsgain is not invoked at all on the second pass.
    assert fx.rsgain.invocation_count == rsgain_before == 1
    assert fx.rsgain.full_calls == []
    assert len(fx.rsgain.file_calls) == 1
    assert len(fx.notifier.calls) == notifier_before  # no summary when nothing new
    assert len(fx.encoder.calls) == encoder_before
    assert len(fx.tagger.calls) == tagger_before
    assert fx.sleeps == []

    outcomes2 = {o.video_id: o for o in second_root.outcomes}
    assert set(outcomes2) == {"VARCH", "VUNAVAIL", "VFLAT", "VBARE", *vids}
    for vid in ("VARCH", *vids):
        assert outcomes2[vid].outcome is OutcomeKind.SKIPPED
        assert outcomes2[vid].reason == "already_present"
        assert outcomes2[vid].relative_path == (rels[vid] if vid in rels else rel_archived)
    assert outcomes2["VUNAVAIL"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes2["VFLAT"].outcome is OutcomeKind.UNAVAILABLE
    assert outcomes2["VBARE"].outcome is OutcomeKind.SKIPPED
    assert not any(o.outcome is OutcomeKind.SAVED for o in second_root.outcomes)
    assert second_root.new_songs == []
    assert second_root.log_lines == []
    assert second_root.notifications == []
    assert second_root.recovered == []

    # Playlist regenerated/compared, unchanged: same bytes and same mtime.
    assert len(second_root.playlists) == 1
    assert second_root.playlists[0]["status"] == "unchanged"
    assert second_root.playlists[0]["changed"] is False
    assert playlist.read_bytes() == playlist_bytes_first
    assert playlist.stat().st_mtime_ns == playlist_mtime_first
    assert [line for line in second_root.playlists[0]["included_video_ids"]] == ["VARCH", *vids]

    # Files are not retagged/replaced; log rotation moved the first session.
    for vid in vids:
        assert file_fingerprint(root / rels[vid]) == files_first[vid], f"{vid} rewritten"
    assert file_fingerprint(root / rel_archived) == archived_first
    assert (root / "last.log").read_bytes() == current_after_first
    assert (root / "current.log").read_bytes() == session_log(clock.current, [])

    # State unchanged: still ready at the same frozen paths.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        for vid in vids:
            assert store.get_item(vid).state is ItemState.READY
            assert store.get_local_file(vid).relative_path == rels[vid]
        assert len(store.list_local_files()) == 7
        assert store.integrity_check() == []

    record2 = read_json(root / ".ytm-sync" / "runs" / "run-two.json")
    assert record2["counts"]["new_songs"] == 0
    assert record2["counts"].get("saved", 0) == 0
    assert record2["notifications"] == []
    assert root_result.playlists[0]["status"] == "written"


# ---------------------------------------------------------------------------
# 2. Repair: local file deleted -> redownload to the frozen path, playlist restored
# ---------------------------------------------------------------------------


def test_deleted_local_file_is_repaired_to_frozen_path_and_playlist_restored(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-repair"
    seed = seed_playlist(
        root,
        [{"video_id": "T1", "title": "Song One"}, {"video_id": "T2", "title": "Song Two"}],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    rel1 = seed.paths["T1"]
    rel2 = seed.paths["T2"]
    assert seed.playlist_path.read_text(encoding="utf-8") == expected_playlist(
        "Seed Mix",
        [(rel1, "Artist A - Song One", 120), (rel2, "Artist A - Song Two", 120)],
    )
    first_session_current = (root / "current.log").read_bytes()

    # The local file vanishes.  On repair, the source metadata has changed
    # (title/album): a new track would get a different path, but the published
    # path is frozen once chosen.
    (root / rel1).unlink()
    seed.fakes.ytmusic.infos["T1"] = make_info("T1", "Song One Renamed", artist="Artist A", album="Different Album")
    yt = seed.fakes.ytmusic
    fx = seed.fakes
    yt.download_calls.clear()
    yt.inspect_calls.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()
    clock = seed.clock
    clock.advance(minutes=10)

    result = run_sync(seed.settings, adapters=fx.adapters(), clock=clock, run_id="repair-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["T1"]
    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["T1"].outcome is OutcomeKind.SAVED
    assert outcomes["T1"].relative_path == rel1  # frozen, not the new metadata path
    assert outcomes["T2"].outcome is OutcomeKind.SKIPPED
    assert outcomes["T2"].reason == "already_present"
    assert root_result.new_songs == ["Artist A – Song One Renamed"]
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 2
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_new_files == 0
    assert root_result.maintenance.replaygain_changed_files == 1
    assert root_result.maintenance.replaygain_processed == 1
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert ("ReplayGain incremental: scanned 1 file(s) (0 new, 1 changed); 1 already up to date"
            in "\n".join(root_result.maintenance.notes))
    # Only the repaired file's path had a changed fingerprint; it is force-
    # rescanned without -S.  The untouched T2 is skipped and no full sweep runs.
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (seed.settings.roots[0], (rel1,), False)
    ]
    assert root_result.maintenance.integrity == "ok"

    # Repaired file sits at the original path with the new tags embedded.
    assert (root / rel1).is_file()
    repaired_info = fake_audio_info(root / rel1)
    assert repaired_info.readable is True
    assert repaired_info.youtube_id == "T1"
    assert repaired_info.title == "Song One Renamed"
    assert repaired_info.artists == ("Artist A",)
    assert len(fx.tagger.calls) == 1
    assert fx.tagger.calls[0]["metadata"].album == "Different Album"
    new_path = "Artist A/Different Album/Artist A - Song One Renamed.opus"
    assert not (root / new_path).exists()
    assert (root / rel2).is_file()

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("T1")
        assert item.state is ItemState.READY
        local = store.get_local_file("T1")
        assert local.relative_path == rel1
        assert local.size_bytes == (root / rel1).stat().st_size
        assert local.mtime_ns == (root / rel1).stat().st_mtime_ns
        assert store.get_item("T2").state is ItemState.READY
        ledger = {r.relative_path: r for r in store.list_replaygain_files()}
        assert set(ledger) == {rel1, rel2}
        # The repaired T1 row was refreshed to the NEW file's post-scan facts.
        assert ledger[rel1].status == "ok"
        assert ledger[rel1].size_bytes == (root / rel1).stat().st_size
        assert ledger[rel1].mtime_ns == (root / rel1).stat().st_mtime_ns
        assert ledger[rel1].scanned_at == clock.current
        assert ledger[rel2].status == "ok"
        assert ledger[rel2].scanned_at == clock.current - timedelta(minutes=10)

    # Playlist restored: same two paths in snapshot order, T1's EXTINF re-read
    # from the repaired tags.
    assert len(root_result.playlists) == 1
    assert root_result.playlists[0]["status"] == "updated"
    assert root_result.playlists[0]["included_video_ids"] == ["T1", "T2"]
    assert seed.playlist_path.read_text(encoding="utf-8") == expected_playlist(
        "Seed Mix",
        [(rel1, "Artist A - Song One Renamed", 120), (rel2, "Artist A - Song Two", 120)],
    )

    # Notification and logs reflect exactly the one repaired track.
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Song One Renamed"
    saved_line = f"Artist A – Song One Renamed [Different Album]  T1  → {rel1}"
    assert root_result.log_lines == [saved_line]
    assert (root / "last.log").read_bytes() == first_session_current
    assert (root / "current.log").read_bytes() == session_log(clock.current, [saved_line])


# ---------------------------------------------------------------------------
# 3. Permanent download failure and flat availability -> UNAVAILABLE, no retry
# ---------------------------------------------------------------------------


def test_permanent_download_failure_is_recorded_unavailable_without_retry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-permanent"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLgone"
    listing = playlist_listing("PLgone", "Gone Mix", [listed("VGONE", "Gone")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    permanent = TrackDownloadError(
        FailureCategory.PERMANENT, "unavailable_private", "Private video", "private"
    )
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VGONE": make_info("VGONE", "Gone")},
        downloads={"VGONE": [permanent]},
    )
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="perm-run")

    assert result.exit_code == EXIT_OK, result.to_dict()  # permanent is expected, not partial
    root_result = result.roots[0]
    assert root_result.errors == []
    assert yt.attempts == {"VGONE": 1}  # no retry loop
    assert len(yt.download_calls) == 1
    assert fx.sleeps == []
    assert fx.notifier.calls == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    # No audio was saved: incremental maintenance has zero files/candidates and
    # invokes rsgain not at all (status ok = up to date / nothing to scan).
    assert fx.rsgain.invocation_count == 0
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 0
    assert root_result.maintenance.replaygain_candidates == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert "ReplayGain: no audio files found; nothing to scan" in "\n".join(
        root_result.maintenance.notes
    )
    assert root_result.new_songs == []

    outcome = root_result.outcomes[0]
    assert outcome.video_id == "VGONE"
    assert outcome.outcome is OutcomeKind.UNAVAILABLE
    assert outcome.category == "permanent"
    assert outcome.permanent_reason == "private"
    assert outcome.attempts == 1

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VGONE")
        assert item.state is ItemState.UNAVAILABLE
        assert item.unavailable_reason == "private"
        assert "Private video" in item.last_error
        assert item.unavailable_at == clock.current
        assert item.unavailable_checked_at == clock.current
        assert item.attempt_count == 0
        assert item.next_retry_at is None
        assert store.get_local_file("VGONE") is None
        assert store.list_tombstones() == []

    # An active playlist whose only member is unavailable still produces a
    # header-only M3U8 with the omission recorded.
    assert root_result.playlists[0]["status"] == "written"
    assert root_result.playlists[0]["included"] == 0
    assert root_result.playlists[0]["omitted"] == 1
    assert root_result.playlists[0]["omitted_entries"] == [
        {"video_id": "VGONE", "reason": "unavailable", "detail": "private", "position": 0}
    ]
    assert (root / "playlists" / "Gone Mix.m3u8").read_text(encoding="utf-8") == (
        "#EXTM3U\n#PLAYLIST:Gone Mix\n"
    )
    assert (root / "current.log").read_bytes() == session_log(clock.current, [])

    # Second pass: archived as UNAVAILABLE -> skipped, never downloaded again.
    clock.advance(minutes=5)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="perm-run-2")
    assert second.exit_code == EXIT_OK
    assert yt.attempts == {"VGONE": 1}
    assert len(yt.download_calls) == 1
    outcome2 = second.roots[0].outcomes[0]
    assert outcome2.outcome is OutcomeKind.UNAVAILABLE
    assert outcome2.reason == "permanently_unavailable"
    assert outcome2.permanent_reason == "private"
    assert second.roots[0].new_songs == []
    assert fx.notifier.calls == []


# ---------------------------------------------------------------------------
# 4. Transient failure: bounded retries, exponential backoff, persisted next_retry
# ---------------------------------------------------------------------------


def test_transient_failure_retries_with_backoff_then_waits_then_succeeds(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-retry"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLflaky"
    listing = playlist_listing("PLflaky", "Flaky Mix", [listed("VFLAKY", "Flaky Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    diag = "HTTP Error 429: Too Many Requests"
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VFLAKY": make_info("VFLAKY", "Flaky Song")},
        downloads={
            "VFLAKY": [
                TrackDownloadError(FailureCategory.TRANSIENT, "rate_limited", diag),
                TrackDownloadError(FailureCategory.TRANSIENT, "rate_limited", diag),
            ]
        },
    )
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root], retry_base_seconds=30.0, retry_max_seconds=900.0, retry_max_attempts=2, retry_jitter=0.0)
    t0 = clock.current

    # ---- pass 1: two attempts in-run, sleeps 30s between them ---------------
    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="retry-1")

    assert first.exit_code == EXIT_PARTIAL_FAILURE, first.to_dict()
    root_result = first.roots[0]
    assert root_result.errors == []
    assert yt.attempts == {"VFLAKY": 2}
    assert [c["video_id"] for c in yt.download_calls] == ["VFLAKY", "VFLAKY"]
    assert fx.sleeps == [30.0]  # delay after attempt 1 (base * 2**0)
    assert fx.notifier.calls == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    # Maintenance still runs, but with no audio on disk rsgain is not invoked.
    assert fx.rsgain.invocation_count == 0
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 0
    assert root_result.maintenance.replaygain_candidates == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert root_result.maintenance.integrity == "ok"
    assert root_result.new_songs == []

    outcome = root_result.outcomes[0]
    assert outcome.video_id == "VFLAKY"
    assert outcome.outcome is OutcomeKind.RETRYABLE_FAILURE
    assert outcome.category == "transient"
    assert outcome.attempts == 2
    assert "429" in outcome.reason

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VFLAKY")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.retry_category == "transient"
        assert item.attempt_count == 2
        assert item.next_retry_at is not None
        assert item.next_retry_at == t0 + timedelta(seconds=60)
        assert "429" in item.last_error
        assert store.get_local_file("VFLAKY") is None
        assert store.list_tombstones() == []
    assert [e["reason"] for e in root_result.playlists[0]["omitted_entries"]] == ["retryable_failure"]
    playlist_path = root / "playlists" / "Flaky Mix.m3u8"
    assert playlist_path.read_text(encoding="utf-8") == "#EXTM3U\n#PLAYLIST:Flaky Mix\n"
    playlist_mtime_first = playlist_path.stat().st_mtime_ns

    # ---- pass 2: before next_retry_at -> skipped, no download, no sleep ------
    clock.advance(seconds=30)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="retry-2")
    assert second.exit_code == EXIT_PARTIAL_FAILURE, second.to_dict()
    root2 = second.roots[0]
    assert yt.attempts == {"VFLAKY": 2}
    assert len(yt.download_calls) == 2
    assert fx.sleeps == [30.0]
    assert fx.notifier.calls == []
    outcome2 = root2.outcomes[0]
    assert outcome2.outcome is OutcomeKind.SKIPPED
    assert outcome2.reason == "waiting_retry"
    assert outcome2.category == "transient"
    assert root2.playlists[0]["status"] == "unchanged"
    assert playlist_path.stat().st_mtime_ns == playlist_mtime_first
    with StateStore.open(root, read_only=True, clock=clock) as store:
        item = store.get_item("VFLAKY")
        assert item.state is ItemState.RETRYABLE_FAILURE
        assert item.attempt_count == 2
        assert item.next_retry_at == t0 + timedelta(seconds=60)
        assert store.get_local_file("VFLAKY") is None
    assert root2.log_lines == []
    assert (root / "current.log").read_bytes() == session_log(clock.current, [])

    # ---- pass 3: retry due -> succeeds, state ready + playlist populated -----
    clock.advance(seconds=31)  # now = t0 + 61s > next_retry_at (t0 + 60s)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="retry-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    root3 = third.roots[0]
    assert yt.attempts == {"VFLAKY": 3}
    assert len(yt.download_calls) == 3
    assert fx.sleeps == [30.0]  # no extra sleep on success
    outcome3 = root3.outcomes[0]
    assert outcome3.outcome is OutcomeKind.SAVED
    assert outcome3.relative_path == "Artist A/Album A/Artist A - Flaky Song.opus"
    assert (root / outcome3.relative_path).is_file()
    # Only the newly saved track is scanned, as a new file with -S; A is absent.
    assert root3.maintenance.replaygain == "ok"
    assert root3.maintenance.replaygain_mode == "incremental"
    assert root3.maintenance.replaygain_total_files == 1
    assert root3.maintenance.replaygain_candidates == 1
    assert root3.maintenance.replaygain_new_files == 1
    assert root3.maintenance.replaygain_changed_files == 0
    assert root3.maintenance.replaygain_processed == 1
    assert root3.maintenance.replaygain_failed_files == 0
    assert fx.rsgain.full_calls == []
    assert [(c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        ((outcome3.relative_path,), True)
    ]
    assert root3.new_songs == ["Artist A – Flaky Song"]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Flaky Song"
    assert root3.playlists[0]["status"] == "updated"
    assert root3.playlists[0]["included_video_ids"] == ["VFLAKY"]
    assert playlist_path.read_text(encoding="utf-8") == expected_playlist(
        "Flaky Mix", [("Artist A/Album A/Artist A - Flaky Song.opus", "Artist A - Flaky Song", 120)]
    )
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VFLAKY")
        assert item.state is ItemState.READY
        assert item.attempt_count == 0
        assert item.next_retry_at is None
        assert item.retry_category is None
        assert item.last_error is None
        local = store.get_local_file("VFLAKY")
        assert local is not None
        assert local.relative_path == outcome3.relative_path
        assert local.published_at == clock.current
        ledger = store.list_replaygain_files()
        assert [(r.relative_path, r.status) for r in ledger] == [(outcome3.relative_path, "ok")]
        assert ledger[0].size_bytes == (root / outcome3.relative_path).stat().st_size
        assert ledger[0].mtime_ns == (root / outcome3.relative_path).stat().st_mtime_ns


# ---------------------------------------------------------------------------
# 5. Local failure: never marked ready, skipped until explicit requeue
# ---------------------------------------------------------------------------


def test_local_tagging_failure_is_not_marked_ready_and_requires_requeue(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-local-failure"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLlocal"
    listing = playlist_listing("PLlocal", "Local Mix", [listed("V1", "Local Fail Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing}, infos={"V1": make_info("V1", "Local Fail Song")}
    )
    tagger = FakeTagger(failures=[RuntimeError("simulated tagging failure: permission denied")])
    fx = Fakes(ytmusic=yt, tagger=tagger)
    clock = FakeClock()
    settings = make_settings([root])

    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="local-1")

    assert first.exit_code == EXIT_PARTIAL_FAILURE, first.to_dict()
    root_result = first.roots[0]
    assert root_result.errors == []
    assert yt.attempts == {"V1": 1}  # local failures are not retried against YouTube
    assert len(yt.download_calls) == 1
    assert len(fx.encoder.calls) == 1
    assert len(tagger.calls) == 1
    assert fx.sleeps == []
    assert fx.notifier.calls == []
    assert root_result.new_songs == []
    assert root_result.log_lines == []
    # Maintenance still runs, but no audio was saved: rsgain is not invoked.
    assert fx.rsgain.invocation_count == 0
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 0
    assert root_result.maintenance.replaygain_candidates == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert root_result.maintenance.integrity == "ok"

    outcome = root_result.outcomes[0]
    assert outcome.video_id == "V1"
    assert outcome.outcome is OutcomeKind.LOCAL_FAILURE
    assert outcome.category == "local"
    assert "tagging staged Opus failed" in outcome.reason
    assert "permission denied" in outcome.reason
    assert outcome.relative_path is None

    rel = "Artist A/Album A/Artist A - Local Fail Song.opus"
    assert not (root / rel).exists()
    assert not (root / rel).parent.exists()
    assert list((root / ".ytm-sync").rglob("*.opus")) == []
    assert list((root / ".ytm-sync").rglob("*staged*")) == []
    work_dir = root / ".ytm-sync" / "work"
    assert not work_dir.exists() or list(work_dir.rglob("*")) == []

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("V1")
        assert item.state is ItemState.LOCAL_FAILURE
        assert "permission denied" in item.last_error
        assert item.attempt_count == 0
        assert item.next_retry_at is None
        assert store.get_local_file("V1") is None
        assert store.list_publish_journal() == []
        assert store.list_tombstones() == []
    assert root_result.playlists[0]["omitted_entries"] == [
        {
            "video_id": "V1",
            "reason": "local_failure",
            "detail": "",
            "position": 0,
        }
    ]
    assert not (root / "playlists" / "Local Mix.m3u8").read_text(encoding="utf-8").count("#EXTINF:")
    assert (root / "current.log").read_bytes() == session_log(clock.current, [])

    # ---- second pass: local failure is skipped until requeued -----------------
    clock.advance(minutes=1)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="local-2")
    assert second.exit_code == EXIT_PARTIAL_FAILURE
    root2 = second.roots[0]
    assert yt.attempts == {"V1": 1}
    assert len(tagger.calls) == 1
    assert fx.notifier.calls == []
    outcome2 = root2.outcomes[0]
    assert outcome2.outcome is OutcomeKind.LOCAL_FAILURE
    assert outcome2.reason == "local_failure_requires_requeue"
    assert outcome2.category == "local"
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.get_item("V1").state is ItemState.LOCAL_FAILURE
        assert store.get_local_file("V1") is None
    assert not (root / rel).exists()

    # ---- explicit requeue clears the local failure ---------------------------
    requeued = run_requeue(settings, ["V1"], clock=clock)
    assert requeued.exit_code == EXIT_OK, requeued.to_dict()
    assert [(o.video_id, o.status, o.previous_state) for o in requeued.outcomes] == [
        ("V1", "requeued", "local_failure")
    ]

    # ---- third pass: downloads and saves normally ----------------------------
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="local-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    root3 = third.roots[0]
    assert root3.errors == []
    assert yt.attempts == {"V1": 2}
    assert len(tagger.calls) == 2
    outcome3 = root3.outcomes[0]
    assert outcome3.outcome is OutcomeKind.SAVED
    assert outcome3.relative_path == rel
    assert (root / rel).is_file()
    assert root3.new_songs == ["Artist A – Local Fail Song"]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Local Fail Song"
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("V1").state is ItemState.READY
        local = store.get_local_file("V1")
        assert local is not None
    assert local.relative_path == rel
    assert local.size_bytes == (root / rel).stat().st_size
    assert root3.playlists[0]["included_video_ids"] == ["V1"]
    assert root3.playlists[0]["status"] == "updated"
    # Only the newly saved track is scanned as a new file with -S.
    assert root3.maintenance.replaygain == "ok"
    assert root3.maintenance.replaygain_mode == "incremental"
    assert root3.maintenance.replaygain_total_files == 1
    assert root3.maintenance.replaygain_candidates == 1
    assert root3.maintenance.replaygain_new_files == 1
    assert root3.maintenance.replaygain_changed_files == 0
    assert root3.maintenance.replaygain_processed == 1
    assert root3.maintenance.replaygain_failed_files == 0
    assert fx.rsgain.full_calls == []
    assert [(c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [((rel,), True)]


# ---------------------------------------------------------------------------
# 6. Tombstoned video: skipped, never adopted, never playlisted
# ---------------------------------------------------------------------------


def test_tombstoned_video_is_skipped_not_adopted_and_not_playlisted(tmp_path: Path) -> None:
    root = tmp_path / "library-tombstone"
    seed = seed_playlist(
        root,
        [
            {"video_id": "T1", "title": "Song One"},
            {"video_id": "T2", "title": "Song Two"},
            {"video_id": "T3", "title": "Song Three"},
        ],
        clock=FakeClock(),
    )
    assert seed.result.exit_code == EXIT_OK, seed.result.roots[0].to_dict()
    clock = seed.clock
    rel_t2 = seed.paths["T2"]
    trash_bytes_before = file_fingerprint(root / rel_t2)  # file intentionally left on disk

    with StateStore.open(root, read_only=False, clock=clock) as store:
        store.record_tombstone("T2", relative_path=rel_t2, reason="navidrome_delete", now=clock.current)
        assert store.get_item("T2").state is ItemState.TOMBSTONED
        assert store.get_local_file("T2") is None

    fx = seed.fakes
    yt = fx.ytmusic
    yt.download_calls.clear()
    yt.inspect_calls.clear()
    fx.notifier.calls.clear()
    fx.rsgain.reset()
    fx.encoder.calls.clear()
    fx.tagger.calls.clear()
    clock.advance(minutes=3)

    result = run_sync(seed.settings, adapters=fx.adapters(), clock=clock, run_id="tombstone-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert yt.download_calls == []  # tombstoned track is not downloaded
    assert len(yt.inspect_calls) == 1
    assert fx.notifier.calls == []
    assert root_result.new_songs == []
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    # T2's physical file is still on disk (left for pending deletion cleanup), so
    # discovery sees all three audio files; the seed pass already recorded all
    # three in the ledger with matching fingerprints -> up to date, no rsgain.
    assert root_result.maintenance.replaygain_total_files == 3
    assert root_result.maintenance.replaygain_candidates == 0
    assert root_result.maintenance.replaygain_new_files == 0
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 0
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.integrity == "ok"
    assert fx.rsgain.invocation_count == 0
    assert fx.rsgain.full_calls == [] and fx.rsgain.file_calls == []

    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["T1"].outcome is OutcomeKind.SKIPPED
    assert outcomes["T1"].reason == "already_present"
    assert outcomes["T3"].outcome is OutcomeKind.SKIPPED
    assert outcomes["T3"].reason == "already_present"
    assert outcomes["T2"].outcome is OutcomeKind.TOMBSTONED
    assert outcomes["T2"].reason == "tombstoned"
    assert outcomes["T2"].relative_path is None

    # The stray tagged file is not re-adopted and is left physically untouched;
    # the tombstone remains durable.
    assert file_fingerprint(root / rel_t2) == trash_bytes_before
    notes = "\n".join(root_result.maintenance.notes)
    assert f"tombstoned file(s) not adopted: {rel_t2}" in notes
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("T2")
        assert item.state is ItemState.TOMBSTONED
        tombstone = store.get_tombstone("T2")
        assert tombstone is not None
        assert tombstone.relative_path == rel_t2
        assert tombstone.reason == "navidrome_delete"
        assert store.get_local_file("T2") is None
        assert store.get_item("T1").state is ItemState.READY
        assert store.get_item("T3").state is ItemState.READY
        assert len(store.list_local_files()) == 2
        # The ledger still covers the physically present (tombstoned) T2 file.
        assert sorted(r.relative_path for r in store.list_replaygain_files()) == sorted(
            seed.paths.values()
        )

    # Playlist regenerated without the tombstoned member, order preserved.
    assert root_result.playlists[0]["status"] == "updated"
    assert root_result.playlists[0]["included_video_ids"] == ["T1", "T3"]
    assert root_result.playlists[0]["omitted_entries"] == [
        {"video_id": "T2", "reason": "tombstoned", "detail": "", "position": 1}
    ]
    assert seed.playlist_path.read_text(encoding="utf-8") == expected_playlist(
        "Seed Mix",
        [
            (seed.paths["T1"], "Artist A - Song One", 120),
            (seed.paths["T3"], "Artist A - Song Three", 120),
        ],
    )


# ---------------------------------------------------------------------------
# 7. Adoption of an untracked tagged file instead of re-downloading
# ---------------------------------------------------------------------------


def test_untracked_tagged_file_is_adopted_instead_of_redownloaded(tmp_path: Path) -> None:
    root = tmp_path / "library-adopt"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLadopt"
    adopted_rel = "Inbox/Adopted Artist - Adopted Song.opus"
    write_fake_audio(
        root / adopted_rel,
        "VADOPT",
        title="Adopted Song",
        artists=("Adopted Artist",),
        album="Adopted Album",
        duration_seconds=95,
    )
    fingerprint_before = file_fingerprint(root / adopted_rel)
    listing = playlist_listing("PLadopt", "Discovery Mix", [listed("VADOPT", "Adopted Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VADOPT": make_info("VADOPT", "Adopted Song", artist="Adopted Artist", album="Adopted Album")},
    )
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="adopt-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert yt.download_calls == []  # never redownloaded
    assert yt.attempts == {}
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.notifier.calls == []
    assert root_result.new_songs == []
    assert root_result.log_lines == []
    # The adopted untracked file is new to the ledger: one explicit-file scan
    # with -S; no full-root sweep and no other file.
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[0], (adopted_rel,), True)
    ]
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 1
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_new_files == 1
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 1
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.integrity == "ok"

    outcome = root_result.outcomes[0]
    assert outcome.video_id == "VADOPT"
    assert outcome.outcome is OutcomeKind.SKIPPED
    assert outcome.reason == "already_present"
    assert outcome.relative_path == adopted_rel
    notes = "\n".join(root_result.maintenance.notes)
    assert f"adopted untracked tagged file(s): VADOPT->{adopted_rel}" in notes

    # Adopted file was not retagged, moved or rewritten.
    assert file_fingerprint(root / adopted_rel) == fingerprint_before
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VADOPT")
        assert item.state is ItemState.READY
        local = store.get_local_file("VADOPT")
        assert local is not None
        assert local.relative_path == adopted_rel
        assert local.format == "opus"
        assert local.size_bytes == fingerprint_before["size"]
        assert local.mtime_ns == fingerprint_before["mtime_ns"]
        assert local.artwork_embedded is False
        assert local.artwork_source == "none"
        ledger = store.list_replaygain_files()
        assert [(r.relative_path, r.status) for r in ledger] == [(adopted_rel, "ok")]
        assert ledger[0].size_bytes == fingerprint_before["size"]
        assert ledger[0].mtime_ns == fingerprint_before["mtime_ns"]
        assert ledger[0].last_error is None

    assert len(root_result.playlists) == 1
    assert root_result.playlists[0]["filename"] == "Discovery Mix.m3u8"
    assert root_result.playlists[0]["included_video_ids"] == ["VADOPT"]
    assert root_result.playlists[0]["omitted"] == 0
    assert (root / "playlists" / "Discovery Mix.m3u8").read_text(encoding="utf-8") == expected_playlist(
        "Discovery Mix", [(adopted_rel, "Adopted Artist - Adopted Song", 95)]
    )


# ---------------------------------------------------------------------------
# 8. Same-title different-video collision -> deterministic suffix, both kept
# ---------------------------------------------------------------------------


def test_same_title_different_video_collision_keeps_both_with_suffix(tmp_path: Path) -> None:
    root = tmp_path / "library-collision"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLdoubles"
    listing = playlist_listing(
        "PLdoubles", "Doubles", [listed("D1", "Same Song"), listed("D2", "Same Song")], url=url
    )
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing},
        infos={
            "D1": make_info("D1", "Same Song", artist="Same Artist", album="Same Album"),
            "D2": make_info("D2", "Same Song", artist="Same Artist", album="Same Album"),
        },
    )
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])

    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="collision-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    root_result = first.roots[0]
    assert root_result.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["D1", "D2"]
    rel1 = "Same Artist/Same Album/Same Artist - Same Song.opus"
    rel2 = "Same Artist/Same Album/Same Artist - Same Song (2).opus"
    assert naming.build_relative_path("Same Song", "Same Album", ("Same Artist",)) == rel1
    assert naming.with_collision_suffix(rel1, 2) == rel2
    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["D1"].outcome is OutcomeKind.SAVED
    assert outcomes["D2"].outcome is OutcomeKind.SAVED
    assert outcomes["D1"].relative_path == rel1
    assert outcomes["D2"].relative_path == rel2

    # Both files retained and carrying their own YouTube id; no overwrite.
    assert (root / rel1).is_file() and (root / rel2).is_file()
    info1 = fake_audio_info(root / rel1)
    info2 = fake_audio_info(root / rel2)
    assert (info1.youtube_id, info2.youtube_id) == ("D1", "D2")
    assert (root / rel1).read_bytes() != (root / rel2).read_bytes()
    fp1 = file_fingerprint(root / rel1)
    fp2 = file_fingerprint(root / rel2)

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_local_file("D1").relative_path == rel1
        assert store.get_local_file("D2").relative_path == rel2
        assert store.get_item("D1").state is ItemState.READY
        assert store.get_item("D2").state is ItemState.READY
        assert len(store.list_local_files()) == 2

    assert root_result.playlists[0]["included_video_ids"] == ["D1", "D2"]
    assert root_result.playlists[0]["included"] == 2
    assert root_result.playlists[0]["omitted"] == 0
    assert (root / "playlists" / "Doubles.m3u8").read_text(encoding="utf-8") == expected_playlist(
        "Doubles",
        [(rel1, "Same Artist - Same Song", 120), (rel2, "Same Artist - Same Song", 120)],
    )
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 2 songs"
    assert fx.notifier.calls[0]["body"] == (
        "1. Same Artist – Same Song\n2. Same Artist – Same Song"
    )
    assert root_result.new_songs == ["Same Artist – Same Song", "Same Artist – Same Song"]

    # Repeating the same two videos must resolve to the same frozen paths.
    clock.advance(minutes=1)
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="collision-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    assert yt.download_calls == []
    assert fx.notifier.calls == []
    assert {o.video_id: o.reason for o in second.roots[0].outcomes} == {
        "D1": "already_present",
        "D2": "already_present",
    }
    assert second.roots[0].playlists[0]["status"] == "unchanged"
    assert file_fingerprint(root / rel1) == fp1
    assert file_fingerprint(root / rel2) == fp2


# ---------------------------------------------------------------------------
# 9. Root without urls.txt: no downloads, still rsgain + maintenance
# ---------------------------------------------------------------------------


def test_root_without_urls_skips_downloads_but_runs_replaygain_and_maintenance(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-no-urls"
    root.mkdir()
    adopted_rel = "Misc/Keep.opus"
    write_fake_audio(root / adopted_rel, "VEXIST", title="Keep Me", artists=("Keeper",), album="Kept")
    fingerprint_before = file_fingerprint(root / adopted_rel)
    (root / "Misc" / "random.bin").write_bytes(b"not audio")
    yt = FakeYtMusic()  # no sources at all
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="no-urls-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert yt.inspect_calls == []
    assert yt.download_calls == []
    assert yt.attempts == {}
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.notifier.calls == []
    assert fx.sleeps == []
    assert root_result.new_songs == []
    assert root_result.log_lines == []
    assert root_result.outcomes == []
    assert root_result.source_results == []
    assert root_result.playlists == []
    assert not (root / "playlists").exists()

    # ReplayGain + integrity + reconciliation still ran: the adopted untracked
    # file is new to the ledger and is scanned with -S; no full-root sweep.
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 1
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_new_files == 1
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 1
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.integrity == "ok"
    assert root_result.maintenance.reconciled is True
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[0], (adopted_rel,), True)
    ]
    notes = "\n".join(root_result.maintenance.notes)
    assert f"adopted untracked tagged file(s): VEXIST->{adopted_rel}" in notes
    assert "ReplayGain incremental: scanned 1 file(s) (1 new, 0 changed); 0 already up to date" in notes
    assert (root / ".ytm-sync" / "runs" / "no-urls-run.json").is_file()
    assert (root / "current.log").read_bytes() == session_log(clock.current, [])
    assert not (root / "last.log").exists()
    assert file_fingerprint(root / adopted_rel) == fingerprint_before

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VEXIST")
        assert item.state is ItemState.READY
        local = store.get_local_file("VEXIST")
        assert local is not None and local.relative_path == adopted_rel
        assert store.list_sources() == []
        assert store.legacy_imported is not None
        ledger = store.list_replaygain_files()
        assert [(r.relative_path, r.status) for r in ledger] == [(adopted_rel, "ok")]
        assert ledger[0].size_bytes == fingerprint_before["size"]
        assert ledger[0].mtime_ns == fingerprint_before["mtime_ns"]


# ---------------------------------------------------------------------------
# 10. One root failing (missing root) does not stop later valid roots
# ---------------------------------------------------------------------------


def test_missing_root_failure_does_not_stop_later_valid_root(tmp_path: Path) -> None:
    missing_root = tmp_path / "does-not-exist"
    valid_root = tmp_path / "valid-root"
    valid_root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLvalid"
    listing = playlist_listing("PLvalid", "Valid Mix", [listed("V1", "Valid Song")], url=url)
    (valid_root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(sources={url: listing}, infos={"V1": make_info("V1", "Valid Song")})
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([missing_root, valid_root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="multi-root")

    assert result.exit_code == EXIT_ROOT_FAILURE, result.to_dict()
    assert len(result.roots) == 2

    failed = result.roots[0]
    assert Path(failed.root) == missing_root.resolve()
    assert failed.exit_code == EXIT_ROOT_FAILURE
    assert failed.skipped_reason == ""
    assert len(failed.errors) == 1
    assert "does not exist" in failed.errors[0]
    assert failed.outcomes == []
    assert failed.playlists == []
    assert not missing_root.exists()  # nothing was created for the missing root
    assert not (missing_root / ".ytm-sync").exists()

    valid = result.roots[1]
    assert Path(valid.root) == valid_root.resolve()
    assert valid.exit_code == EXIT_OK, valid.to_dict()
    assert valid.errors == []
    assert valid.maintenance.replaygain == "ok"
    assert valid.maintenance.replaygain_mode == "incremental"
    assert valid.maintenance.replaygain_total_files == 1
    assert valid.maintenance.replaygain_candidates == 1
    assert valid.maintenance.replaygain_new_files == 1
    assert valid.maintenance.replaygain_processed == 1
    assert valid.maintenance.integrity == "ok"
    outcome = valid.outcomes[0]
    assert outcome.video_id == "V1"
    assert outcome.outcome is OutcomeKind.SAVED
    rel = "Artist A/Album A/Artist A - Valid Song.opus"
    assert outcome.relative_path == rel
    assert (valid_root / rel).is_file()
    assert (valid_root / "playlists" / "Valid Mix.m3u8").is_file()
    assert valid.new_songs == ["Artist A – Valid Song"]

    # External work happened only for the valid root.
    assert yt.inspect_calls == [url]
    assert [c["video_id"] for c in yt.download_calls] == ["V1"]
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[1], (rel,), True)
    ]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"


def test_replaygain_failure_in_first_root_is_isolated_and_later_root_still_runs(
    tmp_path: Path,
) -> None:
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    root_a.mkdir()
    root_b.mkdir()
    # One external audio file per root so full mode actually runs rsgain.
    write_fake_audio(
        root_a / "external-a.opus", "EXTA", title="External A", artists=("External",), album="External"
    )
    write_fake_audio(
        root_b / "external-b.opus", "EXTB", title="External B", artists=("External",), album="External"
    )
    fingerprint_b = file_fingerprint(root_b / "external-b.opus")
    yt = FakeYtMusic()
    rsgain = FakeRsgain(failures=[RuntimeError("rsgain exploded")])
    fx = Fakes(ytmusic=yt, rsgain=rsgain)
    clock = FakeClock()
    # Full-root mode: rsgain easy runs once per root and failure is isolated per
    # root; the failed root's ledger is left unchanged for retry.
    settings = make_settings([root_a, root_b], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full"})

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-failure")

    assert result.exit_code == EXIT_MAINTENANCE_FAILURE, result.to_dict()
    first, second = result.roots
    assert first.exit_code == EXIT_MAINTENANCE_FAILURE
    assert first.maintenance.replaygain == "failed"
    assert first.maintenance.replaygain_mode == "full"
    assert first.maintenance.replaygain_total_files == 1
    assert first.maintenance.replaygain_candidates == 1
    assert first.maintenance.replaygain_processed == 0
    assert first.maintenance.replaygain_failed_files == 0
    assert first.maintenance.replaygain_pruned == 0
    assert "rsgain exploded" in first.maintenance.replaygain_error
    assert "full ReplayGain sweep failed; the ReplayGain ledger was left unchanged for retry" in "\n".join(
        first.maintenance.notes
    )
    assert first.errors == []
    assert first.maintenance.integrity == "ok"
    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.errors == []
    assert second.maintenance.replaygain == "ok"
    assert second.maintenance.replaygain_mode == "full"
    assert second.maintenance.replaygain_total_files == 1
    assert second.maintenance.replaygain_candidates == 1
    assert second.maintenance.replaygain_processed == 1
    assert second.maintenance.replaygain_failed_files == 0
    assert second.maintenance.replaygain_pruned == 0
    assert second.maintenance.replaygain_error == ""
    assert second.maintenance.integrity == "ok"
    # Full mode: one whole-root run per root, never explicit-file scans.
    assert [(c.root, c.skip_existing) for c in fx.rsgain.full_calls] == [
        (settings.roots[0], True),
        (settings.roots[1], True),
    ]
    assert fx.rsgain.file_calls == []
    assert fx.notifier.calls == []
    # Both roots still got their state database, session log and run record.
    for root in (root_a, root_b):
        assert (root / ".ytm-sync" / "state.sqlite3").is_file()
        assert (root / "current.log").is_file()
        assert (root / ".ytm-sync" / "runs" / "rg-failure.json").is_file()
    # The failed root's ledger was left unchanged (empty); the successful root's
    # ledger was refreshed with post-run fingerprints.
    with StateStore.open(root_a, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.list_replaygain_files() == []
    with StateStore.open(root_b, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        rows = store.list_replaygain_files()
        assert [(r.relative_path, r.status) for r in rows] == [("external-b.opus", "ok")]
        assert rows[0].size_bytes == fingerprint_b["size"]
        assert rows[0].mtime_ns == fingerprint_b["mtime_ns"]
        assert rows[0].last_error is None


# ---------------------------------------------------------------------------
# 11. Real ffmpeg + mutagen audio pipeline (fake YouTube/MB/artwork/rsgain/ntfy)
# ---------------------------------------------------------------------------


def test_real_audio_pipeline_encodes_tags_embeds_artwork_and_playlists(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed in this environment")

    from PIL import Image
    from mutagen.oggopus import OggOpus

    import base64

    from ytm_sync.adapters.audio import encode_opus, read_audio_info, tag_opus

    root = tmp_path / "library-real"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLreal"
    listing = playlist_listing("PLreal", "Real Mix", [listed("R1", "Real Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing},
        infos={
            "R1": make_info(
                "R1",
                "Real Song",
                artist="Real Artist",
                album="Real Album",
                genre="Pop",
                release_date="2022-03-04",
            )
        },
    )
    cover_buffer = io.BytesIO()
    Image.new("RGB", (12, 12), (40, 120, 200)).save(cover_buffer, format="JPEG")
    artwork = Artwork(cover_buffer.getvalue(), "image/jpeg", "youtube_thumbnail")
    real_encoder_calls: list[tuple[Path, Path]] = []
    real_tagger_calls: list[Path] = []

    def counting_encoder(source, destination, *, ffmpeg_bin="ffmpeg", timeout=180.0):
        real_encoder_calls.append((Path(source), Path(destination)))
        encode_opus(source, destination, ffmpeg_bin=ffmpeg_bin, timeout=timeout)

    def counting_tagger(path, metadata, artwork=None):
        real_tagger_calls.append(Path(path))
        tag_opus(path, metadata, artwork)

    fx = Fakes(
        ytmusic=yt,
        real_audio=True,
        encoder=counting_encoder,
        tagger=counting_tagger,
        artwork_resolver=FakeArtworkResolver(artwork=artwork),
    )
    clock = FakeClock()
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="real-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["R1"]
    assert len(real_encoder_calls) == 1
    assert len(real_tagger_calls) == 1
    assert real_encoder_calls[0][0].suffix == ".wav"
    assert real_encoder_calls[0][1].name == "ytm-sync-staged.opus"
    assert len(fx.artwork_resolver.calls) == 1
    assert fx.artwork_resolver.calls[0]["mb_release_id"] == ""
    assert fx.musicbrainz.calls == []
    # Real Opus file, first pass, no ledger: one explicit-file incremental scan
    # with -S; no full-root sweep.  The fake rsgain is non-mutating, so the real
    # Opus stream/tags stay intact for the real audio reader below.
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[0], ("Real Artist/Real Album/Real Artist - Real Song.opus",), True)
    ]
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 1
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_new_files == 1
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 1
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.replaygain_pruned == 0
    assert root_result.maintenance.integrity == "ok"

    rel = "Real Artist/Real Album/Real Artist - Real Song.opus"
    outcome = root_result.outcomes[0]
    assert outcome.outcome is OutcomeKind.SAVED
    assert outcome.relative_path == rel
    dest = root / rel
    assert dest.is_file() and dest.stat().st_size > 0

    # Real embedded tags read back through the real audio adapter and mutagen.
    info = read_audio_info(dest)
    assert info.readable is True
    assert info.youtube_id == "R1"
    assert info.title == "Real Song"
    assert info.artists == ("Real Artist",)
    assert info.has_artwork is True
    assert info.duration_seconds >= 0
    tags = OggOpus(dest).tags
    assert tags["title"] == ["Real Song"]
    assert tags["artist"] == ["Real Artist"]
    assert tags["album"] == ["Real Album"]
    assert tags["albumartist"] == ["Real Artist"]
    assert tags["date"] == ["2022-03-04"]
    assert tags["genre"] == ["Pop"]
    assert tags["youtube_id"] == ["R1"]
    assert tags["youtube_channel_id"] == ["UCtestchannel"]
    assert tags["youtube_playlist_id"] == ["PLreal"]
    assert tags["comment"] == ["https://www.youtube.com/watch?v=R1"]
    pictures = list(tags["metadata_block_picture"])
    assert len(pictures) == 1
    raw_picture = base64.b64decode(pictures[0])
    assert b"image/jpeg" in raw_picture
    assert artwork.data in raw_picture  # the actual fake-returned cover bytes were embedded
    assert b"Cover" in raw_picture
    assert "encoder" in tags  # ffmpeg/libopus wrote the stream

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("R1")
        assert item.state is ItemState.READY
        local = store.get_local_file("R1")
        assert local is not None
        assert local.relative_path == rel
        assert local.format == "opus"
        assert local.size_bytes == dest.stat().st_size
        assert local.mtime_ns == dest.stat().st_mtime_ns
        assert local.artwork_embedded is True
        assert local.artwork_source == "youtube_thumbnail"
        assert local.published_at == clock.current
        ledger = store.list_replaygain_files()
        assert [(r.relative_path, r.status) for r in ledger] == [(rel, "ok")]
        assert ledger[0].size_bytes == dest.stat().st_size
        assert ledger[0].mtime_ns == dest.stat().st_mtime_ns
        assert ledger[0].last_error is None

    # Playlist rendered from the real encoded/tagged file (tags read for EXTINF).
    playlist_text = (root / "playlists" / "Real Mix.m3u8").read_text(encoding="utf-8")
    assert playlist_text.startswith("#EXTM3U\n#PLAYLIST:Real Mix\n\n")
    assert f"../{rel}\n" in playlist_text
    assert "\n#EXTINF:" in playlist_text
    assert ",Real Artist - Real Song\n" in playlist_text
    assert root_result.playlists[0]["included_video_ids"] == ["R1"]
    assert root_result.playlists[0]["included"] == 1
    assert root_result.playlists[0]["omitted"] == 0

    assert root_result.new_songs == ["Real Artist – Real Song"]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert fx.notifier.calls[0]["body"] == "1. Real Artist – Real Song"

    # Raw download + encoded staging artifacts were removed with the staging dir.
    assert list((root / ".ytm-sync").rglob("*.wav")) == []
    assert list((root / ".ytm-sync").rglob("*staged*")) == []
    work_dir = root / ".ytm-sync" / "work"
    assert not work_dir.exists() or list(work_dir.rglob("*")) == []
    # Real audio file was moved (not copied): destination exists, no stray raw.
    assert len(list(root.rglob("*.wav"))) == 0

    # Second pass: no re-encode/re-tag, real tags are read for the skip check.
    clock.advance(minutes=2)
    fingerprint = file_fingerprint(dest)
    encoder_calls = len(real_encoder_calls)
    tagger_calls = len(real_tagger_calls)
    rsgain_invocations = fx.rsgain.invocation_count
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="real-run-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    assert yt.download_calls == []
    # Up to date: rsgain is not invoked again on the second pass.
    assert fx.rsgain.invocation_count == rsgain_invocations == 1
    assert fx.rsgain.full_calls == []
    assert len(fx.rsgain.file_calls) == 1
    assert second.roots[0].maintenance.replaygain == "ok"
    assert second.roots[0].maintenance.replaygain_mode == "incremental"
    assert second.roots[0].maintenance.replaygain_total_files == 1
    assert second.roots[0].maintenance.replaygain_candidates == 0
    assert second.roots[0].maintenance.replaygain_new_files == 0
    assert second.roots[0].maintenance.replaygain_changed_files == 0
    assert second.roots[0].maintenance.replaygain_processed == 0
    assert second.roots[0].maintenance.replaygain_failed_files == 0
    assert len(real_encoder_calls) == encoder_calls
    assert len(real_tagger_calls) == tagger_calls
    assert fx.notifier.calls == []
    assert second.roots[0].outcomes[0].reason == "already_present"
    assert second.roots[0].playlists[0]["status"] == "unchanged"
    assert file_fingerprint(dest) == fingerprint
