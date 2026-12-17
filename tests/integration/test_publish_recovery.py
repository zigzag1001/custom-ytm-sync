"""Publish-journal crash recovery and collision-safety integration tests.

The journal is the write-ahead record written just before a staged Opus file is
linked into the visible library.  Recovery runs at the start of every sync
pass and must:

* finalize a journaled destination only when it is a regular file whose
  embedded ``youtube_id`` matches the journal;
* never claim, tag, overwrite or otherwise touch a foreign/unreadable file;
* discard a journal whose destination is absent (and never leave the item
  ``ready``);
* never resurrect a tombstoned item from a stale journal; and
* never overwrite an existing file when publishing a new download (use a
  deterministic collision suffix instead).
"""

from __future__ import annotations

from pathlib import Path

from fakes import (
    FakeClock,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    file_fingerprint,
    listed,
    make_info,
    make_settings,
    playlist_listing,
    write_fake_audio,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.exit_codes import EXIT_OK
from ytm_sync.models import ItemState, LocalFile, OutcomeKind
from ytm_sync.services.sync import run_sync


def expected_playlist(title: str, tracks: list[tuple[str, str, int]]) -> str:
    lines = ["#EXTM3U", f"#PLAYLIST:{title}", ""]
    for rel, display, seconds in tracks:
        lines.append(f"#EXTINF:{seconds},{display}")
        lines.append(f"../{rel}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Matching destination -> recovery finalizes the item
# ---------------------------------------------------------------------------


def test_journal_matching_destination_embedded_id_is_finalized(tmp_path: Path) -> None:
    root = tmp_path / "library-recover"
    root.mkdir()
    rel = "Artist A/Album A/Artist A - Recovered Song.opus"
    write_fake_audio(
        root / rel,
        "VREC",
        title="Recovered Song",
        artists=("Artist A",),
        album="Album A",
        duration_seconds=77,
        has_artwork=True,
    )
    fingerprint_before = file_fingerprint(root / rel)
    clock = FakeClock()

    with StateStore.open(root, read_only=False, clock=clock) as store:
        # Crash window: file linked into the library + journal written, but
        # record_ready never committed (no item/local file yet).
        store.record_publish_journal("VREC", rel, "crashed-run", now=clock.current)
        assert store.get_item("VREC") is None
        assert store.get_local_file("VREC") is None
        assert [j.video_id for j in store.list_publish_journal()] == ["VREC"]

    yt = FakeYtMusic()  # no sources: nothing should be downloaded or listed
    fx = Fakes(ytmusic=yt)
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="recover-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert root_result.recovered == [
        {"video_id": "VREC", "relative_path": rel, "status": "finalized"}
    ]
    assert root_result.outcomes[0].video_id == "VREC"
    assert root_result.outcomes[0].outcome is OutcomeKind.RECOVERED
    assert root_result.outcomes[0].reason == "publish_journal_recovered"
    assert root_result.outcomes[0].relative_path == rel

    # Recovery reads tags once; it never re-encodes, re-tags, moves or rewrites.
    assert yt.inspect_calls == []
    assert yt.download_calls == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.artwork_resolver.calls == []
    assert file_fingerprint(root / rel) == fingerprint_before

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.list_publish_journal() == []
        item = store.get_item("VREC")
        assert item.state is ItemState.READY
        assert item.attempt_count == 0
        assert item.last_error is None
        local = store.get_local_file("VREC")
        assert local is not None
        assert local.relative_path == rel
        assert local.format == "opus"
        assert local.size_bytes == fingerprint_before["size"]
        assert local.mtime_ns == fingerprint_before["mtime_ns"]
        assert local.artwork_embedded is True
        assert local.artwork_source == "embedded_existing"
        assert store.list_tombstones() == []
        assert len(store.list_local_files()) == 1

    # Finalization is reported like a save: structured log line + digest.
    saved_line = f"Artist A – Recovered Song []  VREC  → {rel}"
    assert root_result.log_lines == [saved_line]
    assert root_result.new_songs == ["Artist A – Recovered Song"]
    current_log = (root / "current.log").read_text(encoding="utf-8")
    assert current_log.splitlines()[0].startswith("# Session started ")
    assert current_log.splitlines()[1:] == [saved_line]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Recovered Song"
    # The recovered file is new to the ReplayGain ledger: one incremental scan
    # with -S (skip_existing=True); no full-root sweep.
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[0], (rel,), True)
    ]
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 1
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_new_files == 1
    assert root_result.maintenance.replaygain_changed_files == 0
    assert root_result.maintenance.replaygain_processed == 1
    assert root_result.maintenance.replaygain_failed_files == 0
    assert root_result.maintenance.integrity == "ok"
    with StateStore.open(root, read_only=True, clock=clock) as store:
        ledger = store.list_replaygain_files()
        assert [r.relative_path for r in ledger] == [rel]
        assert ledger[0].status == "ok"
        assert ledger[0].size_bytes == fingerprint_before["size"]
        assert ledger[0].mtime_ns == fingerprint_before["mtime_ns"]
        assert ledger[0].last_error is None


# ---------------------------------------------------------------------------
# 2. Foreign or unreadable destination -> never claimed, never overwritten
# ---------------------------------------------------------------------------


def test_journal_foreign_or_unreadable_destination_is_not_claimed_or_overwritten(
    tmp_path: Path,
) -> None:
    rel = "Artist A/Album A/Artist A - Clash.opus"
    cases = {
        "tagged-foreign": lambda path: write_fake_audio(
            path, "VOTHER", title="Some Other Video", artists=("Artist A",), album="Album A"
        ),
        "unreadable": lambda path: (
            path.parent.mkdir(parents=True, exist_ok=True),
            path.write_bytes(b"FOREIGN OCCUPANT - NOT AUDIO - DO NOT TOUCH"),
        ),
    }
    for name, make_file in cases.items():
        root = tmp_path / f"library-{name}"
        root.mkdir()
        make_file(root / rel)
        fingerprint_before = file_fingerprint(root / rel)
        clock = FakeClock()

        with StateStore.open(root, read_only=False, clock=clock) as store:
            # The crashed run journaled VTARGET -> rel, but a foreign file now
            # sits at that path (or was there all along).
            store.record_publish_journal("VTARGET", rel, "crashed-run", now=clock.current)

        yt = FakeYtMusic()
        fx = Fakes(ytmusic=yt)
        settings = make_settings([root])

        result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="collision-run")

        assert result.exit_code == EXIT_OK, (name, result.to_dict())
        root_result = result.roots[0]
        assert root_result.errors == []
        assert root_result.recovered == [
            {"video_id": "VTARGET", "relative_path": rel, "status": "collision"}
        ]
        assert not any(o.video_id == "VTARGET" for o in root_result.outcomes)
        assert not any(o.outcome is OutcomeKind.RECOVERED for o in root_result.outcomes)
        notes = "\n".join(root_result.maintenance.notes)
        assert f"publish journal for VTARGET collided with a foreign file at {rel}; file left untouched" in notes

        # The foreign file is untouched (bytes, size, mtime); nothing claimed.
        assert file_fingerprint(root / rel) == fingerprint_before
        with StateStore.open(root, read_only=True, clock=clock) as store:
            assert store.integrity_check() == []
            assert store.list_publish_journal() == []
            assert store.get_item("VTARGET") is None
            assert store.get_local_file("VTARGET") is None
            assert store.list_tombstones() == []
            assert store.get_local_file_by_path(rel) is None or store.get_local_file_by_path(rel).video_id != "VTARGET"
            if name == "tagged-foreign":
                # A readable foreign file with its own youtube_id is adopted as
                # that other video (untouched); it is never claimed as VTARGET.
                other = store.get_item("VOTHER")
                assert other is not None and other.state is ItemState.READY
                other_local = store.get_local_file("VOTHER")
                assert other_local is not None and other_local.relative_path == rel
                assert [lf.video_id for lf in store.list_local_files()] == ["VOTHER"]
            else:
                # Unreadable foreign bytes: nothing adopted, nothing claimed.
                assert store.list_local_files() == []
        # No re-encode/re-tag/artwork call and no "new song" digest.
        assert fx.encoder.calls == []
        assert fx.tagger.calls == []
        assert fx.artwork_resolver.calls == []
        assert yt.download_calls == []
        assert fx.notifier.calls == []
        assert root_result.new_songs == []
        assert (root / "current.log").read_text(encoding="utf-8").splitlines()[1:] == []


# ---------------------------------------------------------------------------
# 3. Absent destination -> journal discarded, item not left ready
# ---------------------------------------------------------------------------


def test_journal_with_absent_destination_is_discarded_and_item_not_left_ready(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-vanished"
    root.mkdir()
    clock = FakeClock()
    rel_ready = "Artist A/Album A/Artist A - Vanished Song.opus"
    rel_orphan = "Artist A/Album A/Artist A - Orphan Journal.opus"

    with StateStore.open(root, read_only=False, clock=clock) as store:
        # VVAN was READY at this path in the DB and the journal was written for a
        # repair/publish, but the destination file does not exist on disk.
        store.record_ready(
            "VVAN",
            LocalFile(
                video_id="VVAN",
                relative_path=rel_ready,
                format="opus",
                size_bytes=123,
                mtime_ns=456,
                tagged_at=clock.current,
                artwork_embedded=False,
                artwork_source="none",
                published_at=clock.current,
            ),
            now=clock.current,
            delete_journal=False,
        )
        store.record_publish_journal("VVAN", rel_ready, "crashed-run", now=clock.current)
        # VABS has only a journal row (no item yet) and no destination file.
        store.record_publish_journal("VABS", rel_orphan, "crashed-run", now=clock.current)
        assert store.get_item("VVAN").state is ItemState.READY
        assert store.get_item("VABS") is None
        assert len(store.list_publish_journal()) == 2
        assert not (root / rel_ready).exists()
        assert not (root / rel_orphan).exists()

    yt = FakeYtMusic()
    fx = Fakes(ytmusic=yt)
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="discard-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    recovered = {entry["video_id"]: entry for entry in root_result.recovered}
    assert recovered == {
        "VABS": {"video_id": "VABS", "relative_path": rel_orphan, "status": "discarded"},
        "VVAN": {"video_id": "VVAN", "relative_path": rel_ready, "status": "discarded"},
    }
    assert not any(o.outcome is OutcomeKind.RECOVERED for o in root_result.outcomes)
    notes = "\n".join(root_result.maintenance.notes)
    assert "publish journal for VVAN had no published file; it will be downloaded again" in notes
    assert "publish journal for VABS had no published file; it will be downloaded again" in notes

    assert not (root / rel_ready).exists()
    assert not (root / rel_orphan).exists()
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.list_publish_journal() == []
        # The formerly READY item is now MISSING, never left ready; its frozen
        # path row is kept so a later sync can repair it to the same path.
        vanished = store.get_item("VVAN")
        assert vanished.state is ItemState.MISSING
        assert store.get_local_file("VVAN").relative_path == rel_ready
        # The orphan journal created no item at all.
        assert store.get_item("VABS") is None
        assert store.get_local_file("VABS") is None
        assert store.list_tombstones() == []
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.notifier.calls == []
    assert root_result.new_songs == []
    assert root_result.log_lines == []
    assert (root / "current.log").read_text(encoding="utf-8").splitlines()[1:] == []

    # No urls.txt: MISSING is not planned this pass; a later pass with the video
    # in a source would repair it to the frozen path (covered in sync e2e).
    assert yt.inspect_calls == []


# ---------------------------------------------------------------------------
# 4. Tombstoned item + stale journal -> never resurrected
# ---------------------------------------------------------------------------


def test_tombstoned_item_with_journal_is_never_resurrected_or_playlisted(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-tombstone-journal"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLtomb"
    rel = "Artist A/Album A/Artist A - Deleted Song.opus"
    write_fake_audio(
        root / rel, "VTOMB", title="Deleted Song", artists=("Artist A",), album="Album A"
    )
    fingerprint_before = file_fingerprint(root / rel)
    clock = FakeClock()

    with StateStore.open(root, read_only=False, clock=clock) as store:
        # Explicit deletion intent is durable; a stale crash journal still
        # points at the physical file whose embedded id matches the video.
        store.record_tombstone(
            "VTOMB", relative_path=rel, reason="navidrome_delete", now=clock.current
        )
        store.record_publish_journal("VTOMB", rel, "crashed-run", now=clock.current)
        assert store.get_item("VTOMB").state is ItemState.TOMBSTONED
        assert store.get_local_file("VTOMB") is None
        assert [j.video_id for j in store.list_publish_journal()] == ["VTOMB"]

    listing = playlist_listing("PLtomb", "Tomb Mix", [listed("VTOMB", "Deleted Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VTOMB": make_info("VTOMB", "Deleted Song", artist="Artist A", album="Album A")},
    )
    fx = Fakes(ytmusic=yt)
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="tomb-journal-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert root_result.recovered == [
        {"video_id": "VTOMB", "relative_path": rel, "status": "tombstoned"}
    ]
    assert not any(o.outcome is OutcomeKind.RECOVERED for o in root_result.outcomes)
    outcomes = {o.video_id: o for o in root_result.outcomes}
    assert outcomes["VTOMB"].outcome is OutcomeKind.TOMBSTONED
    assert outcomes["VTOMB"].reason == "tombstoned"
    assert yt.download_calls == []  # a tombstoned source member is never downloaded
    assert yt.attempts == {}
    assert [c["video_id"] for c in yt.download_calls] == []
    assert len(yt.inspect_calls) == 1
    assert fx.encoder.calls == []
    assert fx.tagger.calls == []
    assert fx.notifier.calls == []
    assert root_result.new_songs == []
    assert root_result.log_lines == []

    # Physical file is left untouched for pending deletion cleanup; not adopted.
    assert file_fingerprint(root / rel) == fingerprint_before
    notes = "\n".join(root_result.maintenance.notes)
    assert f"tombstoned file(s) not adopted: {rel}" in notes

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VTOMB")
        assert item.state is ItemState.TOMBSTONED
        assert store.get_local_file("VTOMB") is None
        tombstone = store.get_tombstone("VTOMB")
        assert tombstone is not None
        assert tombstone.relative_path == rel
        assert tombstone.reason == "navidrome_delete"
        assert store.list_publish_journal() == []
        assert store.list_local_files() == []
        assert len(store.list_tombstones()) == 1

    # Playlist export omits the tombstoned member; header-only file for the
    # still-active source snapshot.
    assert root_result.playlists[0]["status"] == "written"
    assert root_result.playlists[0]["included"] == 0
    assert root_result.playlists[0]["omitted"] == 1
    assert [(e["video_id"], e["reason"]) for e in root_result.playlists[0]["omitted_entries"]] == [
        ("VTOMB", "tombstoned")
    ]
    assert (root / "playlists" / "Tomb Mix.m3u8").read_text(encoding="utf-8") == (
        "#EXTM3U\n#PLAYLIST:Tomb Mix\n"
    )
    # The physical file is still on disk (left for pending deletion cleanup) and
    # is therefore discovered and scanned as a new file; no full sweep.
    assert fx.rsgain.full_calls == []
    assert [(c.root, c.relative_paths, c.skip_existing) for c in fx.rsgain.file_calls] == [
        (settings.roots[0], (rel,), True)
    ]
    assert root_result.maintenance.replaygain == "ok"
    assert root_result.maintenance.replaygain_mode == "incremental"
    assert root_result.maintenance.replaygain_total_files == 1
    assert root_result.maintenance.replaygain_candidates == 1
    assert root_result.maintenance.replaygain_processed == 1


# ---------------------------------------------------------------------------
# 5. Publishing a new download never overwrites a foreign occupant
# ---------------------------------------------------------------------------


def test_new_download_uses_collision_suffix_and_never_overwrites_foreign_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-publish-collision"
    root.mkdir()
    url = "https://www.youtube.com/playlist?list=PLclash"
    base_rel = "Artist A/Album A/Artist A - Clash Song.opus"
    suffix_rel = "Artist A/Album A/Artist A - Clash Song (2).opus"
    foreign_path = root / base_rel
    foreign_path.parent.mkdir(parents=True, exist_ok=True)
    foreign_path.write_bytes(b"FOREIGN OCCUPANT - MUST NEVER BE OVERWRITTEN")
    foreign_before = file_fingerprint(foreign_path)

    listing = playlist_listing("PLclash", "Clash Mix", [listed("VC1", "Clash Song")], url=url)
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    yt = FakeYtMusic(
        sources={url: listing},
        infos={"VC1": make_info("VC1", "Clash Song", artist="Artist A", album="Album A")},
    )
    fx = Fakes(ytmusic=yt)
    clock = FakeClock()
    settings = make_settings([root])

    result = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="clash-run")

    assert result.exit_code == EXIT_OK, result.to_dict()
    root_result = result.roots[0]
    assert root_result.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["VC1"]
    outcome = root_result.outcomes[0]
    assert outcome.video_id == "VC1"
    assert outcome.outcome is OutcomeKind.SAVED
    assert outcome.relative_path == suffix_rel
    # The foreign occupant is untouched; the new track lives at the suffix path.
    assert file_fingerprint(foreign_path) == foreign_before
    assert foreign_path.read_bytes() == b"FOREIGN OCCUPANT - MUST NEVER BE OVERWRITTEN"
    assert (root / suffix_rel).is_file()
    saved_info = fake_audio_info(root / suffix_rel)
    assert saved_info.readable is True and saved_info.youtube_id == "VC1"
    assert fake_audio_info(foreign_path).readable is False

    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("VC1")
        assert item.state is ItemState.READY
        local = store.get_local_file("VC1")
        assert local is not None
        assert local.relative_path == suffix_rel
        assert local.size_bytes == (root / suffix_rel).stat().st_size
        # No local_files row claims the foreign file at the preferred path.
        assert store.get_local_file_by_path(base_rel) is None
        assert len(store.list_local_files()) == 1
        assert store.list_publish_journal() == []

    assert len(root_result.playlists) == 1
    assert root_result.playlists[0]["included_video_ids"] == ["VC1"]
    assert root_result.playlists[0]["included"] == 1
    assert root_result.playlists[0]["omitted"] == 0
    assert (root / "playlists" / "Clash Mix.m3u8").read_text(encoding="utf-8") == expected_playlist(
        "Clash Mix", [(suffix_rel, "Artist A - Clash Song", 120)]
    )
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]
    assert fx.notifier.calls[0]["body"] == "1. Artist A – Clash Song"

    # Second pass: the track is present at the suffix path; the foreign file at
    # the preferred path stays untouched and is not adopted as VC1.
    clock.advance(minutes=1)
    yt.download_calls.clear()
    fx.notifier.calls.clear()
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="clash-run-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    assert yt.download_calls == []
    assert fx.notifier.calls == []
    assert second.roots[0].outcomes[0].outcome is OutcomeKind.SKIPPED
    assert second.roots[0].outcomes[0].reason == "already_present"
    assert second.roots[0].outcomes[0].relative_path == suffix_rel
    assert second.roots[0].playlists[0]["status"] == "unchanged"
    assert file_fingerprint(foreign_path) == foreign_before
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.get_local_file("VC1").relative_path == suffix_rel
        assert store.get_local_file_by_path(base_rel) is None
