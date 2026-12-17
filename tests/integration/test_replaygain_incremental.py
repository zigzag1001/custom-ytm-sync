"""Incremental ReplayGain ledger acceptance tests (schema v2).

The real ``StateStore``, maintenance planner, sync orchestration and rsgain
adapter interface are exercised against ``tmp_path`` libraries; only the
external rsgain process is faked (:class:`FakeRsgain`).  Most tests use
``FakeRsgain(mutate_files=True)`` so a successful scan really changes the
file's size/mtime, which is what makes post-scan ledger fingerprints and
"second pass invokes nothing" meaningful.  The fake simulates ``-S``
(skip-existing) by leaving a fake-tag file alone when the RG marker is already
present, and force-rescans (appends the marker again / bumps mtime) when
``skip_existing=False``.

Coverage map (task-8):
* legacy/no-ledger baseline uses ``skip_existing=True``; old-tool RG-tagged
  files are left untouched; second pass invokes rsgain not at all;
* new downloads are scanned alone; existing files are not re-opened;
* new external files are scanned whether tagged/adopted or foreign/untagged;
  hidden dirs and non-audio files are ignored;
* a changed external file (even one carrying stale RG tags) is force-rescanned
  with ``skip_existing=False``; new + changed are grouped correctly;
* deleted files prune their ledger rows without invoking rsgain;
* read-only plans candidates (``would_run``) or reports up to date (``ok``) with
  zero rsgain calls, zero ledger/state/FS writes and the right planned write;
* a failing batch falls back per file: good files recorded ok, the bad file
  recorded failed (exit 11) and retried next pass without ``-S``; a transient
  batch glitch falls back per file and records all successes;
* full mode runs ``run(root)`` once, marks all discovered files ok with
  post-run fingerprints (verified by a following incremental pass that calls
  nothing), prunes stale rows, and plans a full sweep in read-only;
* ``off`` never invokes rsgain or touches the ledger; and
* the CLI ``sync --full-replaygain`` flag overrides ``YTM_SYNC_REPLAYGAIN_MODE=off``
  for one pass (in-process CLI with fake adapters).
"""

from __future__ import annotations

from pathlib import Path

from fakes import (
    FAKE_REPLAYGAIN_MARKER,
    FakeClock,
    FakeRsgain,
    FakeYtMusic,
    Fakes,
    fake_audio_info,
    file_fingerprint,
    listed,
    make_info,
    make_settings,
    playlist_listing,
    snapshot_diff,
    snapshot_tree,
    write_fake_audio,
)

from ytm_sync.adapters.state import StateStore
from ytm_sync.exit_codes import EXIT_MAINTENANCE_FAILURE, EXIT_OK
from ytm_sync.models import ItemState
from ytm_sync.services.sync import run_sync

BASELINE_NOTE = "ReplayGain incremental: scanned {scanned} file(s) ({new} new, {changed} changed); {up} already up to date"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def scan_shape(rsgain: FakeRsgain) -> list[tuple[tuple[str, ...], bool]]:
    """Return ``[((relative_path, ...), skip_existing), ...]`` for file scans."""

    return [(call.relative_paths, call.skip_existing) for call in rsgain.file_calls]


def ledger(root: Path) -> dict:
    """Read the persisted ReplayGain ledger (read-only snapshot)."""

    with StateStore.open(root, read_only=True) as store:
        return {record.relative_path: record for record in store.list_replaygain_files()}


def file_facts(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns)


def assert_ledger_ok(
    rows: dict,
    root: Path,
    rels: list[str],
    *,
    scanned_at=None,
    scanned_at_by_rel: dict[str, object] | None = None,
) -> None:
    assert sorted(rows) == sorted(rels)
    for rel in rels:
        row = rows[rel]
        assert row.status == "ok", (rel, row)
        assert row.last_error is None
        assert row.size_bytes == (root / rel).stat().st_size
        assert row.mtime_ns == (root / rel).stat().st_mtime_ns
        if scanned_at is not None:
            assert row.scanned_at == scanned_at, (rel, row.scanned_at, scanned_at)
        if scanned_at_by_rel is not None and rel in scanned_at_by_rel:
            assert row.scanned_at == scanned_at_by_rel[rel], (rel, row.scanned_at, scanned_at_by_rel[rel])


def make_fx(*, mutate: bool = True, **rsgain_kwargs) -> tuple[FakeYtMusic, FakeRsgain, Fakes]:
    yt = FakeYtMusic()
    rsgain = FakeRsgain(mutate_files=mutate, **rsgain_kwargs)
    return yt, rsgain, Fakes(ytmusic=yt, rsgain=rsgain)


def write_legacy_existing(root: Path, *, rel: str = "Artist A/Album A/Artist A - Existing.opus", video_id: str = "A", title: str = "Existing") -> str:
    root.mkdir(parents=True, exist_ok=True)
    write_fake_audio(root / rel, video_id, title=title, artists=("Artist A",), album="Album A")
    (root / "downloaded.txt").write_text(f"{video_id}\t{rel}\n", encoding="utf-8")
    return rel


def read_ledger_note(result) -> str:
    return "\n".join(result.roots[0].maintenance.notes)


# ---------------------------------------------------------------------------
# 1. Legacy no-ledger baseline: skip_existing=True, old tags untouched, then
#    second pass invokes rsgain not at all.
# ---------------------------------------------------------------------------


def test_legacy_no_ledger_baseline_uses_skip_existing_then_second_pass_is_noop(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-baseline"
    root.mkdir()
    rel1 = "Artist A/Album A/Artist A - Legacy One.opus"
    rel2 = "Artist A/Album A/Artist A - Legacy Two.opus"
    write_fake_audio(root / rel1, "L1", title="Legacy One", artists=("Artist A",), album="Album A")
    # Model an old-tool file that already carries compatible ReplayGain tags:
    # rsgain -S should skip rewriting it.
    (root / rel1).write_bytes((root / rel1).read_bytes() + FAKE_REPLAYGAIN_MARKER)
    write_fake_audio(root / rel2, "L2", title="Legacy Two", artists=("Artist A",), album="Album A")
    (root / "downloaded.txt").write_text(f"L1\t{rel1}\nL2\t{rel2}\n", encoding="utf-8")
    # Ignored: non-audio file and audio inside a hidden directory.
    (root / "Misc").mkdir()
    (root / "Misc" / "notes.txt").write_text("not audio\n", encoding="utf-8")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "secret.opus").write_bytes(b"hidden audio file")

    fp1_before = file_fingerprint(root / rel1)
    fp2_before = file_fingerprint(root / rel2)
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])  # default incremental + fast discovery
    assert settings.tools.replaygain_discovery == "fast"

    # ---- baseline pass: no ledger -> all discovered audio are new, -S --------
    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-baseline-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_discovery == "fast"
    assert m.replaygain_total_files == 2  # hidden audio + notes.txt ignored
    assert m.replaygain_candidates == 2
    assert m.replaygain_new_files == 2
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 2
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert m.integrity == "ok"
    assert BASELINE_NOTE.format(scanned=2, new=2, changed=0, up=0) in read_ledger_note(first)
    assert yt.inspect_calls == [] and yt.download_calls == []
    assert fx.notifier.calls == []
    # Legacy baseline: explicit-file custom scan, ONE batch, with -S.
    assert rsgain.full_calls == []
    assert scan_shape(rsgain) == [((rel1, rel2), True)]
    assert rsgain.scanned_paths == [root / rel1, root / rel2]

    # Old-tool RG-tagged file was left untouched by -S; untagged file was tagged.
    assert file_fingerprint(root / rel1) == fp1_before  # untouched
    fp2_after = file_fingerprint(root / rel2)
    assert fp2_after != fp2_before
    assert (root / rel2).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    # Fake audio tags stay readable after the simulated tag rewrite.
    assert fake_audio_info(root / rel1).youtube_id == "L1"
    assert fake_audio_info(root / rel2).youtube_id == "L2"

    # Ledger: ok rows with POST-scan facts for both files.
    rows_first = ledger(root)
    assert_ledger_ok(rows_first, root, [rel1, rel2], scanned_at=clock.current)
    assert (rows_first[rel1].size_bytes, rows_first[rel1].mtime_ns) == (
        fp1_before["size"],
        fp1_before["mtime_ns"],
    )
    assert (rows_first[rel2].size_bytes, rows_first[rel2].mtime_ns) == (
        fp2_after["size"],
        fp2_after["mtime_ns"],
    )
    # .hidden/secret.opus was not scanned and has no ledger row.
    assert ".hidden/secret.opus" not in rows_first
    assert all(".hidden" not in path for path in rsgain.scanned_paths[0].parts)

    # ---- second pass: up to date -> ZERO rsgain invocations ------------------
    rsgain.reset()
    clock.advance(minutes=5)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-baseline-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    m2 = rr2.maintenance
    assert m2.replaygain == "ok"
    assert m2.replaygain_mode == "incremental"
    assert m2.replaygain_total_files == 2
    assert m2.replaygain_candidates == 0
    assert m2.replaygain_new_files == 0
    assert m2.replaygain_changed_files == 0
    assert m2.replaygain_processed == 0
    assert m2.replaygain_failed_files == 0
    assert m2.replaygain_pruned == 0
    assert m2.replaygain_error == ""
    assert m2.integrity == "ok"
    assert "ReplayGain up to date: 2 file(s) tracked, 0 scanned" in read_ledger_note(second)
    assert rsgain.full_calls == []
    assert rsgain.file_calls == []
    assert rsgain.invocation_count == 0
    # Ledger and files are unchanged by the up-to-date pass.
    assert ledger(root) == rows_first
    assert file_fingerprint(root / rel1) == fp1_before
    assert file_fingerprint(root / rel2) == fp2_after
    assert fx.notifier.calls == []


# ---------------------------------------------------------------------------
# 2. New download in a later pass: only the newly downloaded file is scanned
# ---------------------------------------------------------------------------


def test_new_download_is_scanned_alone_while_existing_files_stay_untouched(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-new-download"
    rel_a = write_legacy_existing(root)  # "Artist A/Album A/Artist A - Existing.opus"
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])

    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-new-1")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    assert scan_shape(rsgain) == [((rel_a,), True)]
    baseline_time = clock.current
    fp_a = file_fingerprint(root / rel_a)
    rows_before = ledger(root)
    assert_ledger_ok(rows_before, root, [rel_a], scanned_at=baseline_time)

    # ---- a source with a new track appears; A is already present ------------
    url = "https://www.youtube.com/playlist?list=PLfresh"
    rel_n = "Artist A/Album A/Artist A - Brand New.opus"
    yt.infos["N1"] = make_info("N1", "Brand New", artist="Artist A", album="Album A")
    yt.sources[url] = playlist_listing(
        "PLfresh", "Fresh Mix", [listed("A", "Existing"), listed("N1", "Brand New")], url=url
    )
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")
    rsgain.reset()
    clock.advance(minutes=1)

    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-new-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr = second.roots[0]
    assert rr.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    outcomes = {o.video_id: o for o in rr.outcomes}
    assert outcomes["A"].reason == "already_present"
    assert outcomes["N1"].relative_path == rel_n
    assert (root / rel_n).is_file()
    assert rr.new_songs == ["Artist A – Brand New"]
    assert len(fx.notifier.calls) == 1
    assert fx.notifier.calls[0]["title"] == "Downloaded 1 song"
    assert rr.playlists[0]["included_video_ids"] == ["A", "N1"]

    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_total_files == 2
    assert m.replaygain_candidates == 1
    assert m.replaygain_new_files == 1
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 1
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert m.integrity == "ok"
    assert BASELINE_NOTE.format(scanned=1, new=1, changed=0, up=1) in read_ledger_note(second)

    # Only the newly downloaded track was passed to rsgain (new group -> -S).
    assert rsgain.full_calls == []
    assert scan_shape(rsgain) == [((rel_n,), True)]
    assert rsgain.scanned_paths == [root / rel_n]
    # Existing A was neither rewritten nor retagged.
    assert file_fingerprint(root / rel_a) == fp_a
    fp_n = file_fingerprint(root / rel_n)
    assert (root / rel_n).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    assert fake_audio_info(root / rel_n).youtube_id == "N1"

    rows = ledger(root)
    assert_ledger_ok(
        rows,
        root,
        [rel_a, rel_n],
        scanned_at_by_rel={rel_a: baseline_time, rel_n: clock.current},
    )
    # A's row is byte-for-byte the baseline row (not rewritten by the new scan).
    assert rows[rel_a] == rows_before[rel_a]
    assert (rows[rel_n].size_bytes, rows[rel_n].mtime_ns) == (fp_n["size"], fp_n["mtime_ns"])

    # ---- third pass: both up to date, no rsgain call -------------------------
    rsgain.reset()
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-new-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    m3 = third.roots[0].maintenance
    assert m3.replaygain == "ok"
    assert m3.replaygain_total_files == 2
    assert m3.replaygain_candidates == 0
    assert m3.replaygain_processed == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows
    assert file_fingerprint(root / rel_n) == fp_n


# ---------------------------------------------------------------------------
# 3. External untracked files: tagged/adopted and foreign/untagged are scanned
# ---------------------------------------------------------------------------


def test_new_external_tagged_and_foreign_untagged_files_are_both_scanned(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-external-new"
    rel_a = write_legacy_existing(root)
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])

    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-ext-1")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    assert scan_shape(rsgain) == [((rel_a,), True)]
    baseline_time = clock.current
    fp_a = file_fingerprint(root / rel_a)
    rows_before = ledger(root)
    rsgain.reset()
    clock.advance(minutes=2)

    # External additions (not downloaded by ytm-sync):
    #  * tagged file with an embedded YouTube id -> reconciliation adopts it.
    #  * foreign/untagged .opus with a readable-looking but non-fake audio body
    #    -> unreadable to the audio adapter, never adopted/tracked, still audio.
    rel_adopted = "External/Adopted Track.opus"
    write_fake_audio(
        root / rel_adopted,
        "EXTADOPT",
        title="Adopted Track",
        artists=("External Artist",),
        album="External Album",
        duration_seconds=88,
    )
    rel_foreign = "External/foreign-untagged.opus"
    (root / "External").mkdir(parents=True, exist_ok=True)
    (root / rel_foreign).write_bytes(b"foreign untracked audio bytes v1")
    (root / "External" / "cover.jpg").write_bytes(b"not audio at all")
    foreign_before = file_fingerprint(root / rel_foreign)

    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-ext-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr = second.roots[0]
    assert rr.errors == []
    assert yt.download_calls == [] and yt.inspect_calls == []
    assert rr.new_songs == []
    assert fx.notifier.calls == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_total_files == 3  # cover.jpg is not audio
    assert m.replaygain_candidates == 2
    assert m.replaygain_new_files == 2
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 2
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert m.integrity == "ok"
    assert BASELINE_NOTE.format(scanned=2, new=2, changed=0, up=1) in read_ledger_note(second)
    notes = read_ledger_note(second)
    assert f"adopted untracked tagged file(s): EXTADOPT->{rel_adopted}" in notes

    # Both external files are in the same new-file batch with -S; the existing
    # tracked file and the non-audio cover are not scanned.
    assert rsgain.full_calls == []
    assert scan_shape(rsgain) == [((rel_adopted, rel_foreign), True)]
    assert rsgain.scanned_paths == [root / rel_adopted, root / rel_foreign]

    # State: tagged external was adopted as READY; foreign file stays untracked.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        adopted_item = store.get_item("EXTADOPT")
        assert adopted_item is not None and adopted_item.state is ItemState.READY
        adopted_local = store.get_local_file("EXTADOPT")
        assert adopted_local is not None and adopted_local.relative_path == rel_adopted
        assert store.get_local_file_by_path(rel_foreign) is None
        assert store.get_item("A").state is ItemState.READY
        ledger_rows = store.list_replaygain_files()
    rows = {r.relative_path: r for r in ledger_rows}
    assert_ledger_ok(
        rows,
        root,
        [rel_a, rel_adopted, rel_foreign],
        scanned_at_by_rel={
            rel_a: baseline_time,
            rel_adopted: clock.current,
            rel_foreign: clock.current,
        },
    )
    assert rows[rel_a] == rows_before[rel_a]

    # External files were really processed by the fake: tagged file got the RG
    # marker appended (its fake tag still reads), foreign file had only mtime
    # bumped (not a fake-tag file; size stays the same, bytes are preserved).
    assert (root / rel_adopted).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    info = fake_audio_info(root / rel_adopted)
    assert info.readable is True
    assert info.youtube_id == "EXTADOPT"
    assert info.title == "Adopted Track"
    assert info.artists == ("External Artist",)
    assert info.duration_seconds == 88
    foreign_after = file_fingerprint(root / rel_foreign)
    assert (root / rel_foreign).read_bytes() == b"foreign untracked audio bytes v1"
    assert foreign_after["size"] == foreign_before["size"]
    assert foreign_after["mtime_ns"] > foreign_before["mtime_ns"]
    assert fake_audio_info(root / rel_foreign).readable is False
    assert (rows[rel_foreign].size_bytes, rows[rel_foreign].mtime_ns) == (
        foreign_after["size"],
        foreign_after["mtime_ns"],
    )
    assert file_fingerprint(root / rel_a) == fp_a  # A was not touched

    # ---- third pass: all three tracked by ledger -> no rsgain call -----------
    rsgain.reset()
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-ext-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    m3 = third.roots[0].maintenance
    assert m3.replaygain == "ok"
    assert m3.replaygain_total_files == 3
    assert m3.replaygain_candidates == 0
    assert m3.replaygain_processed == 0
    assert m3.replaygain_pruned == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


# ---------------------------------------------------------------------------
# 4. Changed external file is force-rescanned (skip_existing=False), grouped
#    after new files; post-run fingerprints settle so the next pass is a no-op.
# ---------------------------------------------------------------------------


def test_changed_external_file_is_force_rescanned_and_new_files_are_grouped_first(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-external-changed"
    root.mkdir()
    rel_a = write_legacy_existing(root)
    rel_ext = "External/editable.opus"
    (root / "External").mkdir()
    (root / rel_ext).write_bytes(b"external audio v1")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    # An in-place edit of an existing file does not change its directory's
    # mtime; ``safe`` discovery stats known files every pass so the change is
    # detected immediately.  (Fast mode only catches it when the audit is due;
    # that behaviour has dedicated coverage in test_replaygain_discovery.py.)
    settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_DISCOVERY": "safe"})
    assert settings.tools.replaygain_discovery == "safe"

    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-edit-1")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    assert scan_shape(rsgain) == [((rel_a, rel_ext), True)]
    baseline_time = clock.current
    fp_a = file_fingerprint(root / rel_a)
    rows_before = ledger(root)
    assert_ledger_ok(rows_before, root, [rel_a, rel_ext], scanned_at=baseline_time)
    rsgain.reset()
    clock.advance(minutes=3)

    # External file is edited in place (new content AND new mtime).  Its path is
    # already known to the ledger with an older fingerprint.
    edited = b"external audio v2 -- edited content, stale RG tags from v1"
    (root / rel_ext).write_bytes(edited)
    edited_stat = (root / rel_ext).stat()
    # ...and a brand-new external file appears in the same pass.
    rel_new = "External/new.opus"
    (root / rel_new).write_bytes(b"brand new external audio")

    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-edit-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr = second.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_discovery == "safe"
    assert m.replaygain_total_files == 3
    assert m.replaygain_candidates == 2
    assert m.replaygain_new_files == 1
    assert m.replaygain_changed_files == 1
    assert m.replaygain_processed == 2
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert BASELINE_NOTE.format(scanned=2, new=1, changed=1, up=1) in read_ledger_note(second)
    assert rsgain.full_calls == []
    # New group runs first with -S; changed group runs after with skip_existing=False.
    assert scan_shape(rsgain) == [((rel_new,), True), ((rel_ext,), False)]
    # Unchanged A was not passed to rsgain at all.
    assert (root / rel_a) not in rsgain.scanned_paths
    assert len(rsgain.file_calls) == 2
    assert all(call.skip_existing is False for call in rsgain.file_calls if rel_ext in call.relative_paths)

    # The changed external file was force-rescanned: fake bumped its mtime again
    # beyond the edit's mtime; content itself is not modified for non-fake files.
    assert (root / rel_ext).read_bytes() == edited
    after_ext = file_fingerprint(root / rel_ext)
    assert after_ext["size"] == len(edited)
    assert after_ext["mtime_ns"] > edited_stat.st_mtime_ns
    after_new = file_fingerprint(root / rel_new)
    assert after_new["mtime_ns"] > 0
    assert file_fingerprint(root / rel_a) == fp_a

    rows = ledger(root)
    assert_ledger_ok(
        rows,
        root,
        [rel_a, rel_ext, rel_new],
        scanned_at_by_rel={rel_a: baseline_time, rel_ext: clock.current, rel_new: clock.current},
    )
    assert rows[rel_a] == rows_before[rel_a]
    # Post-scan (not pre-scan) facts were recorded for the changed file: the
    # ledger matches the file after rsgain's mtime bump.
    assert (rows[rel_ext].size_bytes, rows[rel_ext].mtime_ns) == (
        after_ext["size"],
        after_ext["mtime_ns"],
    )
    assert rows[rel_ext].mtime_ns != edited_stat.st_mtime_ns
    assert (rows[rel_new].size_bytes, rows[rel_new].mtime_ns) == (
        after_new["size"],
        after_new["mtime_ns"],
    )

    # ---- third pass: everything settled -> no rsgain call --------------------
    rsgain.reset()
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-edit-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    m3 = third.roots[0].maintenance
    assert m3.replaygain == "ok"
    assert m3.replaygain_total_files == 3
    assert m3.replaygain_candidates == 0
    assert m3.replaygain_new_files == 0
    assert m3.replaygain_changed_files == 0
    assert m3.replaygain_processed == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows
    assert file_fingerprint(root / rel_ext) == after_ext
    assert file_fingerprint(root / rel_new) == after_new


# ---------------------------------------------------------------------------
# 5. Deleted files prune their ledger rows; pruning alone does not call rsgain
# ---------------------------------------------------------------------------


def test_deleted_files_are_pruned_from_the_ledger_without_calling_rsgain(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-prune"
    root.mkdir()
    rel_a = write_legacy_existing(root)
    rel_keep = "External/keep.opus"
    rel_temp = "External/temp.opus"
    (root / "External").mkdir()
    (root / rel_keep).write_bytes(b"external keep audio")
    (root / rel_temp).write_bytes(b"external temp audio")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])

    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-prune-1")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    assert scan_shape(rsgain) == [((rel_a, rel_keep, rel_temp), True)]
    baseline_time = clock.current
    rows_before = ledger(root)
    assert_ledger_ok(rows_before, root, [rel_a, rel_keep, rel_temp], scanned_at=baseline_time)
    fp_keep = file_fingerprint(root / rel_keep)
    rsgain.reset()
    clock.advance(minutes=4)

    # A tracked file and an external file disappear; keep.opus remains unchanged.
    (root / rel_a).unlink()
    (root / rel_temp).unlink()

    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-prune-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr = second.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_total_files == 1
    assert m.replaygain_candidates == 0
    assert m.replaygain_new_files == 0
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 0
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 2
    assert m.replaygain_error == ""
    assert m.integrity == "ok"
    notes = read_ledger_note(second)
    assert "ReplayGain up to date: 1 file(s) tracked, 0 scanned" in notes
    assert "pruned 2 stale ReplayGain ledger row(s)" in notes
    assert "tracked file(s) missing (will be repaired): A (" + rel_a + ")" in notes

    # Pruning alone never invokes rsgain (no full call, no explicit-file call).
    assert rsgain.full_calls == []
    assert rsgain.file_calls == []
    assert rsgain.invocation_count == 0
    assert file_fingerprint(root / rel_keep) == fp_keep

    # Ledger keeps only the surviving file's row (unchanged facts/timestamp).
    rows = ledger(root)
    assert list(rows) == [rel_keep]
    assert rows[rel_keep] == rows_before[rel_keep]
    assert rel_a not in rows and rel_temp not in rows

    # The tracked item is MISSING (not tombstoned) with its frozen path row; a
    # later source pass would repair it.  The external row simply disappeared.
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        item = store.get_item("A")
        assert item is not None and item.state is ItemState.MISSING
        local = store.get_local_file("A")
        assert local is not None and local.relative_path == rel_a
        assert store.list_tombstones() == []

    # ---- next pass: nothing stale, nothing new -> still zero rsgain calls -----
    rsgain.reset()
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-prune-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    m3 = third.roots[0].maintenance
    assert m3.replaygain == "ok"
    assert m3.replaygain_total_files == 1
    assert m3.replaygain_candidates == 0
    assert m3.replaygain_pruned == 0
    assert m3.replaygain_processed == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


# ---------------------------------------------------------------------------
# 6. Read-only planning: up to date -> ok/no write; candidates -> would_run;
#    zero rsgain calls and zero filesystem/ledger/state changes.
# ---------------------------------------------------------------------------


def test_readonly_plans_incremental_candidates_without_calling_rsgain_or_writing_ledger(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-rg-readonly"
    root.mkdir()
    rel_a = write_legacy_existing(root)
    rel_keep = "External/keep.opus"
    (root / "External").mkdir()
    (root / rel_keep).write_bytes(b"external keep audio v1")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])

    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-ro-baseline")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    assert scan_shape(rsgain) == [((rel_a, rel_keep), True)]
    rows_baseline = ledger(root)
    assert_ledger_ok(rows_baseline, root, [rel_a, rel_keep], scanned_at=clock.current)
    rsgain.reset()

    # ``safe`` discovery stats every known audio file, so the in-place edit of
    # keep.opus is planned immediately even though the directory is unchanged.
    ro_settings = make_settings(
        [root],
        env_extra={"YTM_SYNC_READ_ONLY": "1", "YTM_SYNC_REPLAYGAIN_DISCOVERY": "safe"},
    )
    assert ro_settings.read_only is True
    assert ro_settings.tools.replaygain_discovery == "safe"

    # ---- phase A: everything up to date -> ok, no call, no replaygain write ---
    before_a = snapshot_tree(root)
    ro_a = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="rg-ro-1")
    diff_a = snapshot_diff(before_a, snapshot_tree(root))
    assert not diff_a, f"read-only up-to-date pass changed the tree: {diff_a}"
    assert ro_a.exit_code == EXIT_OK, ro_a.to_dict()
    rr_a = ro_a.roots[0]
    assert rr_a.read_only is True
    assert rr_a.errors == []
    m_a = rr_a.maintenance
    assert m_a.replaygain == "ok"
    assert m_a.replaygain_mode == "incremental"
    assert m_a.replaygain_discovery == "safe"
    assert m_a.replaygain_total_files == 2
    assert m_a.replaygain_candidates == 0
    assert m_a.replaygain_new_files == 0
    assert m_a.replaygain_changed_files == 0
    assert m_a.replaygain_processed == 0
    assert m_a.replaygain_failed_files == 0
    assert m_a.replaygain_pruned == 0
    assert m_a.replaygain_error == ""
    assert m_a.integrity == "ok"
    assert "ReplayGain up to date: 2 file(s) tracked, 0 to scan" in read_ledger_note(ro_a)
    assert "replaygain" not in [w.kind for w in rr_a.planned_writes]
    assert rsgain.invocation_count == 0
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert ledger(root) == rows_baseline

    # ---- phase B: one new external file + one changed external file ----------
    rel_new = "External/new.opus"
    (root / rel_new).write_bytes(b"new external audio for readonly plan")
    (root / rel_keep).write_bytes(b"external keep audio v2 -- changed")
    clock.advance(minutes=2)
    before_b = snapshot_tree(root)

    ro_b = run_sync(ro_settings, adapters=fx.adapters(), clock=clock, run_id="rg-ro-2")

    diff_b = snapshot_diff(before_b, snapshot_tree(root))
    assert not diff_b, f"read-only candidate planning changed the tree: {diff_b}"
    assert ro_b.exit_code == EXIT_OK, ro_b.to_dict()
    rr_b = ro_b.roots[0]
    assert rr_b.read_only is True
    assert rr_b.errors == []
    m_b = rr_b.maintenance
    assert m_b.replaygain == "would_run"
    assert m_b.replaygain_mode == "incremental"
    assert m_b.replaygain_discovery == "safe"
    assert m_b.replaygain_total_files == 3
    assert m_b.replaygain_candidates == 2
    assert m_b.replaygain_new_files == 1
    assert m_b.replaygain_changed_files == 1
    assert m_b.replaygain_processed == 0
    assert m_b.replaygain_failed_files == 0
    assert m_b.replaygain_pruned == 0
    assert m_b.replaygain_error == ""
    assert m_b.integrity == "ok"
    assert "would run ReplayGain on 2 file(s): 1 new, 1 changed; 1 up to date" in read_ledger_note(ro_b)

    # No rsgain call at all, and the ledger/state DB/logs/run records are untouched.
    assert rsgain.invocation_count == 0
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert ledger(root) == rows_baseline  # new file absent; keep row still old facts

    # Planned write describes the incremental custom-mode batch; no execution.
    replanned = [w for w in rr_b.planned_writes if w.kind == "replaygain"]
    assert len(replanned) == 1
    write = replanned[0]
    assert write.action == "run"
    assert Path(write.path) == ro_settings.roots[0]
    assert write.detail == "rsgain custom on 2 file(s): 1 new, 1 changed; 1 up to date"
    # Read-only still plans logs/run record/state preview but no downloads.
    kinds = [w.kind for w in rr_b.planned_writes]
    assert "download" not in kinds
    assert kinds.count("log") == 2
    assert kinds.count("run_record") == 1
    assert rr_b.outcomes == []
    assert rr_b.new_songs == []
    assert fx.notifier.calls == []


# ---------------------------------------------------------------------------
# 7. Full mode: one root sweep, ledger refreshed with post-run fingerprints,
#    read-only full plans a sweep, stale rows pruned, incremental afterwards is
#    a no-op.
# ---------------------------------------------------------------------------


def test_full_mode_sweeps_root_once_records_post_run_fingerprints_and_prunes_stale(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-rg-full"
    root.mkdir()
    rel_a = write_legacy_existing(root)
    rel_ext = "External/keep.opus"
    (root / "External").mkdir()
    (root / rel_ext).write_bytes(b"external full-mode audio")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()

    # ---- read-only full with audio -> would_run, no call, no state written ----
    ro_full = make_settings(
        [root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full", "YTM_SYNC_READ_ONLY": "1"}
    )
    assert ro_full.read_only is True and ro_full.tools.replaygain_mode == "full"
    before = snapshot_tree(root)
    ro = run_sync(ro_full, adapters=fx.adapters(), clock=clock, run_id="rg-full-ro")
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"read-only full-mode pass changed the tree: {diff}"
    assert ro.exit_code == EXIT_OK, ro.to_dict()
    rr_ro = ro.roots[0]
    assert rr_ro.read_only is True
    assert rr_ro.errors == []
    m_ro = rr_ro.maintenance
    assert m_ro.replaygain == "would_run"
    assert m_ro.replaygain_mode == "full"
    assert m_ro.replaygain_total_files == 2
    assert m_ro.replaygain_candidates == 2
    assert m_ro.replaygain_new_files == 2
    assert m_ro.replaygain_changed_files == 0
    assert m_ro.replaygain_processed == 0
    assert m_ro.replaygain_failed_files == 0
    assert m_ro.replaygain_pruned == 0
    assert m_ro.replaygain_error == ""
    assert "would run full ReplayGain over 2 audio file(s)" in read_ledger_note(ro)
    ro_writes = [w for w in rr_ro.planned_writes if w.kind == "replaygain"]
    assert len(ro_writes) == 1
    assert ro_writes[0].action == "run"
    assert Path(ro_writes[0].path) == ro_full.roots[0]
    assert ro_writes[0].detail == "rsgain easy -p no_album -S <root> (full sweep; 2 audio file(s))"
    assert rsgain.invocation_count == 0
    assert not (root / ".ytm-sync").exists()  # read-only wrote no state DB at all
    assert ledger(root) == {}

    # ---- full write pass: rsgain easy over the root ONCE; ledger all ok ------
    full_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full"})
    assert full_settings.tools.replaygain_mode == "full"
    rsgain.reset()
    clock.advance(minutes=1)
    fp_a_before = file_fingerprint(root / rel_a)
    fp_ext_before = file_fingerprint(root / rel_ext)

    first = run_sync(full_settings, adapters=fx.adapters(), clock=clock, run_id="rg-full-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "full"
    assert m.replaygain_total_files == 2
    assert m.replaygain_candidates == 2  # full mode: every discovered file is in scope
    assert m.replaygain_new_files == 2
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 2
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert m.integrity == "ok"
    notes = read_ledger_note(first)
    assert "full ReplayGain sweep complete: 2 audio file(s); ledger updated (0 stale row(s) pruned)" in notes
    # Full-root Easy mode: run(root) exactly once, no explicit-file scans.
    assert [(c.root, c.skip_existing) for c in rsgain.full_calls] == [
        (full_settings.roots[0], True)  # full (not full-force): -S keeps existing tags
    ]
    assert rsgain.file_calls == []
    assert rsgain.invocation_count == 1
    assert yt.download_calls == [] and fx.notifier.calls == []

    # Fake full sweep rewrote both files: A (fake-tag) got the RG marker, the
    # external non-fake file had its mtime bumped.
    fp_a_after = file_fingerprint(root / rel_a)
    fp_ext_after = file_fingerprint(root / rel_ext)
    assert (root / rel_a).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    assert fp_a_after != fp_a_before
    assert fp_ext_after["mtime_ns"] > fp_ext_before["mtime_ns"]
    assert (root / rel_ext).read_bytes() == b"external full-mode audio"
    # Ledger holds POST-run fingerprints: they equal the files' facts now.
    rows_full = ledger(root)
    assert_ledger_ok(rows_full, root, [rel_a, rel_ext], scanned_at=clock.current)
    assert (rows_full[rel_a].size_bytes, rows_full[rel_a].mtime_ns) == (
        fp_a_after["size"],
        fp_a_after["mtime_ns"],
    )
    assert (rows_full[rel_ext].size_bytes, rows_full[rel_ext].mtime_ns) == (
        fp_ext_after["size"],
        fp_ext_after["mtime_ns"],
    )

    # ---- incremental pass right after full: post-run fingerprints match -> no call
    inc_settings = make_settings([root])
    assert inc_settings.tools.replaygain_mode == "incremental"
    rsgain.reset()
    clock.advance(minutes=1)
    inc = run_sync(inc_settings, adapters=fx.adapters(), clock=clock, run_id="rg-full-inc")
    assert inc.exit_code == EXIT_OK, inc.to_dict()
    m_inc = inc.roots[0].maintenance
    assert m_inc.replaygain == "ok"
    assert m_inc.replaygain_mode == "incremental"
    assert m_inc.replaygain_total_files == 2
    assert m_inc.replaygain_candidates == 0
    assert m_inc.replaygain_new_files == 0
    assert m_inc.replaygain_changed_files == 0
    assert m_inc.replaygain_processed == 0
    assert m_inc.replaygain_pruned == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows_full

    # ---- second full pass after an external deletion: runs root again + prunes -
    (root / rel_ext).unlink()
    rsgain.reset()
    clock.advance(minutes=1)
    second = run_sync(full_settings, adapters=fx.adapters(), clock=clock, run_id="rg-full-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    m2 = rr2.maintenance
    assert m2.replaygain == "ok"
    assert m2.replaygain_mode == "full"
    assert m2.replaygain_total_files == 1
    assert m2.replaygain_candidates == 1
    assert m2.replaygain_processed == 1
    assert m2.replaygain_failed_files == 0
    assert m2.replaygain_pruned == 1
    assert m2.replaygain_error == ""
    assert "full ReplayGain sweep complete: 1 audio file(s); ledger updated (1 stale row(s) pruned)" in read_ledger_note(second)
    # Full mode always sweeps the root again, even when the ledger is current.
    assert [(c.root, c.skip_existing) for c in rsgain.full_calls] == [
        (full_settings.roots[0], True)
    ]
    assert rsgain.file_calls == []
    rows_second = ledger(root)
    assert list(rows_second) == [rel_a]
    assert_ledger_ok(rows_second, root, [rel_a], scanned_at=clock.current)
    assert file_fingerprint(root / rel_a) == fp_a_after  # already tagged; -S left it alone


# ---------------------------------------------------------------------------
# 8. Batch failure fallback: isolate the bad file, record successes + failure,
#    exit 11; next pass retries only the failed file without -S.
# ---------------------------------------------------------------------------


def test_batch_failure_falls_back_per_file_and_failed_row_retries_without_skip_existing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-rg-failure"
    root.mkdir()
    rel_a = write_legacy_existing(root)  # "Artist A/Album A/Artist A - Existing.opus"
    rel_bad = "External/bad.opus"
    rel_good = "External/good.opus"
    (root / "External").mkdir()
    (root / rel_bad).write_bytes(b"bad external audio bytes")
    (root / rel_good).write_bytes(b"good external audio bytes")
    bad_before = file_fingerprint(root / rel_bad)
    good_before = file_fingerprint(root / rel_good)

    yt, rsgain, fx = make_fx(fail_files={rel_bad})
    clock = FakeClock()
    # Batch size 2: new files sorted [A, bad, good] -> batches [A, bad] (fails)
    # and [good] (succeeds); the failing batch falls back to one file at a time.
    settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_BATCH_SIZE": "2"})
    assert settings.tools.replaygain_batch_size == 2
    first_run_time = clock.current

    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-fail-1")

    assert first.exit_code == EXIT_MAINTENANCE_FAILURE, first.to_dict()
    rr = first.roots[0]
    assert rr.exit_code == EXIT_MAINTENANCE_FAILURE
    assert rr.errors == []  # maintenance failure is reported in maintenance, not errors
    m = rr.maintenance
    assert m.replaygain == "failed"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_total_files == 3
    assert m.replaygain_candidates == 3
    assert m.replaygain_new_files == 3
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 2
    assert m.replaygain_failed_files == 1
    assert m.replaygain_pruned == 0
    assert m.replaygain_error is not None
    assert "ReplayGain failed for 1 file(s)" in m.replaygain_error
    assert f"{rel_bad}: simulated rsgain failure for {rel_bad}" in m.replaygain_error
    assert m.integrity == "ok"
    notes = read_ledger_note(first)
    assert "ReplayGain partial failure: 1 of 3 candidate file(s) failed; failed files stay in the ledger and are retried next sync" in notes

    # Exact invocation sequence: failed batch [A,bad]; per-file fallback A ok,
    # bad failed; then batch [good] ok.  All are new -> skip_existing=True.
    assert rsgain.full_calls == []
    assert scan_shape(rsgain) == [
        ((rel_a, rel_bad), True),
        ((rel_a,), True),
        ((rel_bad,), True),
        ((rel_good,), True),
    ]
    # Good files were really processed; the bad file was not touched.
    assert (root / rel_a).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    fp_a_after = file_fingerprint(root / rel_a)
    fp_good_after = file_fingerprint(root / rel_good)
    assert fp_good_after["mtime_ns"] > good_before["mtime_ns"]
    assert (root / rel_good).read_bytes() == b"good external audio bytes"
    assert file_fingerprint(root / rel_bad) == bad_before
    assert not (root / rel_bad).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)

    # Ledger: successes ok with post-scan facts; bad row failed with error + its
    # unchanged pre-scan facts.  Every candidate gets a row for next-pass retry.
    rows = ledger(root)
    assert sorted(rows) == sorted([rel_a, rel_bad, rel_good])
    assert rows[rel_a].status == "ok" and rows[rel_a].last_error is None
    assert (rows[rel_a].size_bytes, rows[rel_a].mtime_ns) == (fp_a_after["size"], fp_a_after["mtime_ns"])
    assert rows[rel_good].status == "ok" and rows[rel_good].last_error is None
    assert (rows[rel_good].size_bytes, rows[rel_good].mtime_ns) == (
        fp_good_after["size"],
        fp_good_after["mtime_ns"],
    )
    assert rows[rel_bad].status == "failed"
    assert rows[rel_bad].last_error is not None
    assert f"simulated rsgain failure for {rel_bad}" in rows[rel_bad].last_error
    assert (rows[rel_bad].size_bytes, rows[rel_bad].mtime_ns) == (
        bad_before["size"],
        bad_before["mtime_ns"],
    )
    assert all(row.scanned_at == first_run_time for row in rows.values())
    assert fx.notifier.calls == [] and yt.download_calls == []

    # ---- retry pass: only the previously failed file, force-rescan (no -S) ---
    rsgain.fail_files.clear()
    rsgain.reset()
    clock.advance(minutes=5)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-fail-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    rr2 = second.roots[0]
    assert rr2.errors == []
    m2 = rr2.maintenance
    assert m2.replaygain == "ok"
    assert m2.replaygain_mode == "incremental"
    assert m2.replaygain_total_files == 3
    assert m2.replaygain_candidates == 1
    assert m2.replaygain_new_files == 0
    assert m2.replaygain_changed_files == 1  # previously failed => changed/retry group
    assert m2.replaygain_processed == 1
    assert m2.replaygain_failed_files == 0
    assert m2.replaygain_pruned == 0
    assert m2.replaygain_error == ""
    assert BASELINE_NOTE.format(scanned=1, new=0, changed=1, up=2) in read_ledger_note(second)
    assert rsgain.full_calls == []
    # Previously failed -> retried in the changed group with skip_existing=False.
    assert scan_shape(rsgain) == [((rel_bad,), False)]
    assert rsgain.scanned_paths == [root / rel_bad]

    fp_bad_after = file_fingerprint(root / rel_bad)
    assert fp_bad_after["mtime_ns"] > bad_before["mtime_ns"]
    rows2 = ledger(root)
    assert_ledger_ok(
        rows2,
        root,
        [rel_a, rel_bad, rel_good],
        scanned_at_by_rel={
            rel_a: first_run_time,
            rel_bad: clock.current,
            rel_good: first_run_time,
        },
    )
    # The retried row is now ok, error cleared, refreshed to post-scan facts.
    assert rows2[rel_bad].status == "ok"
    assert rows2[rel_bad].last_error is None
    assert (rows2[rel_bad].size_bytes, rows2[rel_bad].mtime_ns) == (
        fp_bad_after["size"],
        fp_bad_after["mtime_ns"],
    )
    # The already-ok rows were not rewritten.
    assert rows2[rel_a] == rows[rel_a]
    assert rows2[rel_good] == rows[rel_good]
    assert fp_a_after == file_fingerprint(root / rel_a)
    assert fp_good_after == file_fingerprint(root / rel_good)

    # ---- third pass: all ok and matching -> no rsgain call --------------------
    rsgain.reset()
    clock.advance(minutes=1)
    third = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-fail-3")
    assert third.exit_code == EXIT_OK, third.to_dict()
    m3 = third.roots[0].maintenance
    assert m3.replaygain == "ok"
    assert m3.replaygain_total_files == 3
    assert m3.replaygain_candidates == 0
    assert m3.replaygain_processed == 0
    assert m3.replaygain_failed_files == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows2


# ---------------------------------------------------------------------------
# 9. Transient batch glitch: fallback per-file succeeds for every file; no
#    failed ledger rows remain.
# ---------------------------------------------------------------------------


def test_transient_batch_failure_falls_back_per_file_and_records_all_successes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library-rg-transient"
    (root / "External").mkdir(parents=True)
    rels = ["External/a.opus", "External/b.opus", "External/c.opus"]
    for index, rel in enumerate(rels):
        (root / rel).write_bytes(f"external audio {index}".encode("ascii"))
    before = {rel: file_fingerprint(root / rel) for rel in rels}

    yt, rsgain, fx = make_fx(
        transient_failures=[RuntimeError("simulated transient rsgain batch glitch")]
    )
    clock = FakeClock()
    settings = make_settings([root])  # default batch size -> one batch of 3

    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-transient-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "ok"
    assert m.replaygain_mode == "incremental"
    assert m.replaygain_total_files == 3
    assert m.replaygain_candidates == 3
    assert m.replaygain_new_files == 3
    assert m.replaygain_changed_files == 0
    assert m.replaygain_processed == 3
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.replaygain_error == ""
    assert BASELINE_NOTE.format(scanned=3, new=3, changed=0, up=0) in read_ledger_note(first)
    # Batch of 3 raised once; per-file fallback retried each and all succeeded.
    assert rsgain.full_calls == []
    assert scan_shape(rsgain) == [
        (tuple(rels), True),
        ((rels[0],), True),
        ((rels[1],), True),
        ((rels[2],), True),
    ]
    rows = ledger(root)
    assert_ledger_ok(rows, root, rels, scanned_at=clock.current)
    for rel in rels:
        after = file_fingerprint(root / rel)
        assert after["mtime_ns"] > before[rel]["mtime_ns"]  # each file really "scanned"
        assert (rows[rel].size_bytes, rows[rel].mtime_ns) == (after["size"], after["mtime_ns"])
        assert (root / rel).read_bytes() == f"external audio {rels.index(rel)}".encode("ascii")
    # Second pass: settled -> no rsgain call.
    rsgain.reset()
    clock.advance(minutes=1)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-transient-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.roots[0].maintenance.replaygain == "ok"
    assert second.roots[0].maintenance.replaygain_candidates == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


# ---------------------------------------------------------------------------
# 10. Mode off: rsgain is never called and the ledger is never touched.
# ---------------------------------------------------------------------------


def test_mode_off_never_invokes_rsgain_and_never_writes_the_ledger(tmp_path: Path) -> None:
    root = tmp_path / "library-rg-off"
    root.mkdir()
    rel_a = write_legacy_existing(root)
    rel_ext = "External/keep.opus"
    (root / "External").mkdir()
    (root / rel_ext).write_bytes(b"external off-mode audio")
    fp_a = file_fingerprint(root / rel_a)
    fp_ext = file_fingerprint(root / rel_ext)
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "off"})
    assert settings.tools.replaygain_mode == "off"

    first = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-off-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    rr = first.roots[0]
    assert rr.errors == []
    m = rr.maintenance
    assert m.replaygain == "disabled"
    assert m.replaygain_mode == "off"
    assert m.replaygain_error == ""
    assert m.replaygain_total_files == 2
    assert m.replaygain_processed == 0
    assert m.replaygain_failed_files == 0
    assert m.replaygain_pruned == 0
    assert m.integrity == "ok"
    assert "ReplayGain disabled (YTM_SYNC_REPLAYGAIN_MODE=off)" in read_ledger_note(first)
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert rsgain.invocation_count == 0
    assert yt.download_calls == [] and fx.notifier.calls == []
    # No file was touched and no ledger row was created.
    assert file_fingerprint(root / rel_a) == fp_a
    assert file_fingerprint(root / rel_ext) == fp_ext
    assert ledger(root) == {}
    assert (root / ".ytm-sync" / "state.sqlite3").is_file()
    with StateStore.open(root, read_only=True, clock=clock) as store:
        assert store.integrity_check() == []
        assert store.get_item("A").state is ItemState.READY

    # A second off pass with a changed file still does nothing (no call, no prune).
    (root / rel_ext).unlink()
    rsgain.reset()
    clock.advance(minutes=1)
    second = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="rg-off-2")
    assert second.exit_code == EXIT_OK, second.to_dict()
    m2 = second.roots[0].maintenance
    assert m2.replaygain == "disabled"
    assert m2.replaygain_mode == "off"
    assert m2.replaygain_total_files == 1
    assert m2.replaygain_candidates == 0
    assert m2.replaygain_processed == 0
    assert m2.replaygain_pruned == 0
    assert rsgain.invocation_count == 0
    assert ledger(root) == {}


# ---------------------------------------------------------------------------
# 11. CLI `sync --full-replaygain` overrides the configured mode for one pass.
#     In-process CLI with fake adapters (no real rsgain/network subprocess).
# ---------------------------------------------------------------------------


def test_cli_full_replaygain_flag_overrides_off_mode_for_one_pass(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import ytm_sync.cli as cli_module
    import ytm_sync.services.sync as sync_module

    root = tmp_path / "library-cli-full"
    root.mkdir()
    rel = "External/cli-track.opus"
    (root / "External").mkdir()
    write_fake_audio(root / rel, "CLI1", title="CLI Track", artists=("CLI Artist",), album="CLI Album")
    fp_before = file_fingerprint(root / rel)

    yt, rsgain, fx = make_fx()
    monkeypatch.setattr(sync_module, "default_adapters", lambda settings: fx.adapters())
    monkeypatch.setattr(cli_module, "load_dotenv_file", lambda *args, **kwargs: None)
    for name in (
        "OUTPUT_DIRS",
        "YTM_SYNC_READ_ONLY",
        "YTM_SYNC_RETRY_MAX_ATTEMPTS",
        "YTM_SYNC_RETRY_BASE_SECONDS",
        "YTM_SYNC_RETRY_MAX_SECONDS",
        "YTM_SYNC_RETRY_JITTER",
        "YTDL_NO_MUSICBRAINZ",
        "NTFY_URL",
        "NAVI_URL",
        "NAVI_PATH_MAP",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YTM_SYNC_ENV_FILE", str(tmp_path / "no-such-env-file.env"))
    monkeypatch.setenv("YTM_SYNC_REPLAYGAIN_MODE", "off")

    # ---- plain `sync` honours the configured off mode: no rsgain call ---------
    rc_off = cli_module.main(["sync", "--root", str(root)])
    out_off = capsys.readouterr().out
    assert rc_off == EXIT_OK, out_off
    assert "Done. exit=0 (success)" in out_off
    assert (
        "replaygain=disabled (off; tracked=1, candidates=0, new=1, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok"
    ) in out_off
    assert rsgain.invocation_count == 0
    assert rsgain.full_calls == [] and rsgain.file_calls == []
    assert ledger(root) == {}
    assert file_fingerprint(root / rel) == fp_before

    # ---- `sync --full-replaygain` overrides off -> one full-root sweep --------
    rsgain.reset()
    rc_full = cli_module.main(["sync", "--full-replaygain", "--root", str(root)])
    out_full = capsys.readouterr().out
    assert rc_full == EXIT_OK, out_full
    assert "Done. exit=0 (success)" in out_full
    assert (
        "replaygain=ok (full; tracked=1, candidates=1, new=1, changed=0, "
        "scanned=1, failed=0, pruned=0) integrity=ok"
    ) in out_full
    assert [(Path(c.root).resolve(), c.skip_existing) for c in rsgain.full_calls] == [
        (root.resolve(), True)
    ]
    assert rsgain.file_calls == []
    assert rsgain.invocation_count == 1

    # Full sweep rewrote the fake-tag file and refreshed the ledger post-run.
    fp_after = file_fingerprint(root / rel)
    assert fp_after != fp_before
    assert (root / rel).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    assert fake_audio_info(root / rel).youtube_id == "CLI1"
    rows = ledger(root)
    assert [(r.relative_path, r.status) for r in rows.values()] == [(rel, "ok")]
    assert (rows[rel].size_bytes, rows[rel].mtime_ns) == (fp_after["size"], fp_after["mtime_ns"])

    # ---- a following plain incremental `sync` is up to date: no rsgain call ---
    rsgain.reset()
    monkeypatch.setenv("YTM_SYNC_REPLAYGAIN_MODE", "incremental")
    rc_inc = cli_module.main(["sync", "--root", str(root)])
    out_inc = capsys.readouterr().out
    assert rc_inc == EXIT_OK, out_inc
    assert (
        "replaygain=ok (incremental; tracked=1, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok"
    ) in out_inc
    assert rsgain.invocation_count == 0
    assert file_fingerprint(root / rel) == fp_after
