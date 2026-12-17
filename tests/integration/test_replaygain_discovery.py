"""Directory-mtime discovery index, full-force ReplayGain and CLI override tests.

Covers the task-9 additions on top of the incremental ledger:

* ``fast`` (default) discovery: unchanged subdirectories reuse cached audio
  fingerprints without statting their files; added/removed directory entries are
  detected immediately via directory mtime; in-place edits of existing files are
  missed until the periodic audit is due and then caught; hints from
  saved/recovered outcomes force ancestor directories to be rescanned even when
  directory mtimes are stale ("network mount" simulation).
* ``safe``: stats known files every pass, so in-place edits are caught
  immediately and ``last_verified_at`` is refreshed.
* ``full``: legacy full walk every pass; never reads or saves the index, clears
  a stale fast/safe index on a write pass, rebuilds it when switching back.
* ``audit_hours=0``: periodic audit disabled; positive audit interval catches
  edits once ``now - last_verified_at >= audit_hours`` (boundary included).
* corrupted/invalid index meta -> safe full-walk fallback and index rebuilt.
* ``full-force`` mode: ``rsgain easy -p no_album <root>`` (NO ``-S``) rewrites
  already-tagged files; ``full`` keeps ``-S`` and leaves them alone; both
  refresh the ledger AND the directory index with post-run facts so a following
  fast incremental pass invokes nothing.  Read-only full/full-force only plan;
  failure leaves the ledger unchanged for retry.
* CLI ``sync --force-replaygain`` overrides ``incremental`` and ``off`` for one
  pass; it is mutually exclusive with ``--full-replaygain`` (config error 12).
* read-only passes never persist ledger/index/last_verified_at; an audit-due
  read-only pass performs the full walk in memory only.

The sync service always rotates/writes ``current.log`` in the root on writable
passes, which changes the ROOT directory's mtime; the index therefore rescans
the root directory every writable pass, while unchanged audio subdirectories
stay cached.  Expected ``dirs_scanned``/``dirs_cached``/``files_statted``
counts below reflect that real behaviour.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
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
from ytm_sync.exit_codes import EXIT_CONFIG_ERROR, EXIT_MAINTENANCE_FAILURE, EXIT_OK
from ytm_sync.services.maintenance import parse_directory_index
from ytm_sync.services.sync import run_sync
from ytm_sync.timeutil import parse_iso

INDEX_KEY = "replaygain_directory_index"
ONE = "External/one.opus"
TWO = "External/two.opus"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def scan_shape(rsgain: FakeRsgain) -> list[tuple[tuple[str, ...], bool]]:
    return [(call.relative_paths, call.skip_existing) for call in rsgain.file_calls]


def full_shape(rsgain: FakeRsgain) -> list[tuple[Path, bool]]:
    return [(call.root, call.skip_existing) for call in rsgain.full_calls]


def ledger(root: Path) -> dict:
    with StateStore.open(root, read_only=True) as store:
        return {record.relative_path: record for record in store.list_replaygain_files()}


def raw_index(root: Path) -> str | None:
    with StateStore.open(root, read_only=True) as store:
        return store.get_meta(INDEX_KEY)


def index_json(root: Path) -> dict:
    raw = raw_index(root)
    assert raw, "expected a persisted replaygain_directory_index"
    return json.loads(raw)


def set_index_meta(root: Path, value: str, now) -> None:
    with StateStore.open(root, read_only=False) as store:
        store.set_meta(INDEX_KEY, value, now=now)


def index_files(data: dict, directory: str = "External") -> dict[str, tuple[int, int]]:
    return {f[0]: (f[1], f[2]) for f in data["dirs"][directory]["files"]}


def facts(root: Path, rel: str) -> tuple[int, int]:
    st = (root / rel).stat()
    return (st.st_size, st.st_mtime_ns)


def m_of(result):
    return result.roots[0].maintenance


def rg_fields(m) -> dict:
    return {
        "status": m.replaygain,
        "mode": m.replaygain_mode,
        "discovery": m.replaygain_discovery,
        "total": m.replaygain_total_files,
        "candidates": m.replaygain_candidates,
        "new": m.replaygain_new_files,
        "changed": m.replaygain_changed_files,
        "processed": m.replaygain_processed,
        "failed": m.replaygain_failed_files,
        "pruned": m.replaygain_pruned,
        "dirs_scanned": m.replaygain_dirs_scanned,
        "dirs_cached": m.replaygain_dirs_cached,
        "files_statted": m.replaygain_files_statted,
    }


def expect_rg(result, **expected) -> None:
    actual = rg_fields(m_of(result))
    for key, value in expected.items():
        assert actual[key] == value, f"{key}: expected {value!r}, got {actual[key]!r}; full={actual}"


def make_fx() -> tuple[FakeYtMusic, FakeRsgain, Fakes]:
    yt = FakeYtMusic()
    rsgain = FakeRsgain(mutate_files=True)
    return yt, rsgain, Fakes(ytmusic=yt, rsgain=rsgain)


def baseline_external_root(tmp_path: Path) -> dict:
    """Root with External/one.opus + External/two.opus; baseline fast sync done."""

    root = tmp_path / "library-discovery"
    ext = root / "External"
    ext.mkdir(parents=True)
    (root / ONE).write_bytes(b"external one v1")
    (root / TWO).write_bytes(b"external two v1")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])
    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="disc-baseline")
    assert res.exit_code == EXIT_OK, res.to_dict()
    expect_rg(
        res,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=2,
        new=2,
        changed=0,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((ONE, TWO), True)]
    assert "ReplayGain incremental: scanned 2 file(s) (2 new, 0 changed); 0 already up to date" in "\n".join(
        m_of(res).notes
    )
    data = index_json(root)
    assert data["version"] == 1
    assert sorted(data["dirs"]) == ["", "External"]
    assert data["dirs"][""]["children"] == ["External"]
    assert data["dirs"][""]["files"] == []
    assert data["dirs"]["External"]["children"] == []
    assert parse_iso(data["last_verified_at"]) == clock.current
    assert index_files(data) == {ONE: facts(root, ONE), TWO: facts(root, TWO)}
    rows = ledger(root)
    assert sorted(rows) == [ONE, TWO]
    for rel in (ONE, TWO):
        assert rows[rel].status == "ok"
        assert (rows[rel].size_bytes, rows[rel].mtime_ns) == facts(root, rel)
        assert index_files(data)[rel] == facts(root, rel)
        assert (root / rel).read_bytes() == (
            b"external one v1" if rel == ONE else b"external two v1"
        )
    rsgain.reset()  # callers measure only invocations of later passes
    return {
        "root": root,
        "yt": yt,
        "rsgain": rsgain,
        "fx": fx,
        "clock": clock,
        "settings": settings,
        "result": res,
        "t0": clock.current,
        "raw": raw_index(root),
        "ledger": rows,
        "facts": {rel: facts(root, rel) for rel in (ONE, TWO)},
    }


def baseline_force_root(tmp_path: Path, name: str = "library-force") -> dict:
    """Root with Music/alpha.opus (tagged) + Music/beta.opus (foreign); baseline done."""

    root = tmp_path / name
    music = root / "Music"
    music.mkdir(parents=True)
    alpha = "Music/alpha.opus"
    beta = "Music/beta.opus"
    write_fake_audio(root / alpha, "ALPHA", title="Alpha", artists=("Artist",), album="Album")
    (root / beta).write_bytes(b"external beta audio bytes")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])
    res = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="force-baseline")
    assert res.exit_code == EXIT_OK, res.to_dict()
    expect_rg(
        res,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=2,
        new=2,
        changed=0,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert scan_shape(rsgain) == [((alpha, beta), True)]
    alpha_bytes = (root / alpha).read_bytes()
    assert alpha_bytes.endswith(FAKE_REPLAYGAIN_MARKER)
    assert not alpha_bytes.endswith(FAKE_REPLAYGAIN_MARKER + FAKE_REPLAYGAIN_MARKER)
    assert fake_audio_info(root / alpha).youtube_id == "ALPHA"
    data = index_json(root)
    assert sorted(data["dirs"]) == ["", "Music"]
    assert parse_iso(data["last_verified_at"]) == clock.current
    assert index_files(data, "Music") == {alpha: facts(root, alpha), beta: facts(root, beta)}
    rows = ledger(root)
    assert sorted(rows) == [alpha, beta]
    for rel in (alpha, beta):
        assert rows[rel].status == "ok"
        assert (rows[rel].size_bytes, rows[rel].mtime_ns) == facts(root, rel)
    rsgain.reset()
    return {
        "root": root,
        "alpha": alpha,
        "beta": beta,
        "yt": yt,
        "rsgain": rsgain,
        "fx": fx,
        "clock": clock,
        "settings": settings,
        "t0": clock.current,
        "alpha_bytes": alpha_bytes,
        "alpha_fp": file_fingerprint(root / alpha),
        "beta_fp": file_fingerprint(root / beta),
        "ledger": rows,
        "raw": raw_index(root),
    }


# ===========================================================================
# Directory discovery modes
# ===========================================================================


def test_fast_discovery_caches_unchanged_subdirs_and_persists_index_in_state_meta(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock, settings, t0 = b["root"], b["rsgain"], b["clock"], b["settings"], b["t0"]
    raw_before = b["raw"]
    ledger_before = b["ledger"]
    ext_before = index_json(root)["dirs"]["External"]
    root_entry_before = index_json(root)["dirs"][""]

    clock.advance(hours=1)
    second = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-cached-2")

    assert second.exit_code == EXIT_OK, second.to_dict()
    # Root directory mtime changes every writable pass (log rotation), so the
    # root is rescanned; External is unchanged -> cached, its audio NOT statted.
    expect_rg(
        second,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert "ReplayGain up to date: 2 file(s) tracked, 0 scanned" in "\n".join(m_of(second).notes)
    assert ledger(root) == ledger_before

    # Index persisted in state meta; the unchanged External entry is untouched,
    # last_verified_at is preserved on a fast cached pass, root mtime refreshed.
    raw_after = raw_index(root)
    assert isinstance(raw_after, str) and raw_after
    data_after = json.loads(raw_after)
    assert data_after["version"] == 1
    assert data_after["dirs"]["External"] == ext_before
    assert data_after["dirs"][""]["files"] == []
    assert data_after["dirs"][""]["children"] == ["External"]
    assert data_after["dirs"][""]["mtime_ns"] == root.stat().st_mtime_ns
    assert data_after["dirs"][""]["mtime_ns"] != root_entry_before["mtime_ns"]
    assert parse_iso(data_after["last_verified_at"]) == t0  # audit clock not advanced
    assert raw_after != raw_before

    # Yet another unchanged pass: still only the root rescanned, zero calls.
    clock.advance(minutes=10)
    third = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-cached-3")
    expect_rg(
        third,
        status="ok",
        candidates=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == ledger_before
    raw_third = raw_index(root)
    assert raw_third is not None and raw_third != raw_after  # root mtime changed again
    assert json.loads(raw_third)["dirs"]["External"] == ext_before
    assert parse_iso(json.loads(raw_third)["last_verified_at"]) == t0


def test_fast_detects_new_external_file_in_existing_dir_immediately(tmp_path: Path) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock, settings = b["root"], b["rsgain"], b["clock"], b["settings"]
    ledger_before = b["ledger"]
    raw_before = b["raw"]
    three = "External/three.opus"
    clock.advance(minutes=5)
    (root / three).write_bytes(b"external three -- brand new in existing dir")

    second = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-new-ext")

    assert second.exit_code == EXIT_OK, second.to_dict()
    assert second.roots[0].errors == []
    # External's mtime changed because an entry was added -> rescanned and all
    # three files statted; the root was rescanned too (log rotation).
    expect_rg(
        second,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=3,
        candidates=1,
        new=1,
        changed=0,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=3,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((three,), True)]
    assert "ReplayGain incremental: scanned 1 file(s) (1 new, 0 changed); 2 already up to date" in "\n".join(
        m_of(second).notes
    )
    # Old files untouched and their ledger rows unchanged; new file scanned.
    for rel in (ONE, TWO):
        assert facts(root, rel) == b["facts"][rel]
        assert ledger(root)[rel] == ledger_before[rel]
    assert (root / three).read_bytes() == b"external three -- brand new in existing dir"
    assert ledger(root)[three].status == "ok"
    assert (ledger(root)[three].size_bytes, ledger(root)[three].mtime_ns) == facts(root, three)

    data = index_json(root)
    assert sorted(data["dirs"]) == ["", "External"]
    assert parse_iso(data["last_verified_at"]) == b["t0"]  # fast does not advance audit clock
    assert index_files(data) == {rel: facts(root, rel) for rel in (ONE, TWO, three)}
    assert raw_index(root) != raw_before
    rows_after_new = ledger(root)

    # Next pass: External is cached again -> nothing statted, zero calls.
    clock.advance(minutes=1)
    rsgain.reset()
    third = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-new-ext-2")
    expect_rg(
        third,
        status="ok",
        total=3,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    rows_after = ledger(root)
    assert rows_after[three] == rows_after_new[three]
    assert rows_after[ONE] == ledger_before[ONE]
    assert rows_after[TWO] == ledger_before[TWO]


def test_fast_misses_inplace_edit_before_audit_and_catches_it_at_audit_boundary(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock, settings, t0 = b["root"], b["rsgain"], b["clock"], b["settings"], b["t0"]
    ledger_before = b["ledger"]
    raw_before = b["raw"]
    cached_ext_mtime = index_json(root)["dirs"]["External"]["mtime_ns"]

    # In-place edit: content/size/mtime change, directory entries unchanged.
    clock.advance(hours=2)
    edited = b"external one v2 -- edited in place with a longer payload"
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    assert (root / "External").stat().st_mtime_ns == cached_ext_mtime

    miss = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-miss")

    assert miss.exit_code == EXIT_OK, miss.to_dict()
    # Fast trusts the unchanged directory: cached old fingerprints are reused,
    # zero per-file stats, zero rsgain calls, edit NOT detected.
    expect_rg(
        miss,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert "ReplayGain up to date: 2 file(s) tracked, 0 scanned" in "\n".join(m_of(miss).notes)
    assert ledger(root) == ledger_before
    # The on-disk file really changed; the ledger/index still hold old facts.
    assert (root / ONE).read_bytes() == edited
    assert ledger_before[ONE].size_bytes != edited_stat.st_size
    assert parse_iso(index_json(root)["last_verified_at"]) == t0  # audit clock unchanged
    assert index_files(index_json(root))[ONE] == b["facts"][ONE]

    # Advance to exactly the 24h audit boundary (t0 + 2h + 22h == t0 + 24h).
    clock.advance(hours=22)
    assert clock.current == t0 + timedelta(hours=24)
    rsgain.reset()
    audit = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-audit")

    assert audit.exit_code == EXIT_OK, audit.to_dict()
    assert audit.roots[0].errors == []
    # Audit due -> full walk of every directory; the in-place edit is now seen
    # and force-rescanned without -S.
    expect_rg(
        audit,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((ONE,), False)]
    assert "ReplayGain incremental: scanned 1 file(s) (0 new, 1 changed); 1 already up to date" in "\n".join(
        m_of(audit).notes
    )
    # Non-fake file: content stays as edited; fake rsgain bumps mtime again.
    assert (root / ONE).read_bytes() == edited
    after_one = facts(root, ONE)
    assert after_one[0] == len(edited)
    assert after_one[1] > edited_stat.st_mtime_ns
    rows = ledger(root)
    assert rows[ONE].status == "ok"
    assert (rows[ONE].size_bytes, rows[ONE].mtime_ns) == after_one
    assert rows[ONE].scanned_at == clock.current
    assert rows[TWO] == ledger_before[TWO]

    data = index_json(root)
    assert parse_iso(data["last_verified_at"]) == clock.current  # full scan refreshes audit clock
    assert index_files(data) == {ONE: after_one, TWO: b["facts"][TWO]}
    assert raw_index(root) != raw_before

    # Audit clock refreshed -> next pass is fast/cached again with zero calls.
    clock.advance(minutes=30)
    rsgain.reset()
    after = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-audit-after")
    expect_rg(
        after,
        status="ok",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    rows_after = ledger(root)
    assert rows_after[ONE] == rows[ONE]
    assert rows_after[TWO] == rows[TWO]
    assert parse_iso(index_json(root)["last_verified_at"]) == rows[ONE].scanned_at


def test_safe_discovery_catches_inplace_edit_immediately_and_refreshes_audit_clock(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock = b["root"], b["rsgain"], b["clock"]
    ledger_before = b["ledger"]
    raw_before = b["raw"]

    clock.advance(hours=1)  # far below the 24h audit interval
    edited = b"external one v2 -- safe discovery edit"
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    safe_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_DISCOVERY": "safe"})
    assert safe_settings.tools.replaygain_discovery == "safe"

    res = run_sync(safe_settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-safe")

    assert res.exit_code == EXIT_OK, res.to_dict()
    assert res.roots[0].errors == []
    # Root is rescanned (log rotation); External is cached as a directory but
    # every known audio file there is statted -> the edit is seen immediately.
    expect_rg(
        res,
        status="ok",
        mode="incremental",
        discovery="safe",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((ONE,), False)]
    assert "ReplayGain incremental: scanned 1 file(s) (0 new, 1 changed); 1 already up to date" in "\n".join(
        m_of(res).notes
    )
    assert (root / ONE).read_bytes() == edited
    after_one = facts(root, ONE)
    assert after_one[1] > edited_stat.st_mtime_ns
    rows = ledger(root)
    assert (rows[ONE].size_bytes, rows[ONE].mtime_ns) == after_one
    assert rows[ONE].scanned_at == clock.current
    assert rows[TWO] == ledger_before[TWO]

    data = index_json(root)
    # Safe stats all known files, so it counts as verification and advances the
    # audit clock; index facts are fresh post-scan facts.
    assert parse_iso(data["last_verified_at"]) == clock.current
    assert index_files(data) == {ONE: after_one, TWO: b["facts"][TWO]}
    assert raw_index(root) != raw_before

    # A following default-fast pass reuses the updated index: no calls, no stats
    # of audio files in External.
    clock.advance(minutes=5)
    rsgain.reset()
    follow = run_sync(
        make_settings([root]), adapters=b["fx"].adapters(), clock=clock, run_id="disc-safe-follow"
    )
    expect_rg(
        follow,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


def test_discovery_full_walks_every_pass_ignores_and_clears_index_then_rebuilds(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock = b["root"], b["rsgain"], b["clock"]
    ledger_before = b["ledger"]
    raw_before = b["raw"]
    assert raw_before and parse_directory_index(raw_before) is not None

    clock.advance(hours=1)
    edited = b"external one v2 -- edited while discovery=full"
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    full_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_DISCOVERY": "full"})
    assert full_settings.tools.replaygain_discovery == "full"

    first = run_sync(full_settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-full-1")

    assert first.exit_code == EXIT_OK, first.to_dict()
    # Legacy full walk: every directory visited and every audio file statted,
    # even though the index claimed External was unchanged; the in-place edit is
    # therefore caught immediately without waiting for an audit.
    expect_rg(
        first,
        status="ok",
        mode="incremental",
        discovery="full",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((ONE,), False)]
    assert (root / ONE).read_bytes() == edited
    after_one = facts(root, ONE)
    assert after_one[1] > edited_stat.st_mtime_ns
    rows = ledger(root)
    assert rows[ONE].scanned_at == clock.current
    assert (rows[ONE].size_bytes, rows[ONE].mtime_ns) == after_one
    assert rows[TWO] == ledger_before[TWO]

    # discovery=full neither reads nor saves the index; a write pass clears any
    # stale fast/safe index so switching back cannot consult stale cached facts.
    assert raw_index(root) == ""
    assert parse_directory_index(raw_index(root)) is None

    # Second discovery=full pass: walk again, no rsgain call (ledger settled),
    # index stays cleared.
    clock.advance(minutes=2)
    rsgain.reset()
    second = run_sync(full_settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-full-2")
    expect_rg(
        second,
        status="ok",
        mode="incremental",
        discovery="full",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert rsgain.invocation_count == 0
    assert raw_index(root) == ""
    assert ledger(root) == rows

    # Switching back to the default fast mode: no index -> full walk + rebuild,
    # then subsequent fast passes cache External again.
    clock.advance(minutes=1)
    rsgain.reset()
    rebuild = run_sync(
        b["settings"], adapters=b["fx"].adapters(), clock=clock, run_id="disc-full-rebuild"
    )
    expect_rg(
        rebuild,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        processed=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert rsgain.invocation_count == 0
    rebuilt = index_json(root)
    assert sorted(rebuilt["dirs"]) == ["", "External"]
    assert parse_iso(rebuilt["last_verified_at"]) == clock.current
    assert index_files(rebuilt) == {ONE: after_one, TWO: b["facts"][TWO]}

    clock.advance(minutes=1)
    rsgain.reset()
    cached = run_sync(
        b["settings"], adapters=b["fx"].adapters(), clock=clock, run_id="disc-full-cached"
    )
    expect_rg(
        cached,
        status="ok",
        total=2,
        candidates=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0


def test_audit_hours_zero_never_runs_periodic_audit(tmp_path: Path) -> None:
    root = tmp_path / "library-audit-zero"
    ext = root / "External"
    ext.mkdir(parents=True)
    (root / ONE).write_bytes(b"external one v1")
    (root / TWO).write_bytes(b"external two v1")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    zero_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "0"})
    assert zero_settings.tools.replaygain_audit_hours == 0.0

    baseline = run_sync(zero_settings, adapters=fx.adapters(), clock=clock, run_id="disc-zero-base")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    expect_rg(
        baseline,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=2,
        new=2,
        processed=2,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    t0 = clock.current
    rows_before = ledger(root)
    cached_ext_mtime = index_json(root)["dirs"]["External"]["mtime_ns"]
    rsgain.reset()

    # 30 hours later: an in-place edit would be past the default 24h audit, but
    # audit_hours=0 disables the periodic audit entirely.
    clock.advance(hours=30)
    edited = b"external one v2 -- edited but audit disabled"
    (root / ONE).write_bytes(edited)
    assert (root / "External").stat().st_mtime_ns == cached_ext_mtime

    zero = run_sync(zero_settings, adapters=fx.adapters(), clock=clock, run_id="disc-zero-pass")

    assert zero.exit_code == EXIT_OK, zero.to_dict()
    expect_rg(
        zero,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows_before
    data = index_json(root)
    assert parse_iso(data["last_verified_at"]) == t0  # never advances while audit disabled
    assert index_files(data)[ONE][0] != len(edited)  # cached old facts, edit missed
    assert (root / ONE).read_bytes() == edited

    # With a positive audit interval, the same elapsed time triggers the walk
    # and catches the edit.
    positive = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "24"})
    rsgain.reset()
    caught = run_sync(positive, adapters=fx.adapters(), clock=clock, run_id="disc-zero-positive")
    expect_rg(
        caught,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=1,
        failed=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert scan_shape(rsgain) == [((ONE,), False)]
    after_one = facts(root, ONE)
    assert after_one[0] == len(edited)
    rows = ledger(root)
    assert (rows[ONE].size_bytes, rows[ONE].mtime_ns) == after_one
    assert rows[ONE].scanned_at == clock.current
    assert rows[TWO] == rows_before[TWO]
    assert parse_iso(index_json(root)["last_verified_at"]) == clock.current


@pytest.mark.parametrize(
    "corruption",
    ["gibberish", "empty-object", "wrong-version", "unsafe-file-path"],
)
def test_corrupted_or_unsafe_directory_index_falls_back_to_full_walk_and_rebuilds(
    tmp_path: Path, corruption: str
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock, settings = b["root"], b["rsgain"], b["clock"], b["settings"]
    raw_valid = b["raw"]
    ledger_before = b["ledger"]
    valid = json.loads(raw_valid)

    if corruption == "gibberish":
        bad_raw = "not-json{{{ definitely not an index"
    elif corruption == "empty-object":
        bad_raw = "{}"
    elif corruption == "wrong-version":
        bad = copy.deepcopy(valid)
        bad["version"] = 99
        bad_raw = json.dumps(bad)
    else:
        bad = copy.deepcopy(valid)
        bad["dirs"]["External"]["files"][0][0] = "../escape.opus"
        bad_raw = json.dumps(bad)
    assert bad_raw != raw_valid
    set_index_meta(root, bad_raw, clock.current)
    assert raw_index(root) == bad_raw
    assert parse_directory_index(bad_raw) is None

    clock.advance(hours=1)
    edited = f"external one v2 -- corrupt index case {corruption}".encode("utf-8")
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    rsgain.reset()

    res = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-corrupt")

    assert res.exit_code == EXIT_OK, res.to_dict()
    assert res.roots[0].errors == []
    # Invalid index -> full walk (no stale cache trusted), edit caught, zero
    # rsgain full sweep; only the changed file force-rescanned without -S.
    expect_rg(
        res,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((ONE,), False)]
    assert (root / ONE).read_bytes() == edited
    after_one = facts(root, ONE)
    assert after_one[1] > edited_stat.st_mtime_ns
    rows = ledger(root)
    assert (rows[ONE].size_bytes, rows[ONE].mtime_ns) == after_one
    assert rows[ONE].scanned_at == clock.current
    assert rows[TWO] == ledger_before[TWO]

    # A fresh, valid index replaced the corrupt value and reflects post-scan facts.
    raw_new = raw_index(root)
    assert raw_new is not None and raw_new not in {"", bad_raw}
    parsed = parse_directory_index(raw_new)
    assert parsed is not None
    rebuilt = json.loads(raw_new)
    assert rebuilt["version"] == 1
    assert sorted(rebuilt["dirs"]) == ["", "External"]
    assert parse_iso(rebuilt["last_verified_at"]) == clock.current
    assert index_files(rebuilt) == {ONE: after_one, TWO: b["facts"][TWO]}

    # The rebuilt index works: next fast pass caches External with no calls.
    clock.advance(minutes=5)
    rsgain.reset()
    follow = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-corrupt-follow")
    expect_rg(
        follow,
        status="ok",
        total=2,
        candidates=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


# ===========================================================================
# full / full-force ReplayGain modes
# ===========================================================================


def test_full_mode_skip_existing_and_full_force_rewrites_and_refresh_ledger_and_index(
    tmp_path: Path,
) -> None:
    b = baseline_force_root(tmp_path)
    root, alpha, beta = b["root"], b["alpha"], b["beta"]
    rsgain, clock, t0 = b["rsgain"], b["clock"], b["t0"]
    alpha_bytes_baseline = b["alpha_bytes"]
    alpha_fp_baseline = b["alpha_fp"]
    beta_fp_baseline = b["beta_fp"]
    ledger_baseline = b["ledger"]
    raw_baseline = b["raw"]

    # ---- mode full: rsgain easy -p no_album -S <root> (skip existing) --------
    clock.advance(hours=1)
    full_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full"})
    full = run_sync(full_settings, adapters=b["fx"].adapters(), clock=clock, run_id="force-full")

    assert full.exit_code == EXIT_OK, full.to_dict()
    assert full.roots[0].errors == []
    # Full/full-force force a full discovery walk even in default fast mode.
    expect_rg(
        full,
        status="ok",
        mode="full",
        discovery="fast",
        total=2,
        candidates=2,
        new=0,
        changed=0,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == [(root, True)]
    assert scan_shape(rsgain) == []
    assert "full ReplayGain sweep complete: 2 audio file(s); ledger updated (0 stale row(s) pruned)" in "\n".join(
        m_of(full).notes
    )
    # -S leaves already-tagged files alone: alpha still has exactly one marker,
    # beta was already "tagged" by the baseline; neither file changed.
    assert (root / alpha).read_bytes() == alpha_bytes_baseline
    assert file_fingerprint(root / alpha) == alpha_fp_baseline
    assert file_fingerprint(root / beta) == beta_fp_baseline
    # Ledger refreshed for every file with actual facts + new scanned_at.
    rows_full = ledger(root)
    assert sorted(rows_full) == [alpha, beta]
    for rel in (alpha, beta):
        assert rows_full[rel].status == "ok"
        assert rows_full[rel].last_error is None
        assert (rows_full[rel].size_bytes, rows_full[rel].mtime_ns) == facts(root, rel)
        assert rows_full[rel].scanned_at == clock.current
        assert rows_full[rel].size_bytes == ledger_baseline[rel].size_bytes
    data_full = index_json(root)
    assert parse_iso(data_full["last_verified_at"]) == clock.current
    assert index_files(data_full, "Music") == {rel: facts(root, rel) for rel in (alpha, beta)}
    assert raw_index(root) != raw_baseline

    # ---- mode full-force: rsgain easy -p no_album <root> (NO -S) ------------
    clock.advance(hours=1)
    rsgain.reset()
    force_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full-force"})
    assert force_settings.tools.replaygain_mode == "full-force"
    forced = run_sync(force_settings, adapters=b["fx"].adapters(), clock=clock, run_id="force-full-force")

    assert forced.exit_code == EXIT_OK, forced.to_dict()
    assert forced.roots[0].errors == []
    expect_rg(
        forced,
        status="ok",
        mode="full-force",
        discovery="fast",
        total=2,
        candidates=2,
        new=0,
        changed=0,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == [(root, False)]
    assert scan_shape(rsgain) == []
    assert "full ReplayGain sweep complete: 2 audio file(s); ledger updated (0 stale row(s) pruned)" in "\n".join(
        m_of(forced).notes
    )
    # Force rewrite: the already-tagged fake file gets the RG marker appended a
    # second time (tags recomputed/rewritten), and the non-fake file gets its
    # mtime bumped again even though it was already in the fake's tagged set.
    alpha_after = (root / alpha).read_bytes()
    assert alpha_after == alpha_bytes_baseline + FAKE_REPLAYGAIN_MARKER
    assert len(alpha_after) == len(alpha_bytes_baseline) + len(FAKE_REPLAYGAIN_MARKER)
    fp_alpha_forced = file_fingerprint(root / alpha)
    assert fp_alpha_forced != alpha_fp_baseline
    assert fp_alpha_forced["size"] == len(alpha_after)
    info = fake_audio_info(root / alpha)
    assert info.readable is True and info.youtube_id == "ALPHA" and info.title == "Alpha"
    assert (root / beta).read_bytes() == b"external beta audio bytes"
    fp_beta_forced = file_fingerprint(root / beta)
    assert fp_beta_forced["mtime_ns"] > beta_fp_baseline["mtime_ns"]

    rows_forced = ledger(root)
    for rel in (alpha, beta):
        assert rows_forced[rel].status == "ok"
        assert rows_forced[rel].last_error is None
        assert (rows_forced[rel].size_bytes, rows_forced[rel].mtime_ns) == facts(root, rel)
        assert rows_forced[rel].scanned_at == clock.current
    assert rows_forced[alpha].size_bytes == len(alpha_after)
    assert rows_forced[alpha].size_bytes > rows_full[alpha].size_bytes
    assert rows_forced[beta].mtime_ns == fp_beta_forced["mtime_ns"]
    data_forced = index_json(root)
    assert parse_iso(data_forced["last_verified_at"]) == clock.current
    assert index_files(data_forced, "Music") == {rel: facts(root, rel) for rel in (alpha, beta)}
    raw_forced = raw_index(root)
    assert raw_forced != raw_baseline

    # ---- following incremental pass: ledger AND index hold post-force facts,
    # so the changed tags are not treated as an external edit: zero calls. -----
    clock.advance(minutes=1)
    rsgain.reset()
    inc = run_sync(b["settings"], adapters=b["fx"].adapters(), clock=clock, run_id="force-inc")
    expect_rg(
        inc,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=1,  # root rescanned (log rotation)
        dirs_cached=1,  # Music cached with post-force fingerprints
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows_forced
    # The fast follow rescans the root (log rotation) and persists the refreshed
    # root mtime, but the cached Music entry keeps the post-force fingerprints
    # and last_verified_at is preserved (no audit / not safe mode).
    raw_follow = raw_index(root)
    assert raw_follow is not None and raw_follow != raw_forced
    follow_data = json.loads(raw_follow)
    forced_data = json.loads(raw_forced)
    assert follow_data["dirs"]["Music"] == forced_data["dirs"]["Music"]
    assert follow_data["dirs"]["Music"]["mtime_ns"] == (root / "Music").stat().st_mtime_ns
    assert parse_iso(follow_data["last_verified_at"]) == parse_iso(forced_data["last_verified_at"])
    assert file_fingerprint(root / alpha) == fp_alpha_forced
    assert file_fingerprint(root / beta) == fp_beta_forced


def test_readonly_full_and_full_force_only_plan_force_recompute_or_full_sweep(
    tmp_path: Path,
) -> None:
    b = baseline_force_root(tmp_path)
    root, alpha, beta = b["root"], b["alpha"], b["beta"]
    rsgain, clock = b["rsgain"], b["clock"]
    ledger_before = b["ledger"]
    raw_before = b["raw"]
    fp_alpha = b["alpha_fp"]
    fp_beta = b["beta_fp"]

    clock.advance(hours=1)
    ro_force = make_settings(
        [root],
        env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full-force", "YTM_SYNC_READ_ONLY": "1"},
    )
    assert ro_force.read_only is True and ro_force.tools.replaygain_mode == "full-force"
    before = snapshot_tree(root)
    res_force = run_sync(ro_force, adapters=b["fx"].adapters(), clock=clock, run_id="force-ro-force")
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"read-only full-force pass changed the tree: {diff}"

    assert res_force.exit_code == EXIT_OK, res_force.to_dict()
    rr = res_force.roots[0]
    assert rr.read_only is True
    assert rr.errors == []
    expect_rg(
        res_force,
        status="would_run",
        mode="full-force",
        discovery="fast",
        total=2,
        candidates=2,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert (
        "would force-recompute ReplayGain for 2 audio file(s) "
        "(rsgain easy -p no_album <root>; existing tags rewritten)"
    ) in "\n".join(m_of(res_force).notes)
    writes = [w for w in rr.planned_writes if w.kind == "replaygain"]
    assert len(writes) == 1
    assert writes[0].action == "run"
    assert Path(writes[0].path) == ro_force.roots[0]
    assert writes[0].detail == "rsgain easy -p no_album <root> (force recompute; 2 audio file(s))"
    assert rsgain.invocation_count == 0
    assert ledger(root) == ledger_before
    assert raw_index(root) == raw_before  # no index write/refresh
    assert file_fingerprint(root / alpha) == fp_alpha
    assert file_fingerprint(root / beta) == fp_beta

    # Contrast: read-only ``full`` keeps -S in the plan and only proposes the
    # legacy sweep; still zero calls and zero writes.
    clock.advance(minutes=5)
    ro_full = make_settings(
        [root],
        env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full", "YTM_SYNC_READ_ONLY": "1"},
    )
    before2 = snapshot_tree(root)
    res_full = run_sync(ro_full, adapters=b["fx"].adapters(), clock=clock, run_id="force-ro-full")
    diff2 = snapshot_diff(before2, snapshot_tree(root))
    assert not diff2, f"read-only full pass changed the tree: {diff2}"
    assert res_full.exit_code == EXIT_OK, res_full.to_dict()
    rr2 = res_full.roots[0]
    expect_rg(
        res_full,
        status="would_run",
        mode="full",
        discovery="fast",
        total=2,
        candidates=2,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert (
        "would run full ReplayGain over 2 audio file(s) "
        "(rsgain easy -p no_album -S <root>)"
    ) in "\n".join(m_of(res_full).notes)
    writes2 = [w for w in rr2.planned_writes if w.kind == "replaygain"]
    assert len(writes2) == 1
    assert writes2[0].action == "run"
    assert Path(writes2[0].path) == ro_full.roots[0]
    assert writes2[0].detail == "rsgain easy -p no_album -S <root> (full sweep; 2 audio file(s))"
    assert rsgain.invocation_count == 0
    assert ledger(root) == ledger_before
    assert raw_index(root) == raw_before
    assert file_fingerprint(root / alpha) == fp_alpha
    assert file_fingerprint(root / beta) == fp_beta


def test_full_force_failure_leaves_ledger_unchanged_and_index_consistent_for_retry(
    tmp_path: Path,
) -> None:
    b = baseline_force_root(tmp_path, name="library-force-failure")
    root, alpha, beta = b["root"], b["alpha"], b["beta"]
    rsgain, clock = b["rsgain"], b["clock"]
    ledger_baseline = b["ledger"]
    raw_baseline = b["raw"]
    fp_alpha = b["alpha_fp"]
    fp_beta = b["beta_fp"]
    force_settings = make_settings([root], env_extra={"YTM_SYNC_REPLAYGAIN_MODE": "full-force"})

    clock.advance(hours=1)
    rsgain.full_failures.append(RuntimeError("rsgain force exploded"))
    failed = run_sync(force_settings, adapters=b["fx"].adapters(), clock=clock, run_id="force-fail")

    assert failed.exit_code == EXIT_MAINTENANCE_FAILURE, failed.to_dict()
    rr = failed.roots[0]
    assert rr.exit_code == EXIT_MAINTENANCE_FAILURE
    assert rr.errors == []
    expect_rg(
        failed,
        status="failed",
        mode="full-force",
        discovery="fast",
        total=2,
        candidates=2,
        new=0,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert m_of(failed).replaygain_error is not None
    assert "rsgain force exploded" in m_of(failed).replaygain_error
    assert "full ReplayGain sweep failed; the ReplayGain ledger was left unchanged for retry" in "\n".join(
        m_of(failed).notes
    )
    assert m_of(failed).integrity == "ok"
    # Force mode passed through to the adapter, exactly once; no file batches.
    assert full_shape(rsgain) == [(root, False)]
    assert scan_shape(rsgain) == []
    # The failure happened before any rewrite: files and the ledger are untouched.
    assert file_fingerprint(root / alpha) == fp_alpha
    assert file_fingerprint(root / beta) == fp_beta
    rows_after_fail = ledger(root)
    assert rows_after_fail == ledger_baseline

    # The directory index is refreshed from the actual post-failure filesystem
    # (never pre-run facts) and counts as verified after the full walk.
    raw_after_fail = raw_index(root)
    assert raw_after_fail is not None and raw_after_fail != raw_baseline
    assert parse_directory_index(raw_after_fail) is not None
    data = json.loads(raw_after_fail)
    assert parse_iso(data["last_verified_at"]) == clock.current
    assert index_files(data, "Music") == {rel: facts(root, rel) for rel in (alpha, beta)}

    # Next incremental pass: index and ledger agree on the actual files -> no
    # rsgain call, no spurious rescan of the failed force attempt.
    clock.advance(minutes=1)
    rsgain.reset()
    inc = run_sync(b["settings"], adapters=b["fx"].adapters(), clock=clock, run_id="force-fail-inc")
    assert inc.exit_code == EXIT_OK, inc.to_dict()
    expect_rg(
        inc,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == ledger_baseline

    # Retrying full-force now succeeds: tags rewritten, ledger + index refreshed.
    clock.advance(minutes=1)
    rsgain.reset()
    retry = run_sync(force_settings, adapters=b["fx"].adapters(), clock=clock, run_id="force-fail-retry")
    assert retry.exit_code == EXIT_OK, retry.to_dict()
    assert retry.roots[0].errors == []
    expect_rg(
        retry,
        status="ok",
        mode="full-force",
        discovery="fast",
        total=2,
        candidates=2,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == [(root, False)]
    assert scan_shape(rsgain) == []
    alpha_after = (root / alpha).read_bytes()
    assert alpha_after == b["alpha_bytes"] + FAKE_REPLAYGAIN_MARKER
    assert len(alpha_after) == len(b["alpha_bytes"]) + len(FAKE_REPLAYGAIN_MARKER)
    rows_retry = ledger(root)
    for rel in (alpha, beta):
        assert rows_retry[rel].status == "ok"
        assert (rows_retry[rel].size_bytes, rows_retry[rel].mtime_ns) == facts(root, rel)
        assert rows_retry[rel].scanned_at == clock.current
    data_retry = index_json(root)
    assert parse_iso(data_retry["last_verified_at"]) == clock.current
    assert index_files(data_retry, "Music") == {rel: facts(root, rel) for rel in (alpha, beta)}


# ===========================================================================
# Read-only discovery: no index/ledger writes; audit full walk only in memory
# ===========================================================================


def test_readonly_discovery_plans_from_index_and_audit_in_memory_without_saving(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock, settings, t0 = b["root"], b["rsgain"], b["clock"], b["settings"], b["t0"]
    ledger_baseline = b["ledger"]
    raw_baseline = b["raw"]
    new_rel = "External/new.opus"
    ro_settings = make_settings([root], env_extra={"YTM_SYNC_READ_ONLY": "1"})

    def ro_replaygain_writes(res) -> list:
        return [w for w in res.roots[0].planned_writes if w.kind == "replaygain"]

    # ---- phase 1: new external file in External -> dir mtime changed; fast RO
    # uses the existing index for the unchanged root and rescans External in
    # memory only, planning the new file.  Nothing is persisted. ----------------
    clock.advance(hours=1)
    (root / new_rel).write_bytes(b"new external audio for read-only planning")
    rsgain.reset()
    before1 = snapshot_tree(root)
    ro1 = run_sync(ro_settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-ro-1")
    diff1 = snapshot_diff(before1, snapshot_tree(root))
    assert not diff1, f"read-only candidate planning changed the tree: {diff1}"
    assert ro1.exit_code == EXIT_OK, ro1.to_dict()
    rr1 = ro1.roots[0]
    assert rr1.read_only is True and rr1.errors == []
    expect_rg(
        ro1,
        status="would_run",
        mode="incremental",
        discovery="fast",
        total=3,
        candidates=1,
        new=1,
        changed=0,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=1,  # only External (root mtime unchanged in read-only: no log rotation)
        dirs_cached=1,
        files_statted=3,
    )
    assert "would run ReplayGain on 1 file(s): 1 new, 0 changed; 2 up to date" in "\n".join(
        m_of(ro1).notes
    )
    writes1 = ro_replaygain_writes(ro1)
    assert len(writes1) == 1
    assert writes1[0].action == "run"
    assert Path(writes1[0].path) == ro_settings.roots[0]
    assert writes1[0].detail == "rsgain custom on 1 file(s): 1 new, 0 changed; 2 up to date"
    assert rsgain.invocation_count == 0
    assert raw_index(root) == raw_baseline  # index unchanged: new file not persisted
    assert ledger(root) == ledger_baseline  # ledger unchanged
    assert parse_iso(index_json(root)["last_verified_at"]) == t0

    # ---- phase 2: at the 24h audit boundary, edit an existing file in place.
    # Read-only fast performs the full walk in memory only: both the pending new
    # file and the in-place edit are planned; index/ledger/last_verified_at are
    # NOT persisted. -----------------------------------------------------------
    clock.advance(hours=23)  # t0 + 1h + 23h == t0 + 24h
    edited = b"external one v2 -- edited in place before read-only audit"
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    rsgain.reset()
    before2 = snapshot_tree(root)
    ro2 = run_sync(ro_settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-ro-2")
    diff2 = snapshot_diff(before2, snapshot_tree(root))
    assert not diff2, f"read-only audit pass changed the tree: {diff2}"
    assert ro2.exit_code == EXIT_OK, ro2.to_dict()
    rr2 = ro2.roots[0]
    assert rr2.read_only is True and rr2.errors == []
    expect_rg(
        ro2,
        status="would_run",
        mode="incremental",
        discovery="fast",
        total=3,
        candidates=2,
        new=1,
        changed=1,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=3,
    )
    assert "would run ReplayGain on 2 file(s): 1 new, 1 changed; 1 up to date" in "\n".join(
        m_of(ro2).notes
    )
    writes2 = ro_replaygain_writes(ro2)
    assert len(writes2) == 1
    assert writes2[0].detail == "rsgain custom on 2 file(s): 1 new, 1 changed; 1 up to date"
    assert rsgain.invocation_count == 0
    # Nothing persisted by either read-only pass: old index (2 files, t0),
    # old ledger, old last_verified_at; the edit is still on disk.
    assert raw_index(root) == raw_baseline
    assert ledger(root) == ledger_baseline
    assert parse_iso(index_json(root)["last_verified_at"]) == t0
    assert index_files(index_json(root)) == {ONE: b["facts"][ONE], TWO: b["facts"][TWO]}
    assert (root / ONE).read_bytes() == edited
    assert edited_stat.st_size != ledger_baseline[ONE].size_bytes

    # ---- phase 3: writable pass at the same audit-due moment persists both
    # discoveries: new file (new group, -S) and edited file (changed group). ---
    rsgain.reset()
    writable = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-ro-write")
    assert writable.exit_code == EXIT_OK, writable.to_dict()
    assert writable.roots[0].errors == []
    expect_rg(
        writable,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=3,
        candidates=2,
        new=1,
        changed=1,
        processed=2,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=3,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((new_rel,), True), ((ONE,), False)]
    rows = ledger(root)
    assert sorted(rows) == sorted([ONE, TWO, new_rel])
    for rel in (ONE, TWO, new_rel):
        assert rows[rel].status == "ok"
        assert (rows[rel].size_bytes, rows[rel].mtime_ns) == facts(root, rel)
    assert rows[TWO] == ledger_baseline[TWO]
    assert rows[ONE].scanned_at == clock.current
    assert rows[new_rel].scanned_at == clock.current
    assert (root / ONE).read_bytes() == edited
    after_one = facts(root, ONE)
    assert after_one[0] == edited_stat.st_size
    assert after_one[1] > edited_stat.st_mtime_ns
    after_new = facts(root, new_rel)
    assert after_new[1] > 0

    data = index_json(root)
    assert parse_iso(data["last_verified_at"]) == clock.current
    assert index_files(data) == {ONE: after_one, TWO: b["facts"][TWO], new_rel: after_new}
    assert raw_index(root) != raw_baseline

    # Next writable pass: only root rescanned, External cached -> zero calls.
    clock.advance(minutes=1)
    rsgain.reset()
    follow = run_sync(settings, adapters=b["fx"].adapters(), clock=clock, run_id="disc-ro-write-2")
    expect_rg(
        follow,
        status="ok",
        total=3,
        candidates=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=1,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


def test_readonly_discovery_full_walks_in_memory_and_never_clears_existing_index(
    tmp_path: Path,
) -> None:
    b = baseline_external_root(tmp_path)
    root, rsgain, clock = b["root"], b["rsgain"], b["clock"]
    ledger_baseline = b["ledger"]
    raw_baseline = b["raw"]

    clock.advance(hours=1)
    edited = b"external one v2 -- read-only discovery=full"
    (root / ONE).write_bytes(edited)
    edited_stat = (root / ONE).stat()
    ro_full_discovery = make_settings(
        [root],
        env_extra={"YTM_SYNC_READ_ONLY": "1", "YTM_SYNC_REPLAYGAIN_DISCOVERY": "full"},
    )
    rsgain.reset()
    before = snapshot_tree(root)
    res = run_sync(
        ro_full_discovery, adapters=b["fx"].adapters(), clock=clock, run_id="disc-ro-full"
    )
    diff = snapshot_diff(before, snapshot_tree(root))
    assert not diff, f"read-only discovery=full pass changed the tree: {diff}"
    assert res.exit_code == EXIT_OK, res.to_dict()
    rr = res.roots[0]
    assert rr.read_only is True and rr.errors == []
    expect_rg(
        res,
        status="would_run",
        mode="incremental",
        discovery="full",
        total=2,
        candidates=1,
        new=0,
        changed=1,
        processed=0,
        failed=0,
        pruned=0,
        dirs_scanned=2,
        dirs_cached=0,
        files_statted=2,
    )
    writes = [w for w in rr.planned_writes if w.kind == "replaygain"]
    assert len(writes) == 1
    assert writes[0].detail == "rsgain custom on 1 file(s): 0 new, 1 changed; 1 up to date"
    assert rsgain.invocation_count == 0
    # Read-only discovery=full must not clear or rewrite the fast/safe index.
    assert raw_index(root) == raw_baseline
    assert parse_directory_index(raw_index(root)) is not None
    assert ledger(root) == ledger_baseline
    assert (root / ONE).read_bytes() == edited
    assert edited_stat.st_size != ledger_baseline[ONE].size_bytes


# ===========================================================================
# Hints: real sync hint_paths from SAVED / RECOVERED outcomes
# ===========================================================================


def test_sync_hint_paths_force_rescan_for_new_download_with_stale_directory_mtime(
    tmp_path: Path, monkeypatch
) -> None:
    import ytm_sync.services.publish as publish_module

    root = tmp_path / "library-hints"
    root.mkdir()
    album_dir = root / "Artist A" / "Album A"
    album_dir.mkdir(parents=True)
    existing_rel = "Artist A/Album A/Artist A - Existing.opus"
    write_fake_audio(
        root / existing_rel, "A", title="Existing", artists=("Artist A",), album="Album A"
    )
    (root / "downloaded.txt").write_text(f"A\t{existing_rel}\n", encoding="utf-8")
    yt, rsgain, fx = make_fx()
    clock = FakeClock()
    settings = make_settings([root])

    # ---- baseline: full walk builds ledger+index; remembers Album A's mtime ---
    baseline = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="hint-baseline")
    assert baseline.exit_code == EXIT_OK, baseline.to_dict()
    expect_rg(
        baseline,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=1,
        candidates=1,
        new=1,
        processed=1,
        dirs_scanned=3,  # root, Artist A, Artist A/Album A
        dirs_cached=0,
        files_statted=1,
    )
    assert scan_shape(rsgain) == [((existing_rel,), True)]
    cached_album_mtime = index_json(root)["dirs"]["Artist A/Album A"]["mtime_ns"]
    assert album_dir.stat().st_mtime_ns == cached_album_mtime
    existing_fp = file_fingerprint(root / existing_rel)
    ledger_baseline = ledger(root)
    t0 = clock.current

    # ---- phase A (control): a new external file appears in the existing album
    # dir, but the directory mtime is restored to its cached (stale) value.  With
    # no hint/outcome fast discovery trusts the cache and misses it. -------------
    unhinted = album_dir / "unhinted.opus"
    unhinted.write_bytes(b"external unhinted audio")
    os.utime(album_dir, ns=(cached_album_mtime, cached_album_mtime))
    assert album_dir.stat().st_mtime_ns == cached_album_mtime
    clock.advance(hours=1)
    rsgain.reset()
    miss = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="hint-miss")
    assert miss.exit_code == EXIT_OK, miss.to_dict()
    expect_rg(
        miss,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=1,
        candidates=0,
        new=0,
        changed=0,
        processed=0,
        dirs_scanned=1,  # only root (log rotation); Artist A + Album A cached
        dirs_cached=2,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert "unhinted.opus" not in ledger(root)
    assert ledger(root) == ledger_baseline
    unhinted.unlink()
    os.utime(album_dir, ns=(cached_album_mtime, cached_album_mtime))
    assert album_dir.stat().st_mtime_ns == cached_album_mtime

    # ---- phase B: a real download is saved into the same existing album dir.
    # After publish the directory mtime is frozen back to the stale cached value,
    # exactly what a lagging network mount could report.  The SAVED outcome's
    # relative_path is passed as a hint, forcing root/ancestors/album dir to be
    # rescanned, so the new track is still scanned in this same pass. -----------
    url = "https://www.youtube.com/playlist?list=PLhint"
    new_rel = "Artist A/Album A/Artist A - New Song.opus"
    yt.infos["N1"] = make_info("N1", "New Song", artist="Artist A", album="Album A")
    yt.sources[url] = playlist_listing(
        "PLhint", "Hint Mix", [listed("A", "Existing"), listed("N1", "New Song")], url=url
    )
    (root / "urls.txt").write_text(url + "\n", encoding="utf-8")

    original_publish = publish_module.PublishService.publish

    def publish_and_freeze_dir_mtime(self, **kwargs):
        result = original_publish(self, **kwargs)
        parent = (root / result.relative_path).parent
        st = parent.stat()
        os.utime(parent, ns=(st.st_atime_ns, cached_album_mtime))
        return result

    monkeypatch.setattr(publish_module.PublishService, "publish", publish_and_freeze_dir_mtime)
    clock.advance(hours=1)
    rsgain.reset()
    yt.download_calls.clear()
    yt.inspect_calls.clear()

    hinted = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="hint-pass")

    assert hinted.exit_code == EXIT_OK, hinted.to_dict()
    rr = hinted.roots[0]
    assert rr.errors == []
    assert [c["video_id"] for c in yt.download_calls] == ["N1"]
    outcomes = {o.video_id: o for o in rr.outcomes}
    assert outcomes["A"].reason == "already_present"
    assert outcomes["N1"].outcome.value == "saved"
    assert outcomes["N1"].relative_path == new_rel
    assert album_dir.stat().st_mtime_ns == cached_album_mtime  # stale mtime preserved
    assert (root / new_rel).is_file()
    # Discovery was forced for root + Artist A + Album A by the hint, so the new
    # file is found and scanned in the same pass despite the stale directory mtime.
    expect_rg(
        hinted,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=1,
        new=1,
        changed=0,
        processed=1,
        failed=0,
        pruned=0,
        dirs_scanned=3,
        dirs_cached=0,
        files_statted=2,
    )
    assert full_shape(rsgain) == []
    assert scan_shape(rsgain) == [((new_rel,), True)]
    assert "ReplayGain incremental: scanned 1 file(s) (1 new, 0 changed); 1 already up to date" in "\n".join(
        m_of(hinted).notes
    )
    assert [c["title"] for c in fx.notifier.calls] == ["Downloaded 1 song"]
    assert file_fingerprint(root / existing_rel) == existing_fp
    new_fp = file_fingerprint(root / new_rel)
    assert (root / new_rel).read_bytes().endswith(FAKE_REPLAYGAIN_MARKER)
    assert fake_audio_info(root / new_rel).youtube_id == "N1"
    rows = ledger(root)
    assert sorted(rows) == sorted([existing_rel, new_rel])
    assert rows[existing_rel] == ledger_baseline[existing_rel]
    assert rows[new_rel].status == "ok"
    assert (rows[new_rel].size_bytes, rows[new_rel].mtime_ns) == facts(root, new_rel)
    assert rows[new_rel].scanned_at == clock.current

    data = index_json(root)
    assert sorted(data["dirs"]) == ["", "Artist A", "Artist A/Album A"]
    assert index_files(data, "Artist A/Album A") == {
        existing_rel: facts(root, existing_rel),
        new_rel: facts(root, new_rel),
    }
    # Fast forced rescans are not a full verification audit: last_verified_at is
    # preserved from the baseline full walk.
    assert parse_iso(data["last_verified_at"]) == t0

    # Next pass: directory mtimes unchanged (stale mtime frozen), index already
    # contains the hinted track's post-scan facts -> only root rescanned, no call.
    clock.advance(minutes=1)
    rsgain.reset()
    follow = run_sync(settings, adapters=fx.adapters(), clock=clock, run_id="hint-follow")
    expect_rg(
        follow,
        status="ok",
        mode="incremental",
        discovery="fast",
        total=2,
        candidates=0,
        processed=0,
        dirs_scanned=1,
        dirs_cached=2,
        files_statted=0,
    )
    assert rsgain.invocation_count == 0
    assert ledger(root) == rows


# ===========================================================================
# CLI: --force-replaygain override + mutual exclusion
# ===========================================================================


def test_cli_force_replaygain_overrides_incremental_and_off_and_conflicts_with_full_flag(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import ytm_sync.cli as cli_module
    import ytm_sync.services.sync as sync_module

    root = tmp_path / "library-cli-force"
    music = root / "Music"
    music.mkdir(parents=True)
    rel = "Music/cli-track.opus"
    write_fake_audio(root / rel, "CLI1", title="CLI Track", artists=("CLI Artist",), album="CLI Album")
    before_bytes = (root / rel).read_bytes()
    before_fp = file_fingerprint(root / rel)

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
        "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YTM_SYNC_ENV_FILE", str(tmp_path / "no-such-env-file.env"))
    monkeypatch.setenv("YTM_SYNC_REPLAYGAIN_MODE", "incremental")

    def run_cli(args: list[str]) -> tuple[int, str, str]:
        rc = cli_module.main(args)
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    # ---- 1) env incremental + --force-replaygain: overrides to full-force -----
    rc1, out1, err1 = run_cli(["sync", "--force-replaygain", "--root", str(root)])
    assert rc1 == EXIT_OK, (out1, err1)
    assert (
        "replaygain=ok (full-force; tracked=1, candidates=1, new=1, changed=0, "
        "scanned=1, failed=0, pruned=0) integrity=ok "
        "[discovery=fast; dirs_scanned=2, dirs_cached=0, files_statted=1]"
    ) in out1, out1
    assert [(c.root.resolve(), c.skip_existing) for c in rsgain.full_calls] == [(root.resolve(), False)]
    assert scan_shape(rsgain) == []
    assert rsgain.invocation_count == 1
    after_first = file_fingerprint(root / rel)
    assert after_first["size"] == len(before_bytes) + len(FAKE_REPLAYGAIN_MARKER)
    assert (root / rel).read_bytes() == before_bytes + FAKE_REPLAYGAIN_MARKER
    rows_after_first = ledger(root)
    assert rows_after_first[rel].status == "ok"
    assert (rows_after_first[rel].size_bytes, rows_after_first[rel].mtime_ns) == facts(root, rel)
    assert parse_directory_index(raw_index(root)) is not None

    # ---- 2) env off (plain sync): disabled, no rsgain call, tags not rewritten
    monkeypatch.setenv("YTM_SYNC_REPLAYGAIN_MODE", "off")
    rsgain.reset()
    rc2, out2, err2 = run_cli(["sync", "--root", str(root)])
    assert rc2 == EXIT_OK, (out2, err2)
    assert (
        "replaygain=disabled (off; tracked=1, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok "
        "[discovery=full; dirs_scanned=2, dirs_cached=0, files_statted=1]"
    ) in out2, out2
    assert rsgain.invocation_count == 0
    assert file_fingerprint(root / rel) == after_first
    assert ledger(root) == rows_after_first

    # ---- 3) env off + --force-replaygain: overrides off, tags rewritten AGAIN --
    rc3, out3, err3 = run_cli(["sync", "--force-replaygain", "--root", str(root)])
    assert rc3 == EXIT_OK, (out3, err3)
    assert (
        "replaygain=ok (full-force; tracked=1, candidates=1, new=0, changed=0, "
        "scanned=1, failed=0, pruned=0) integrity=ok "
        "[discovery=fast; dirs_scanned=2, dirs_cached=0, files_statted=1]"
    ) in out3, out3
    # rstgain.reset() before the off pass means only this forced pass is recorded.
    assert [(c.root.resolve(), c.skip_existing) for c in rsgain.full_calls] == [(root.resolve(), False)]
    assert rsgain.invocation_count == 1
    assert scan_shape(rsgain) == []
    after_second = file_fingerprint(root / rel)
    assert (root / rel).read_bytes() == before_bytes + FAKE_REPLAYGAIN_MARKER + FAKE_REPLAYGAIN_MARKER
    assert after_second["size"] == after_first["size"] + len(FAKE_REPLAYGAIN_MARKER)
    assert after_second != after_first
    assert after_second["mtime_ns"] > after_first["mtime_ns"]
    rows_after_force = ledger(root)
    assert (rows_after_force[rel].size_bytes, rows_after_force[rel].mtime_ns) == facts(root, rel)
    assert rows_after_force[rel].scanned_at >= rows_after_first[rel].scanned_at

    # ---- 4) --force-replaygain and --full-replaygain are mutually exclusive --
    # The parser rejects the combination as a fatal config error (exit 12) before
    # any settings/run/rsgain work happens; both flag orders are rejected.
    calls_before = rsgain.invocation_count
    for args in (
        ["sync", "--force-replaygain", "--full-replaygain", "--root", str(root)],
        ["sync", "--full-replaygain", "--force-replaygain", "--root", str(root)],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli_module.main(args)
        assert excinfo.value.code == EXIT_CONFIG_ERROR
        captured = capsys.readouterr()
        assert "usage:" in captured.err
        assert "not allowed with argument" in captured.err
        assert captured.out == ""
    assert rsgain.invocation_count == calls_before == 1
    assert file_fingerprint(root / rel) == after_second
    assert ledger(root) == rows_after_force

    # ---- 5) plain incremental after force uses the refreshed index -> no call --
    monkeypatch.setenv("YTM_SYNC_REPLAYGAIN_MODE", "incremental")
    rsgain.reset()
    rc5, out5, err5 = run_cli(["sync", "--root", str(root)])
    assert rc5 == EXIT_OK, (out5, err5)
    assert (
        "replaygain=ok (incremental; tracked=1, candidates=0, new=0, changed=0, "
        "scanned=0, failed=0, pruned=0) integrity=ok "
        "[discovery=fast; dirs_scanned=1, dirs_cached=1, files_statted=0]"
    ) in out5, out5
    assert rsgain.invocation_count == 0
    assert file_fingerprint(root / rel) == after_second
    assert ledger(root) == rows_after_force
