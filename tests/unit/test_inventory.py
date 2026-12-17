"""Tests for the read-only inventory audit and the reusable reconciliation helpers.

Uses the real SQLite StateStore and real filesystem.  Every inventory test
snapshots the whole root (paths, contents, sizes, mtimes) before and after and
asserts the tree is byte-for-byte untouched, even when ``settings.read_only``
is false.  Audio tag facts are injected through ``audio_info``.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters.legacy import ARCHIVE_FILENAME, LEGACY_IMPORTED_META_KEY, migrate_legacy
from ytm_sync.adapters.state import StateStore
from ytm_sync.config import parse_settings
from ytm_sync.exit_codes import EXIT_OK, EXIT_ROOT_FAILURE
from ytm_sync.models import AudioInfo, ItemState, LocalFile, SourceKind
from ytm_sync.services.inventory import (
    InventoryEntry,
    InventoryReport,
    LibraryReconciliation,
    LibraryScan,
    build_inventory,
    inventory_to_dict,
    reconcile_library,
    render_inventory_text,
    run_inventory,
    scan_library_audio,
)
from ytm_sync.timeutil import to_iso

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
NOW_ISO = to_iso(NOW)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_audio_info(root: Path, mapping: dict[str, AudioInfo | Exception]):
    """Return an audio_info callable keyed by root-relative POSIX path."""

    def reader(path: Path) -> AudioInfo:
        try:
            rel = Path(path).relative_to(root).as_posix()
        except ValueError:
            rel = Path(path).as_posix()
        value = mapping.get(rel)
        if value is None:
            return AudioInfo(readable=False)
        if isinstance(value, Exception):
            raise value
        return value

    return reader


def touch(root: Path, rel: str, data: bytes = b"audio") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def audio(yt: str = "", *, title: str = "", artists: tuple[str, ...] = (), seconds: int = -1, readable: bool = True) -> AudioInfo:
    return AudioInfo(
        youtube_id=yt,
        title=title,
        artists=artists,
        duration_seconds=seconds,
        readable=readable,
    )


def snapshot_tree(root: Path) -> dict[str, tuple]:
    """Whole-tree snapshot: dirs + files (size, mtime_ns, sha256), incl. hidden."""

    if not root.exists():
        return {}
    out: dict[str, tuple] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        for name in sorted(dirnames):
            p = current / name
            st = p.lstat()
            out[p.relative_to(root).as_posix() + "/"] = ("dir", st.st_mtime_ns)
        for name in sorted(filenames):
            p = current / name
            st = p.lstat()
            if p.is_file() and not p.is_symlink():
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                out[p.relative_to(root).as_posix()] = ("file", st.st_size, st.st_mtime_ns, digest)
            else:
                out[p.relative_to(root).as_posix()] = ("other", str(st.st_mode))
    return out


def snapshot_library(root: Path) -> dict[str, tuple]:
    """snapshot_tree excluding the control dir (for tests on a live rw store)."""

    return {
        key: value
        for key, value in snapshot_tree(root).items()
        if not key.startswith(".ytm-sync/")
    }


def settings_for(roots: list[Path], **env: str):
    return parse_settings(dict(env), root_overrides=[str(r) for r in roots])


def entry_for(report: InventoryReport, root: Path, video_id: str) -> InventoryEntry:
    root_report = report.root_for(root)
    assert root_report is not None and root_report.status == "ok", root_report
    entry = root_report.entry_for(video_id)
    assert entry is not None, video_id
    return entry


# ---------------------------------------------------------------------------
# 1. Legacy-only library: simulated migration + old-vs-new comparison
# ---------------------------------------------------------------------------


def test_legacy_only_library_simulated_migration_and_comparison(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Artist/Album/Artist - Good.opus", b"good")
    touch(root, "Artist/Album/Artist - Moved.opus", b"moved")
    touch(root, "Adopted/Someone - Track.opus", b"adopted")
    touch(root, "Loose/NoId.opus", b"noid")
    (root / ARCHIVE_FILENAME).write_text(
        "\n".join(
            [
                "goodvid0001\tArtist/Album/Artist - Good.opus",
                "unavail0001\tUNAVAILABLE",
                "barevid0001",
                "missvid0001\tArtist/Album/Artist - Gone.opus",
                "escapevid01\t../outside.opus",
                "absvid00001\t/etc/passwd",
                "movedvid001\tArtist/Album/Artist - Old.opus",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    info = make_audio_info(
        root,
        {
            "Artist/Album/Artist - Good.opus": audio("goodvid0001", title="Good", seconds=100),
            "Artist/Album/Artist - Moved.opus": audio("movedvid001", title="Moved", seconds=90),
            "Adopted/Someone - Track.opus": audio("adoptvid001", title="Track", seconds=80),
            "Loose/NoId.opus": audio("", title="", readable=True),
        },
    )
    before = snapshot_tree(root)
    settings = settings_for([root])  # read_only defaults to False; inventory must still not write
    assert settings.read_only is False

    report = build_inventory(settings, clock=lambda: NOW, audio_info=info)
    assert isinstance(report, InventoryReport)
    assert snapshot_tree(root) == before
    assert not (root / ".ytm-sync").exists()
    assert report.ok is True and report.failed is False and report.errors == ()
    assert report.read_only is True and report.schema_version == 1
    assert report.generated_at == NOW

    root_report = report.root_for(root)
    assert root_report is not None
    assert root_report.status == "ok"
    assert root_report.used_existing_state is False
    assert root_report.state_existed_on_disk is False
    assert root_report.simulated_migration is True
    assert root_report.migration is not None
    assert root_report.legacy_imported_at == NOW_ISO
    assert root_report.reconciliation is not None
    assert root_report.archive_exists is True

    summary = root_report.archive
    assert summary is not None
    assert summary.exists is True
    assert summary.total_records == 7
    assert summary.unique_video_ids == 7
    assert summary.path_entries == 3
    assert summary.invalid_path_entries == 2
    assert summary.unavailable == 1
    assert summary.bare == 1
    assert summary.missing_paths == 2
    assert summary.duplicate_ids == ()
    assert summary.malformed == ()

    assert dict(root_report.state_counts) == {
        "ready": 3,           # good (migrated), moved (relocated), adopt (adopted)
        "missing": 1,         # miss
        "unavailable": 1,     # unavail
        "retryable_failure": 0,
        "local_failure": 0,
        "tombstoned": 0,
        "legacy": 3,          # bare + escape + absolute path
    }
    assert root_report.total_items == 8

    good = entry_for(report, root, "goodvid0001")
    assert good.legacy_in_archive is True and good.legacy_kind == "path"
    assert good.legacy_relative_path == "Artist/Album/Artist - Good.opus"
    assert good.legacy_path_exists is True and good.legacy_check_archive_would_prune is False
    assert good.legacy_would_skip is True and good.legacy_plan == "skip_archived"
    assert good.new_state == "ready" and good.new_state_origin == "migrated_ready"
    assert good.new_plan_action == "skip_present" and good.new_would_download is False
    assert good.new_relative_path == "Artist/Album/Artist - Good.opus"
    assert good.new_playlist_eligible is True
    assert good.flags == () and good.notes == ()

    missing = entry_for(report, root, "missvid0001")
    assert missing.legacy_check_archive_would_prune is True
    assert missing.legacy_path_exists is False
    assert missing.new_state == "missing" and missing.new_state_origin == "migrated_missing"
    assert missing.new_plan_action == "download_repair" and missing.new_would_download is True
    assert missing.new_relative_path == "Artist/Album/Artist - Gone.opus"
    assert missing.new_playlist_eligible is False
    assert set(missing.flags) == {"legacy_missing_path", "legacy_would_prune_new_repairs"}
    assert "legacy_skip_new_download" not in missing.flags

    moved = entry_for(report, root, "movedvid001")
    assert moved.legacy_relative_path == "Artist/Album/Artist - Old.opus"
    assert moved.legacy_check_archive_would_prune is True
    assert moved.new_state == "ready" and moved.new_state_origin == "moved"
    assert moved.new_relative_path == "Artist/Album/Artist - Moved.opus"
    assert moved.new_plan_action == "skip_present"
    assert moved.new_playlist_eligible is True
    assert set(moved.flags) == {
        "legacy_missing_path",
        "legacy_would_prune_new_present",
        "moved_file",
    }

    unavailable = entry_for(report, root, "unavail0001")
    assert unavailable.legacy_kind == "unavailable"
    assert unavailable.legacy_check_archive_would_prune is False
    assert unavailable.legacy_would_skip is True
    assert unavailable.new_state == "unavailable" and unavailable.new_state_origin == "migrated_unavailable"
    assert unavailable.new_plan_action == "skip_unavailable"
    assert unavailable.new_would_download is False and unavailable.new_playlist_eligible is False
    assert unavailable.flags == ("unavailable_preserved",)

    bare = entry_for(report, root, "barevid0001")
    assert bare.legacy_kind == "bare" and bare.legacy_raw_value == ""
    assert bare.legacy_check_archive_would_prune is False and bare.legacy_would_skip is True
    assert bare.new_state == "legacy" and bare.new_plan_action == "skip_legacy"
    assert bare.new_relative_path is None
    assert bare.flags == ("bare_legacy_preserved",)

    escape = entry_for(report, root, "escapevid01")
    assert escape.legacy_kind == "invalid_path"
    assert escape.legacy_raw_value == "../outside.opus"
    assert escape.legacy_relative_path is None and escape.legacy_path_exists is False
    assert escape.legacy_check_archive_would_prune is False
    assert escape.new_state == "legacy" and escape.new_state_origin == "migrated_invalid_path"
    assert escape.new_plan_action == "skip_legacy"
    assert escape.flags == ("invalid_path_preserved",)

    absolute = entry_for(report, root, "absvid00001")
    assert absolute.legacy_kind == "invalid_path" and absolute.legacy_raw_value == "/etc/passwd"
    assert absolute.flags == ("invalid_path_preserved",)

    adopted = entry_for(report, root, "adoptvid001")
    assert adopted.legacy_in_archive is False and adopted.legacy_kind == "not_archived"
    assert adopted.legacy_would_skip is False and adopted.legacy_plan == "download_new"
    assert adopted.new_state == "ready" and adopted.new_state_origin == "adopted"
    assert adopted.new_relative_path == "Adopted/Someone - Track.opus"
    assert adopted.new_plan_action == "skip_present" and adopted.new_playlist_eligible is True
    assert adopted.flags == ("adopted_untracked",)

    # Highlight lists
    assert root_report.legacy_only_video_ids == ()
    assert root_report.new_only_video_ids == ("adoptvid001",)
    assert [m.video_id for m in root_report.legacy_missing_paths] == ["missvid0001", "movedvid001"]
    missing_repair = root_report.legacy_missing_paths[0]
    assert missing_repair.relative_path == "Artist/Album/Artist - Gone.opus"
    assert missing_repair.new_would_download is True and missing_repair.recovered is False
    moved_repair = root_report.legacy_missing_paths[1]
    assert moved_repair.recovered is True
    assert moved_repair.new_relative_path == "Artist/Album/Artist - Moved.opus"
    assert root_report.adopted_untracked_video_ids == ("adoptvid001",)
    assert root_report.adopted_video_ids == ("adoptvid001",)
    assert root_report.moved_video_ids == ("movedvid001",)
    assert root_report.restored_video_ids == ()
    assert root_report.marked_missing_video_ids == ()
    assert root_report.tombstoned_video_ids == ()
    assert root_report.unavailable_video_ids == ("unavail0001",)
    assert root_report.bare_legacy_video_ids == ("barevid0001",)
    assert root_report.invalid_path_video_ids == ("absvid00001", "escapevid01")
    assert root_report.duplicate_ids == () and root_report.duplicate_paths == ()
    assert root_report.untracked_files == ("Loose/NoId.opus",)
    assert root_report.foreign_files == ("Loose/NoId.opus",)
    assert root_report.unreadable_files == ()
    assert root_report.tombstoned_files == () and root_report.duplicate_id_files == ()
    assert root_report.skipped_symlinks == () and root_report.tracked_id_mismatches == ()
    assert len(root_report.warnings) == 2
    assert any("../outside.opus" in w for w in root_report.warnings)
    assert any("/etc/passwd" in w for w in root_report.warnings)

    recon = root_report.reconciliation
    assert isinstance(recon, LibraryReconciliation)
    assert recon.adopted == (("adoptvid001", "Adopted/Someone - Track.opus"),)
    assert recon.relocated == (
        ("movedvid001", "Artist/Album/Artist - Old.opus", "Artist/Album/Artist - Moved.opus"),
    )
    assert recon.marked_missing == ()
    assert recon.restored_ready == ()
    assert recon.duplicates == () and recon.skipped_tombstones == ()
    assert recon.untracked_foreign == ("Loose/NoId.opus",)
    assert recon.untracked_files == ("Loose/NoId.opus",)
    assert recon.changed is True

    # Text + JSON + run_inventory (never writes).
    text = render_inventory_text(report)
    for needle in (
        "read-only audit",
        "legacy path records with missing files",
        "missvid0001",
        "download_repair",
        "movedvid001",
        "untracked tagged files adopted",
        "adoptvid001",
        "unavailable entries preserved",
        "bare legacy ids preserved",
        "invalid/unsafe legacy paths preserved",
        "Loose/NoId.opus",
        "no root errors",
    ):
        assert needle in text, needle
    payload = inventory_to_dict(report)
    encoded = json.dumps(payload)
    assert json.loads(encoded) == payload
    assert payload["schema_version"] == 1
    assert payload["read_only"] is True and payload["ok"] is True
    assert payload["roots"][0]["root"] == str(root)
    assert [row["video_id"] for row in payload["roots"][0]["entries"]] == sorted(
        row["video_id"] for row in payload["roots"][0]["entries"]
    )

    out: list[str] = []
    assert run_inventory(settings, out=out.append, clock=lambda: NOW, audio_info=info) == EXIT_OK
    assert out == [text]
    out_json: list[str] = []
    assert run_inventory(settings, json_output=True, out=out_json.append, clock=lambda: NOW, audio_info=info) == EXIT_OK
    assert len(out_json) == 1
    assert json.loads(out_json[0]) == payload

    # Still nothing written, no state DB created, downloaded.txt untouched.
    assert snapshot_tree(root) == before
    assert not (root / ".ytm-sync").exists()


# ---------------------------------------------------------------------------
# 2. Existing new-format DB: snapshot read, tombstone/adoption/missing plans
# ---------------------------------------------------------------------------


def test_existing_state_db_snapshot_tombstones_adoption_and_plans(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    for rel in ("A/Good.opus", "A/Missing.opus", "A/ToDelete.opus"):
        touch(root, rel, b"bytes-" + rel.encode())
    (root / ARCHIVE_FILENAME).write_text(
        "\n".join(
            [
                "goodvid0001\tA/Good.opus",
                "missvid0001\tA/Missing.opus",
                "tombvid0001\tA/ToDelete.opus",
                "unavail0001\tUNAVAILABLE",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    info_map = {
        "A/Good.opus": audio("goodvid0001", title="Good", seconds=100),
        "A/Missing.opus": audio("missvid0001", title="Missing", seconds=90),
        "A/ToDelete.opus": audio("tombvid0001", title="Delete", seconds=80),
        "A/Fresh.opus": audio("freshvid001", title="Fresh", seconds=70),
        "A/TombFile.opus": audio("tombvid0001", title="Delete", seconds=80),
    }
    reader = make_audio_info(root, info_map)

    # --- simulate what a previous new-format sync run would have persisted ---
    with StateStore.open(root, read_only=False) as store:
        migrated = migrate_legacy(store, root, now=NOW - timedelta(days=1), audio_info=reader)
        assert migrated.counts["ready"] == 3
        # A READY item whose file has since vanished.
        (root / "A/Missing.opus").unlink()
        # A user-deleted track: tombstone removes the local row.
        store.record_tombstone(
            "tombvid0001", relative_path="A/ToDelete.opus", reason="navidrome_delete", now=NOW - timedelta(hours=2)
        )
        (root / "A/ToDelete.opus").unlink()
        # A stray file carrying the tombstoned video id must never be adopted.
        touch(root, "A/TombFile.opus", b"tomb-file")
        # A brand-new untracked tagged file that adoption should pick up.
        touch(root, "A/Fresh.opus", b"fresh-file")
        # Failure/retry items are planned from their stored timestamps.
        store.record_retryable_failure(
            "retryvid001",
            category="transient",
            message="429 too many requests",
            attempt_count=1,
            next_retry_at=NOW + timedelta(hours=1),
            now=NOW - timedelta(minutes=5),
        )
        store.record_local_failure("localfail01", message="disk full", now=NOW - timedelta(minutes=5))
    before = snapshot_tree(root)

    settings = settings_for([root])
    report = build_inventory(settings, clock=lambda: NOW, audio_info=reader)
    assert snapshot_tree(root) == before
    assert not (root / ".ytm-sync" / "state.sqlite3-wal").exists()
    assert not (root / ".ytm-sync" / "state.sqlite3-shm").exists()
    assert report.ok is True and report.errors == ()

    rr = report.root_for(root)
    assert rr is not None
    assert rr.used_existing_state is True
    assert rr.state_existed_on_disk is True
    assert rr.simulated_migration is False
    assert rr.migration is None
    # Meta written by the earlier migrate_legacy call (NOW - 1 day).
    assert rr.legacy_imported_at == to_iso(NOW - timedelta(days=1))
    assert rr.state_counts == {
        "ready": 2,               # good + fresh (adopted in memory)
        "missing": 1,             # miss
        "unavailable": 1,         # unavail
        "retryable_failure": 1,   # retry
        "local_failure": 1,       # local
        "tombstoned": 1,          # tomb
        "legacy": 0,
    }
    assert rr.total_items == 7

    good = entry_for(report, root, "goodvid0001")
    assert good.new_state == "ready" and good.new_state_origin == "existing_state"
    assert good.new_plan_action == "skip_present" and good.flags == ()

    missing = entry_for(report, root, "missvid0001")
    assert missing.legacy_check_archive_would_prune is True
    assert missing.new_state == "missing" and missing.new_state_origin == "marked_missing"
    assert missing.new_plan_action == "download_repair" and missing.new_would_download is True
    assert set(missing.flags) == {
        "legacy_missing_path",
        "legacy_would_prune_new_repairs",
        "marked_missing",
    }

    tomb = entry_for(report, root, "tombvid0001")
    assert tomb.tombstoned is True and tomb.new_state == "tombstoned"
    assert tomb.new_plan_action == "skip_tombstoned" and tomb.new_would_download is False
    assert tomb.new_relative_path is None and tomb.new_playlist_eligible is False
    assert tomb.legacy_check_archive_would_prune is True  # old check_archive would prune the deleted path
    assert "tombstoned_omitted" in tomb.flags and "legacy_missing_path" in tomb.flags
    assert "tombstoned_legacy_would_download" not in tomb.flags

    fresh = entry_for(report, root, "freshvid001")
    assert fresh.legacy_in_archive is False and fresh.legacy_plan == "download_new"
    assert fresh.new_state == "ready" and fresh.new_state_origin == "adopted"
    assert fresh.new_relative_path == "A/Fresh.opus" and fresh.new_playlist_eligible is True
    assert fresh.flags == ("adopted_untracked",)

    unavail = entry_for(report, root, "unavail0001")
    assert unavail.new_state == "unavailable" and unavail.new_plan_action == "skip_unavailable"
    assert unavail.flags == ("unavailable_preserved",)

    retry = entry_for(report, root, "retryvid001")
    assert retry.legacy_in_archive is False
    assert retry.new_state == "retryable_failure" and retry.new_state_origin == "existing_state"
    assert retry.new_plan_action == "skip_waiting_retry" and retry.new_would_download is False
    assert retry.flags == ()

    local = entry_for(report, root, "localfail01")
    assert local.new_state == "local_failure" and local.new_plan_action == "skip_local_failure"
    assert local.new_would_download is False and local.flags == ()

    assert rr.adopted_video_ids == ("freshvid001",)
    assert rr.adopted_untracked_video_ids == ("freshvid001",)
    assert rr.marked_missing_video_ids == ("missvid0001",)
    assert rr.tombstoned_video_ids == ("tombvid0001",)
    assert rr.unavailable_video_ids == ("unavail0001",)
    assert rr.new_only_video_ids == ("freshvid001", "localfail01", "retryvid001")
    assert rr.legacy_only_video_ids == ()
    assert rr.tombstoned_files == ("A/TombFile.opus",)
    assert rr.untracked_files == ("A/TombFile.opus",)
    assert rr.duplicate_id_files == () and rr.foreign_files == () and rr.unreadable_files == ()
    # Tombstoned files are never adopted into a row for the tombstoned video.
    assert entry_for(report, root, "tombvid0001").new_state == "tombstoned"

    recon = rr.reconciliation
    assert recon is not None
    assert recon.adopted == (("freshvid001", "A/Fresh.opus"),)
    assert recon.marked_missing == (("missvid0001", "A/Missing.opus"),)
    assert recon.skipped_tombstones == ("A/TombFile.opus",)
    assert recon.relocated == () and recon.restored_ready == () and recon.duplicates == ()

    text = render_inventory_text(report)
    assert "existing state database (in-memory snapshot)" in text
    assert "tombstoned videos omitted" in text and "tombvid0001" in text
    assert "untracked tagged files adopted" in text and "freshvid001" in text
    assert "A/TombFile.opus" in text
    payload = inventory_to_dict(report)
    assert json.loads(json.dumps(payload)) == payload
    assert snapshot_tree(root) == before

    # Re-opening read-write afterwards still sees the persisted pre-audit state:
    # nothing from the in-memory simulation leaked to disk.
    with StateStore.open(root, read_only=False) as store:
        assert store.get_item("freshvid001") is None
        # Pre-audit persisted state: missvid was still READY; only the in-memory
        # audit marked it MISSING and freshvid READY.
        assert store.get_item("missvid0001").state is ItemState.READY
        assert store.get_local_file("freshvid001") is None
        assert store.get_item("tombvid0001").state is ItemState.TOMBSTONED
        assert store.get_local_file("tombvid0001") is None
        assert store.get_tombstone("tombvid0001") is not None
        assert store.integrity_check() == []


def test_unavailable_recheck_days_plans_download_recheck(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    (root / ARCHIVE_FILENAME).write_text("oldunavail1\tUNAVAILABLE\n", encoding="utf-8")
    with StateStore.open(root, read_only=False) as store:
        store.record_unavailable(
            "oldunavail1",
            reason="legacy_unavailable",
            message="legacy UNAVAILABLE sentinel",
            now=NOW - timedelta(days=10),
        )
    reader = make_audio_info(root, {})
    # Default recheck_days=0 -> skip.
    report = build_inventory(settings_for([root]), clock=lambda: NOW, audio_info=reader)
    row = entry_for(report, root, "oldunavail1")
    assert row.new_state == "unavailable" and row.new_plan_action == "skip_unavailable"
    assert row.flags == ("unavailable_preserved",)
    # Recheck enabled and last check older than the interval -> recheck due.
    settings = settings_for([root], YTM_SYNC_UNAVAILABLE_RECHECK_DAYS="7")
    report2 = build_inventory(settings, clock=lambda: NOW, audio_info=reader)
    row2 = entry_for(report2, root, "oldunavail1")
    assert row2.new_state == "unavailable" and row2.new_plan_action == "download_recheck"
    assert row2.new_would_download is True and row2.new_playlist_eligible is False
    assert report2.root_for(root).unavailable_video_ids == ("oldunavail1",)


# ---------------------------------------------------------------------------
# 3. Missing / invalid roots and multi-root isolation
# ---------------------------------------------------------------------------


def test_missing_and_non_directory_roots_reported_while_others_continue(tmp_path):
    good_root = tmp_path / "good"
    good_root.mkdir()
    touch(good_root, "A/Good.opus", b"good")
    (good_root / ARCHIVE_FILENAME).write_text("goodvid0001\tA/Good.opus\n", encoding="utf-8")
    missing_root = tmp_path / "does-not-exist"
    file_root = tmp_path / "not-a-dir.txt"
    file_root.write_bytes(b"just a file")
    reader = make_audio_info(good_root, {"A/Good.opus": audio("goodvid0001", title="Good", seconds=3)})
    before = snapshot_tree(tmp_path)

    settings = settings_for([good_root, missing_root, file_root])
    report = build_inventory(settings, clock=lambda: NOW, audio_info=reader)
    assert snapshot_tree(tmp_path) == before
    assert not missing_root.exists()
    assert [r.root for r in report.roots] == [str(good_root), str(missing_root), str(file_root)]
    assert [r.status for r in report.roots] == ["ok", "error", "error"]
    ok_root, missing, not_dir = report.roots
    assert ok_root.entry_for("goodvid0001").new_state == "ready"
    assert missing.error and "does not exist" in missing.error
    assert missing.archive is None and missing.migration is None and missing.reconciliation is None
    assert missing.total_items == 0 and set(missing.state_counts.values()) == {0}
    assert not_dir.error and "not a directory" in not_dir.error
    assert report.ok is False and report.failed is True
    assert len(report.errors) == 2
    assert str(missing_root) in report.errors[0] and "does not exist" in report.errors[0]
    assert str(file_root) in report.errors[1]

    payload = inventory_to_dict(report)
    assert payload["ok"] is False and len(payload["errors"]) == 2
    assert json.loads(json.dumps(payload)) == payload

    text = render_inventory_text(report)
    assert "status: error" in text
    assert str(missing_root) in text and "does not exist" in text
    assert "status: ok" in text
    assert f"Root: {good_root}" in text and "state counts: ready=1" in text
    assert "2 error(s)" in text

    out: list[str] = []
    code = run_inventory(settings, out=out.append, clock=lambda: NOW, audio_info=reader)
    assert code == EXIT_ROOT_FAILURE
    assert out == [text]
    out_json: list[str] = []
    code_json = run_inventory(settings, json_output=True, out=out_json.append, clock=lambda: NOW, audio_info=reader)
    assert code_json == EXIT_ROOT_FAILURE
    parsed = json.loads(out_json[0])
    assert parsed["ok"] is False and len(parsed["roots"]) == 3
    assert snapshot_tree(tmp_path) == before


def test_empty_root_without_archive_or_state_is_ok_and_untouched(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    before = snapshot_tree(tmp_path)
    report = build_inventory(settings_for([root]), clock=lambda: NOW, audio_info=make_audio_info(root, {}))
    assert report.ok is True and report.errors == ()
    rr = report.root_for(root)
    assert rr is not None and rr.status == "ok"
    assert rr.archive is not None and rr.archive.exists is False
    assert rr.archive.total_records == 0 and rr.archive.missing_paths == 0
    assert rr.used_existing_state is False and rr.state_existed_on_disk is False
    assert rr.simulated_migration is True
    assert rr.entries == () and rr.total_items == 0
    assert set(rr.state_counts.values()) == {0}
    assert rr.legacy_missing_paths == ()
    text = render_inventory_text(report)
    assert "legacy archive:" in text and "not found" in text
    assert "no root errors" in text
    assert snapshot_tree(tmp_path) == before
    assert not (root / ".ytm-sync").exists()


# ---------------------------------------------------------------------------
# 4. Duplicate ids/paths, bare, invalid paths
# ---------------------------------------------------------------------------


def test_duplicate_ids_duplicate_paths_bare_and_invalid(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Shared/One.opus", b"shared")
    touch(root, "Dup/Real.opus", b"real")
    (root / ARCHIVE_FILENAME).write_text(
        "\n".join(
            [
                "dupvid00001\tMissing/First.opus",
                "dupvid00001\tDup/Real.opus",          # same id twice: last wins -> ready
                "pathown00001\tShared/One.opus",
                "pathalias001\tShared/One.opus",       # duplicate path (file exists)
                "missown00001\tGone/Shared.opus",
                "missalias001\tGone/Shared.opus",      # duplicate path (file missing)
                "barevid0001",
                "escapevid01\t../outside.opus",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    reader = make_audio_info(
        root,
        {
            "Shared/One.opus": audio("pathown00001", title="Shared"),
            "Dup/Real.opus": audio("dupvid00001", title="Real"),
        },
    )
    before = snapshot_tree(root)
    report = build_inventory(settings_for([root]), clock=lambda: NOW, audio_info=reader)
    assert snapshot_tree(root) == before
    assert report.ok is True
    rr = report.root_for(root)
    assert rr is not None and rr.status == "ok"

    # Archive summary
    s = rr.archive
    assert s.total_records == 8 and s.unique_video_ids == 7
    assert s.path_entries == 5       # dupvid, pathown, pathalias, missown, missalias
    assert s.invalid_path_entries == 1
    assert s.bare == 1 and s.unavailable == 0
    assert s.missing_paths == 2      # missown + missalias recorded paths are absent
    assert s.duplicate_ids == ("dupvid00001",) and s.duplicate_records == 1

    assert rr.duplicate_ids == ("dupvid00001",)
    groups = {g.relative_path: g for g in rr.duplicate_paths}
    assert set(groups) == {"Shared/One.opus", "Gone/Shared.opus"}
    existing_group = groups["Shared/One.opus"]
    assert existing_group.video_ids == ("pathown00001", "pathalias001")
    assert existing_group.owner_video_id == "pathown00001"
    assert existing_group.aliases == ("pathalias001",)
    missing_group = groups["Gone/Shared.opus"]
    assert missing_group.video_ids == ("missown00001", "missalias001")
    assert missing_group.owner_video_id == "missown00001"
    assert missing_group.aliases == ("missalias001",)

    # Duplicate video id: last value wins -> ready at Dup/Real.opus.
    dup = entry_for(report, root, "dupvid00001")
    assert dup.legacy_raw_value == "Dup/Real.opus"
    assert dup.legacy_relative_path == "Dup/Real.opus" and dup.legacy_line_no == 2
    assert dup.new_state == "ready" and dup.new_state_origin == "migrated_ready"
    assert dup.new_relative_path == "Dup/Real.opus" and dup.new_playlist_eligible is True
    assert "duplicate_id" in dup.flags and "legacy_missing_path" not in dup.flags

    owner = entry_for(report, root, "pathown00001")
    assert owner.new_state == "ready" and owner.new_relative_path == "Shared/One.opus"
    assert owner.new_playlist_eligible is True
    assert set(owner.flags) == {"duplicate_legacy_path"}

    alias = entry_for(report, root, "pathalias001")
    assert alias.new_state == "legacy" and alias.new_state_origin == "migrated_duplicate_path"
    assert alias.new_plan_action == "skip_legacy" and alias.new_relative_path is None
    assert alias.new_playlist_eligible is False
    assert set(alias.flags) == {"duplicate_legacy_path", "duplicate_path_alias"}
    assert alias.notes and "already owned by video 'pathown00001'" in alias.notes[0]

    missing_owner = entry_for(report, root, "missown00001")
    assert missing_owner.new_state == "missing" and missing_owner.new_state_origin == "migrated_missing"
    assert missing_owner.new_plan_action == "download_repair"
    assert "duplicate_legacy_path" in missing_owner.flags and "duplicate_path_alias" not in missing_owner.flags
    assert "legacy_would_prune_new_repairs" in missing_owner.flags

    missing_alias = entry_for(report, root, "missalias001")
    assert missing_alias.new_state == "legacy" and missing_alias.new_state_origin == "migrated_duplicate_path"
    assert missing_alias.new_plan_action == "skip_legacy"
    assert {"duplicate_legacy_path", "duplicate_path_alias", "legacy_missing_path"} <= set(missing_alias.flags)

    bare = entry_for(report, root, "barevid0001")
    assert bare.new_state == "legacy" and bare.flags == ("bare_legacy_preserved",)
    escape = entry_for(report, root, "escapevid01")
    assert escape.new_state == "legacy" and escape.flags == ("invalid_path_preserved",)

    assert rr.state_counts == {
        "ready": 2,       # dupvid + pathown
        "missing": 1,     # missown
        "unavailable": 0,
        "retryable_failure": 0,
        "local_failure": 0,
        "tombstoned": 0,
        "legacy": 4,      # pathalias + missalias + bare + escape
    }
    assert rr.total_items == 7
    assert [m.video_id for m in rr.legacy_missing_paths] == ["missalias001", "missown00001"]
    assert rr.bare_legacy_video_ids == ("barevid0001",)
    assert rr.invalid_path_video_ids == ("escapevid01",)
    assert rr.adopted_video_ids == () and rr.moved_video_ids == ()
    assert rr.untracked_files == () and rr.foreign_files == () and rr.unreadable_files == ()
    # warnings: invalid path + two duplicate-path aliases
    assert len(rr.warnings) == 3
    assert sum("already owned by video" in w for w in rr.warnings) == 2
    text = render_inventory_text(report)
    assert "duplicate recorded paths" in text and "Shared/One.opus" in text
    assert "duplicate video ids in archive" in text and "dupvid00001" in text
    assert snapshot_tree(root) == before


# ---------------------------------------------------------------------------
# 5. Audit of untracked / foreign / unreadable / duplicate / mismatched files
# ---------------------------------------------------------------------------


def test_audit_of_untracked_foreign_unreadable_duplicate_and_mismatch(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    files = {
        "A/Owner.opus": b"owner",
        "A/Mismatch.opus": b"mismatch-owner-file",
        "A/Extra.opus": b"extra-duplicate-id",
        "A/Orphan.opus": b"orphan",
        "A/Foreign.opus": b"foreign",
        "A/Broken.opus": b"broken",
        "A/Corrupt.opus": b"corrupt-id",
        "A/TombId.opus": b"tomb-id",
    }
    for rel, data in files.items():
        touch(root, rel, data)
    info_map = {
        "A/Owner.opus": audio("ownervid001", title="Owner"),
        "A/Mismatch.opus": audio("othervid001", title="Other"),
        "A/Extra.opus": audio("ownervid001", title="Owner"),
        "A/Orphan.opus": audio("orphanvid01", title="Orphan"),
        "A/Foreign.opus": audio("", title="Foreign"),
        "A/Broken.opus": RuntimeError("unreadable tags"),
        "A/Corrupt.opus": audio("not a valid id!", title="Corrupt"),
        "A/TombId.opus": audio("tombvid0001", title="Tomb"),
    }
    reader = make_audio_info(root, info_map)
    with StateStore.open(root, read_only=False) as store:
        store.record_ready("ownervid001", LocalFile(video_id="ownervid001", relative_path="A/Owner.opus"), now=NOW)
        store.record_ready("mismatchvid", LocalFile(video_id="mismatchvid", relative_path="A/Mismatch.opus"), now=NOW)
        store.record_tombstone("tombvid0001", relative_path="A/Tomb.opus", reason="navidrome_delete", now=NOW)
        store.set_meta(LEGACY_IMPORTED_META_KEY, NOW_ISO)
    before = snapshot_tree(root)

    report = build_inventory(settings_for([root]), clock=lambda: NOW, audio_info=reader)
    assert snapshot_tree(root) == before
    assert report.ok is True
    rr = report.root_for(root)
    assert rr is not None and rr.status == "ok"
    assert rr.used_existing_state is True and rr.simulated_migration is False

    # Orphan adopted; everything else classified without adoption.
    assert rr.reconciliation is not None
    assert rr.reconciliation.adopted == (("orphanvid01", "A/Orphan.opus"),)
    assert rr.reconciliation.duplicates == (("ownervid001", "A/Extra.opus"),)
    assert rr.reconciliation.skipped_tombstones == ("A/TombId.opus",)
    assert rr.reconciliation.foreign_files == ("A/Corrupt.opus", "A/Foreign.opus")
    assert rr.reconciliation.unreadable_untracked_files == ("A/Broken.opus",)
    assert rr.reconciliation.untracked_foreign == ("A/Broken.opus", "A/Corrupt.opus", "A/Foreign.opus")

    orphan = entry_for(report, root, "orphanvid01")
    assert orphan.new_state == "ready" and orphan.new_state_origin == "adopted"
    assert orphan.flags == ("adopted_untracked",)
    assert entry_for(report, root, "ownervid001").new_state == "ready"
    assert entry_for(report, root, "mismatchvid").new_state == "ready"

    # File-level audit classifications.
    assert rr.untracked_files == (
        "A/Broken.opus",
        "A/Corrupt.opus",
        "A/Extra.opus",
        "A/Foreign.opus",
        "A/TombId.opus",
    )
    assert rr.foreign_files == ("A/Corrupt.opus", "A/Foreign.opus")
    assert rr.unreadable_files == ("A/Broken.opus",)
    assert rr.tombstoned_files == ("A/TombId.opus",)
    assert rr.duplicate_id_files == ("A/Extra.opus",)
    assert [(m.relative_path, m.owner_video_id, m.embedded_video_id) for m in rr.tracked_id_mismatches] == [
        ("A/Mismatch.opus", "mismatchvid", "othervid001")
    ]
    assert any("A/Mismatch.opus" in w and "mismatchvid" in w for w in rr.warnings)
    # Tombstoned video is still tombstoned, has no local row, and its stray file
    # is left untouched (not adopted into READY).
    tomb = entry_for(report, root, "tombvid0001")
    assert tomb.tombstoned is True and tomb.new_state == "tombstoned"
    assert tomb.new_plan_action == "skip_tombstoned"
    assert "tombstoned_omitted" in tomb.flags and "tombstoned_legacy_would_download" in tomb.flags
    assert rr.tombstoned_video_ids == ("tombvid0001",)

    text = render_inventory_text(report)
    assert "foreign/untagged audio files" in text and "A/Foreign.opus" in text
    assert "unreadable audio files" in text and "A/Broken.opus" in text
    assert "files carrying a tombstoned video id" in text and "A/TombId.opus" in text
    assert "extra files sharing an already-owned embedded YouTube id" in text and "A/Extra.opus" in text
    assert "embedded YouTube id differs from their owner" in text and "A/Mismatch.opus" in text
    assert snapshot_tree(root) == before

    # The exported scan helper reports the same classification.
    scan = scan_library_audio(
        root,
        known_paths=["A/Owner.opus", "A/Mismatch.opus", "A/Orphan.opus"],
        audio_info=reader,
    )
    assert isinstance(scan, LibraryScan)
    assert [f.relative_path for f in scan.files] == sorted(files)
    by_path = scan.by_path
    assert by_path["A/Owner.opus"].known is True and by_path["A/Owner.opus"].video_id == "ownervid001"
    assert by_path["A/Mismatch.opus"].known is True and by_path["A/Mismatch.opus"].video_id == "othervid001"
    assert by_path["A/Orphan.opus"].known is True and by_path["A/Orphan.opus"].video_id == "orphanvid01"
    assert by_path["A/Extra.opus"].known is False and by_path["A/Extra.opus"].video_id == "ownervid001"
    assert by_path["A/Corrupt.opus"].video_id == "" and by_path["A/Corrupt.opus"].readable is True
    assert by_path["A/Broken.opus"].readable is False and by_path["A/Broken.opus"].video_id == ""
    assert [f.relative_path for f in scan.adoptable_files] == [
        "A/Extra.opus",
        "A/TombId.opus",
    ]  # untracked + readable + valid id; adoption policy decides tombstone/duplicate
    assert [f.relative_path for f in scan.foreign_files] == ["A/Corrupt.opus", "A/Foreign.opus"]
    assert [f.relative_path for f in scan.unreadable_files] == ["A/Broken.opus"]
    assert scan.to_dict()["root"] == str(root)


def test_scan_library_audio_skips_control_hidden_and_non_audio(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Artist/Song.opus", b"song")
    touch(root, "Artist/Notes.txt", b"text")
    touch(root, "Artist/cover.jpg", b"jpeg")
    touch(root, ".ytm-sync/trash/Deleted.opus", b"trash")
    touch(root, ".hidden/Secret.opus", b"hidden")
    touch(root, "playlists/Thing.opus", b"playlist-dir")
    touch(root, ".tmp_ytdl/raw.webm", b"raw")
    touch(root, "Artist/.dotfile.opus", b"dot")
    mapping = {
        "Artist/Song.opus": audio("songvid0001", title="Song", artists=("Artist",), seconds=12),
        "Artist/.dotfile.opus": audio("dotvid00001", title="Dot"),
    }
    scan = scan_library_audio(root, known_paths=["Artist/Song.opus"], audio_info=make_audio_info(root, mapping))
    assert [f.relative_path for f in scan.files] == ["Artist/.dotfile.opus", "Artist/Song.opus"]
    song = scan.by_path["Artist/Song.opus"]
    assert song.known is True and song.video_id == "songvid0001"
    assert song.format == "opus" and song.size_bytes == 4 and song.mtime_ns == (root / "Artist/Song.opus").stat().st_mtime_ns
    assert song.title == "Song" and song.artists == ("Artist",) and song.duration_seconds == 12
    assert song.readable is True and song.has_artwork is False
    dot = scan.by_path["Artist/.dotfile.opus"]
    assert dot.known is False and dot.video_id == "dotvid00001"
    assert [f.relative_path for f in scan.untracked_files] == ["Artist/.dotfile.opus"]
    # missing root -> empty scan, nothing created
    missing = scan_library_audio(tmp_path / "nope", audio_info=make_audio_info(root, {}))
    assert missing.files == () and not (tmp_path / "nope").exists()


# ---------------------------------------------------------------------------
# 6. reconcile_library direct: mirrors sync events, idempotent, no file writes
# ---------------------------------------------------------------------------


def test_reconcile_library_events_idempotence_and_no_disk_writes(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    # tracked READY whose file vanished -> marked missing
    touch(root, "A/Gone.opus", b"gone")
    # tracked MISSING whose file is back at the frozen path -> restored
    touch(root, "A/Restore.opus", b"restore")
    # tracked READY whose file moved -> relocated
    touch(root, "A/Old.opus", b"old")
    # tracked READY owner with a duplicate extra file carrying the same id
    touch(root, "E/Owner.opus", b"owner")
    # untracked files
    touch(root, "C/Fresh.opus", b"fresh")
    touch(root, "D/Legacy.opus", b"legacy")
    touch(root, "D/Tomb.opus", b"tomb-stray")
    touch(root, "E/Copy.opus", b"copy")
    touch(root, "E/Foreign.opus", b"foreign")
    touch(root, "E/Broken.opus", b"broken")
    info_map = {
        "A/MissingNoFile.opus": audio("", readable=False),
        "A/Restore.opus": audio("restorevid1", title="Restore"),
        "B/New.opus": audio("movevid0001", title="Moved"),
        "C/Fresh.opus": audio("adoptvid001", title="Fresh"),
        "D/Legacy.opus": audio("legacyvid01", title="Legacy"),
        "D/Tomb.opus": audio("tombvid0001", title="Tomb"),
        "E/Owner.opus": audio("ownervid001", title="Owner"),
        "E/Copy.opus": audio("ownervid001", title="Owner"),
        "E/Foreign.opus": audio("", readable=True),
        "E/Broken.opus": RuntimeError("bad tags"),
    }
    reader = make_audio_info(root, info_map)

    with StateStore.open(root, read_only=False) as store:
        store.record_ready("missingvid1", LocalFile(video_id="missingvid1", relative_path="A/Gone.opus"), now=NOW - timedelta(days=1))
        store.record_ready("restorevid1", LocalFile(video_id="restorevid1", relative_path="A/Restore.opus"), now=NOW - timedelta(days=1))
        store.record_missing("restorevid1", now=NOW - timedelta(hours=1))
        store.record_ready("movevid0001", LocalFile(video_id="movevid0001", relative_path="A/Old.opus"), now=NOW - timedelta(days=1))
        store.record_ready("ownervid001", LocalFile(video_id="ownervid001", relative_path="E/Owner.opus"), now=NOW - timedelta(days=1))
        store.record_legacy("legacyvid01", now=NOW - timedelta(days=1))
        store.record_tombstone("tombvid0001", relative_path="D/Gone.opus", reason="navidrome_delete", now=NOW - timedelta(days=1))
        # mutate the filesystem to create each reconciliation situation
        (root / "A/Gone.opus").unlink()
        (root / "A/Old.opus").unlink()  # the moved file now lives at B/New.opus
        touch(root, "B/New.opus", b"moved")
        # sanity: restore file must still exist at its frozen path
        assert (root / "A/Restore.opus").exists()

        # The rw state DB legitimately changes; only library files must not.
        before = snapshot_library(root)
        result = reconcile_library(store, root, now=NOW, audio_info=reader)
        assert isinstance(result, LibraryReconciliation)
        assert snapshot_library(root) == before  # no library file is ever written by reconcile
        assert result.root == root and result.now == NOW
        assert result.changed is True

        # Step 1 marks both vanished READY files missing; the moved one is then
        # relocated to its new path in step 2 (same as the sync reconciliation).
        assert result.marked_missing == (
            ("missingvid1", "A/Gone.opus"),
            ("movevid0001", "A/Old.opus"),
        )
        assert result.restored_ready == (("restorevid1", "A/Restore.opus"),)
        assert result.relocated == (("movevid0001", "A/Old.opus", "B/New.opus"),)
        assert result.adopted == (
            ("adoptvid001", "C/Fresh.opus"),
            ("legacyvid01", "D/Legacy.opus"),
        )
        assert result.duplicates == (("ownervid001", "E/Copy.opus"),)
        assert result.skipped_tombstones == ("D/Tomb.opus",)
        assert result.untracked_foreign == ("E/Broken.opus", "E/Foreign.opus")
        assert result.foreign_files == ("E/Foreign.opus",)
        assert result.unreadable_untracked_files == ("E/Broken.opus",)
        assert result.untracked_files == ("D/Tomb.opus", "E/Broken.opus", "E/Copy.opus", "E/Foreign.opus")
        assert result.duplicate_id_files == ("E/Copy.opus",)
        assert result.tombstoned_files == ("D/Tomb.opus",)

        # State transitions
        assert store.get_item("missingvid1").state is ItemState.MISSING
        kept = store.get_local_file("missingvid1")
        assert kept is not None and kept.relative_path == "A/Gone.opus"

        restored = store.get_item("restorevid1")
        assert restored.state is ItemState.READY
        restored_lf = store.get_local_file("restorevid1")
        assert restored_lf is not None and restored_lf.relative_path == "A/Restore.opus"
        restore_stat = (root / "A/Restore.opus").stat()
        expected_mtime = datetime.fromtimestamp(restore_stat.st_mtime, tz=timezone.utc)
        assert restored_lf.size_bytes == restore_stat.st_size
        assert restored_lf.mtime_ns == restore_stat.st_mtime_ns
        assert restored_lf.tagged_at == expected_mtime and restored_lf.published_at == expected_mtime
        assert restored_lf.artwork_embedded is False and restored_lf.artwork_source == "none"

        moved_item = store.get_item("movevid0001")
        assert moved_item.state is ItemState.READY
        moved_lf = store.get_local_file("movevid0001")
        assert moved_lf is not None and moved_lf.relative_path == "B/New.opus"
        assert moved_lf.format == "opus" and moved_lf.size_bytes == (root / "B/New.opus").stat().st_size

        # Existing non-ready LEGACY item with a tagged file is adopted as READY.
        legacy_item = store.get_item("legacyvid01")
        assert legacy_item.state is ItemState.READY
        legacy_lf = store.get_local_file("legacyvid01")
        assert legacy_lf is not None and legacy_lf.relative_path == "D/Legacy.opus"
        assert legacy_lf.artwork_source == "none"

        adopted_item = store.get_item("adoptvid001")
        assert adopted_item.state is ItemState.READY
        adopted_lf = store.get_local_file("adoptvid001")
        assert adopted_lf is not None and adopted_lf.relative_path == "C/Fresh.opus"

        # Tombstones are untouched and never adopted.
        tomb_item = store.get_item("tombvid0001")
        assert tomb_item.state is ItemState.TOMBSTONED
        assert store.get_local_file("tombvid0001") is None
        assert store.get_tombstone("tombvid0001") is not None
        assert store.get_item("ownervid001").state is ItemState.READY
        assert store.get_local_file("ownervid001").relative_path == "E/Owner.opus"
        assert store.integrity_check() == []

        # Second pass: state is stable; only the persistent un-adoptable files
        # are still reported, and `changed` is false (no transitions).
        second = reconcile_library(store, root, now=NOW + timedelta(minutes=1), audio_info=reader)
        assert snapshot_library(root) == before
        assert second.changed is False
        assert second.adopted == () and second.relocated == () and second.restored_ready == ()
        assert second.marked_missing == ()
        assert second.duplicates == (("ownervid001", "E/Copy.opus"),)
        assert second.skipped_tombstones == ("D/Tomb.opus",)
        assert second.foreign_files == ("E/Foreign.opus",)
        assert second.unreadable_untracked_files == ("E/Broken.opus",)
        assert second.untracked_files == ("D/Tomb.opus", "E/Broken.opus", "E/Copy.opus", "E/Foreign.opus")
        assert store.get_item("tombvid0001").state is ItemState.TOMBSTONED
        assert store.integrity_check() == []

        payload = result.to_dict()
        assert payload["changed"] is True
        assert payload["relocated"] == [
            {"video_id": "movevid0001", "previous_path": "A/Old.opus", "relative_path": "B/New.opus"}
        ]
        assert payload["adopted"][0] == {"video_id": "adoptvid001", "relative_path": "C/Fresh.opus"}
        assert json.loads(json.dumps(payload)) == payload


def test_reconcile_library_on_read_only_snapshot_does_not_create_db(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "A/Owner.opus", b"owner")
    touch(root, "Adopted/New.opus", b"new")
    info_map = {
        "A/Owner.opus": audio("ownervid001", title="Owner"),
        "Adopted/New.opus": audio("newvid00001", title="New"),
    }
    reader = make_audio_info(root, info_map)
    before = snapshot_tree(root)
    with StateStore.open(root, read_only=True) as store:
        # Fresh legacy-only root: seed READY in the in-memory working copy.
        store.record_ready("ownervid001", LocalFile(video_id="ownervid001", relative_path="A/Owner.opus"), now=NOW)
        result = reconcile_library(store, root, now=NOW, audio_info=reader)
        assert result.adopted == (("newvid00001", "Adopted/New.opus"),)
        assert store.get_item("newvid00001").state is ItemState.READY
        assert store.get_local_file("newvid00001").relative_path == "Adopted/New.opus"
    assert snapshot_tree(root) == before
    assert not (root / ".ytm-sync").exists()
