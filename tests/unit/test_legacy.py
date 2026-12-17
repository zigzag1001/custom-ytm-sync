"""Tests for the legacy downloaded.txt parser and migration (real StateStore)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters.legacy import (
    ARCHIVE_FILENAME,
    LEGACY_IMPORTED_META_KEY,
    LegacyArchiveResult,
    LegacyArchiveError,
    MigrationReport,
    assess_legacy_entry,
    is_valid_video_id,
    migrate_legacy,
    normalize_relative_path,
    parse_downloaded_txt,
    resolve_under_root,
)
from ytm_sync.adapters.state import StateStore
from ytm_sync.domain.state_machine import PlannedAction, plan_track
from ytm_sync.models import AudioInfo, ItemState
from ytm_sync.timeutil import to_iso

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
NOW_ISO = to_iso(NOW)


def make_audio_info(mapping: dict[str, AudioInfo]):
    """Return an audio_info callable keyed by path name or raising for a key."""

    def reader(path: Path) -> AudioInfo:
        key = path.name
        if key in mapping:
            value = mapping[key]
            if isinstance(value, Exception):
                raise value
            return value
        return AudioInfo(readable=False)

    return reader


def touch(root: Path, rel: str, data: bytes = b"audio-bytes") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def snapshot_tree(root: Path) -> dict[str, tuple[int, int, bytes]]:
    out: dict[str, tuple[int, int, bytes]] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            st = path.stat()
            out[path.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns, path.read_bytes())
    return out


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Artist/Album/Artist - Track.opus", "Artist/Album/Artist - Track.opus"),
        ("Artist\\Album\\Artist - Track.opus", "Artist/Album/Artist - Track.opus"),
        ("./Artist/./Album//Track.opus", "Artist/Album/Track.opus"),
        ("  Artist/Album/Track.opus  ", "Artist/Album/Track.opus"),
        ("Ärtist/Album/日本語 - Track.opus", "Ärtist/Album/日本語 - Track.opus"),
    ],
)
def test_normalize_relative_path_valid(raw, expected):
    assert normalize_relative_path(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "/etc/passwd",
        "\\server\\share\\track.opus",
        "C:\\Music\\Artist\\Track.opus",
        "c:/music/track.opus",
        "../outside.opus",
        "Artist/../../outside.opus",
        "Artist/Album/..",
        "Artist/Album/",
        "Artist/Album/Track.opus\x00",
        "Artist/Album/with\ttab.opus",
        "Artist/Album/line\nbreak.opus",
        ".",
        "./",
    ],
)
def test_normalize_relative_path_rejects_unsafe(raw):
    assert normalize_relative_path(raw) is None


def test_resolve_under_root_confines_to_root(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    inside = touch(root, "A/B.opus")
    assert resolve_under_root(root, "A/B.opus") == inside.resolve()
    assert resolve_under_root(root, "../escape.opus") is None
    assert resolve_under_root(root, "C:\\evil.opus") is None
    assert resolve_under_root(root, "/abs.opus") is None

    # A symlink inside the root pointing outside must be rejected (skip when
    # the platform/account cannot create symlinks).
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.opus").write_bytes(b"secret")
    link = root / "LinkDir"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available in this environment")
    assert resolve_under_root(root, "LinkDir/secret.opus") is None


def test_is_valid_video_id():
    assert is_valid_video_id("dQw4w9WgXcQ")
    assert is_valid_video_id("vid_1-2")
    assert not is_valid_video_id("")
    assert not is_valid_video_id("has space")
    assert not is_valid_video_id("a/b")
    assert not is_valid_video_id("x" * 65)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parse_missing_file_is_empty_and_does_not_create(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    result = parse_downloaded_txt(archive)
    assert isinstance(result, LegacyArchiveResult)
    assert result.exists is False
    assert result.entries == ()
    assert list(result) == []
    assert len(result) == 0
    assert result.last_wins == {}
    assert not archive.exists()


def test_parse_directory_raises_legacy_archive_error(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    archive.mkdir()
    with pytest.raises(LegacyArchiveError):
        parse_downloaded_txt(archive)


def test_parse_tolerates_bom_crlf_blanks_comments_and_strips(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    archive.write_bytes(
        b"\xef\xbb\xbf# hand written comment\r\n"
        b"\r\n"
        b"  goodvid0001\tArtist/Album/Track.opus  \r\n"
        b"unavail0001\tUNAVAILABLE\r\n"
        b"barevid0001\r\n"
        b"emptyval001\t   \r\n"
        b"winpath0001\tArtist\\Album\\Track.opus\r\n"
        b"\r\n"
    )
    result = parse_downloaded_txt(archive)
    assert result.exists is True
    assert result.comments_ignored == 1
    assert result.blank_lines == 2
    assert result.malformed == ()
    assert [e.video_id for e in result.entries] == [
        "goodvid0001",
        "unavail0001",
        "barevid0001",
        "emptyval001",
        "winpath0001",
    ]
    good, unavail, bare, empty, win = result.entries
    assert (good.raw_value, good.relative_path, good.line_no) == (
        "Artist/Album/Track.opus",
        "Artist/Album/Track.opus",
        3,
    )
    assert (unavail.is_unavailable, unavail.is_bare, unavail.is_path, unavail.relative_path) == (
        True,
        False,
        False,
        None,
    )
    assert (bare.is_unavailable, bare.is_bare, bare.raw_value, bare.relative_path) == (
        False,
        True,
        "",
        None,
    )
    assert empty.is_bare and empty.raw_value == ""
    assert win.is_valid_path and win.relative_path == "Artist/Album/Track.opus"
    # Iterable/indexable like the legacy list contract.
    assert result[0] is good
    assert list(result)[1] is unavail


def test_parse_reports_malformed_lines_and_invalid_paths(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    archive.write_text(
        "\n".join(
            [
                "\tmissing-id.opus",  # empty id
                "UNAVAILABLE",  # sentinel alone is not a video id
                "bad id\tArtist/Track.opus",  # space in id
                "bad/id\tArtist/Track.opus",  # slash in id
                "UNAVAILABLE\tArtist/Track.opus",  # reserved sentinel as id
                "../escape\tArtist/Track.opus",  # traversal in id
                "goodvid0001\t../outside.opus",  # unsafe path, valid id
                "goodvid0002\t/etc/passwd",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = parse_downloaded_txt(archive)
    assert [m.line_no for m in result.malformed] == [1, 2, 3, 4, 5, 6]
    assert all(m.raw and m.reason for m in result.malformed)
    assert [e.video_id for e in result.entries] == ["goodvid0001", "goodvid0002"]
    escape, absolute = result.entries
    assert escape.is_path and escape.is_invalid_path and escape.relative_path is None
    assert escape.raw_value == "../outside.opus"
    assert absolute.is_invalid_path and absolute.raw_value == "/etc/passwd"


def test_duplicate_video_ids_last_wins_but_reported(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    archive.write_text(
        "vid00000001\tA/First.opus\n"
        "vid00000002\tA/Other.opus\n"
        "vid00000003\tA/Third.opus\n"
        "vid00000001\tA/Second.opus\n"
        "vid00000002\tUNAVAILABLE\n"
        "vid00000001\n",
        encoding="utf-8",
    )
    result = parse_downloaded_txt(archive)
    assert [e.video_id for e in result.entries] == [
        "vid00000001",
        "vid00000002",
        "vid00000003",
        "vid00000001",
        "vid00000002",
        "vid00000001",
    ]
    # superseded occurrences only, in file order
    assert [(e.video_id, e.line_no, e.raw_value) for e in result.duplicates] == [
        ("vid00000001", 4, "A/Second.opus"),
        ("vid00000002", 5, "UNAVAILABLE"),
        ("vid00000001", 6, ""),
    ]
    assert result.duplicate_ids == ("vid00000001", "vid00000002")
    winners = result.last_wins
    assert winners["vid00000001"].is_bare  # last value is the bare record
    assert winners["vid00000002"].is_unavailable
    # unique ids keep first-seen order, values are last-wins
    assert [e.video_id for e in result.unique_entries] == [
        "vid00000001",
        "vid00000002",
        "vid00000003",
    ]
    assert winners["vid00000003"].relative_path == "A/Third.opus"


def test_parse_and_assess_never_modify_archive(tmp_path):
    archive = tmp_path / ARCHIVE_FILENAME
    archive.write_text("goodvid0001\tArtist/Album/Track.opus\n", encoding="utf-8")
    before = snapshot_tree(tmp_path)
    result = parse_downloaded_txt(archive)
    touch(tmp_path, "Artist/Album/Track.opus")
    entry = result.last_wins["goodvid0001"]
    assessment = assess_legacy_entry(
        tmp_path,
        entry,
        now=NOW,
        audio_info=make_audio_info({"Track.opus": AudioInfo(readable=True, youtube_id="goodvid0001")}),
    )
    assert assessment.outcome == "ready"
    assert snapshot_tree(tmp_path)["downloaded.txt"] == before["downloaded.txt"]


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


def test_migrate_legacy_full_matrix(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    good = touch(root, "Artist/Album/Artist - Good.opus", b"good-bytes-123")
    good_mtime = datetime.fromtimestamp(good.stat().st_mtime, tz=timezone.utc)
    touch(root, "Artist/Album/Artist - Unreadable.opus", b"broken")
    touch(root, "notes.txt", b"not audio")
    unreadable = AudioInfo(readable=False)
    reader = make_audio_info(
        {
            "Artist - Good.opus": AudioInfo(
                readable=True, youtube_id="goodvid0001", title="Good", has_artwork=True
            ),
            "Artist - Unreadable.opus": unreadable,
            "Artist - Raising.opus": RuntimeError("tag reader blew up"),
            "Artist - Broken.opus": AudioInfo(readable=False, has_artwork=False),
        }
    )
    touch(root, "Artist/Album/Artist - Raising.opus", b"raised")
    archive = root / ARCHIVE_FILENAME
    archive.write_text(
        "\n".join(
            [
                "goodvid0001\tArtist/Album/Artist - Good.opus",
                "unreadvid01\tArtist/Album/Artist - Unreadable.opus",
                "raisevid001\tArtist/Album/Artist - Raising.opus",
                "missvid0001\tArtist/Album/Artist - Gone.opus",
                "unavail0001\tUNAVAILABLE",
                "barevid0001",
                "escapevid01\t../outside.opus",
                "absvid00001\t/etc/passwd",
                "dirvid00001\tArtist/Album",
                "txtvid00001\tnotes.txt",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    before_archive = snapshot_tree(root)["downloaded.txt"]

    with StateStore.open(root, read_only=False) as store:
        report = migrate_legacy(store, root, now=NOW, audio_info=reader)
        assert isinstance(report, MigrationReport)
        assert report.root == root
        assert report.archive_exists is True
        assert report.skipped_already_imported is False
        assert report.imported_at == NOW
        assert report.legacy_imported_at == NOW_ISO
        assert report.duplicates == () and report.malformed == ()
        counts = report.counts
        assert counts == {
            "ready": 3,
            "missing": 1,
            "unavailable": 1,
            "legacy": 1,
            "invalid_path": 4,
            "duplicate_path": 0,
            "skipped_existing": 0,
        }
        assert report.ready_count == 3
        assert report.missing_count == 1
        assert report.unavailable_count == 1
        assert report.legacy_count == 1
        assert report.invalid_path_count == 4
        assert report.total == len(report.entries) == 10

        by_id = report.by_video_id
        assert by_id["goodvid0001"].outcome == "ready"
        assert by_id["missvid0001"].outcome == "missing"
        assert by_id["unavail0001"].outcome == "unavailable"
        assert by_id["barevid0001"].outcome == "legacy"
        for vid in ("escapevid01", "absvid00001", "dirvid00001", "txtvid00001"):
            assert by_id[vid].outcome == "invalid_path"
            assert by_id[vid].state is ItemState.LEGACY
        # invalid path warnings (3 unsafe/absolute + dir + txt = 5 actually)
        warning_text = " ".join(report.warnings)
        assert "../outside.opus" in warning_text
        assert "/etc/passwd" in warning_text
        assert "not a regular file" in warning_text
        assert "not a recognised audio file" in warning_text

        # -- states ---------------------------------------------------------
        states = {item.video_id: item.state for item in store.list_items()}
        assert states["goodvid0001"] is ItemState.READY
        assert states["unreadvid01"] is ItemState.READY
        assert states["raisevid001"] is ItemState.READY
        assert states["missvid0001"] is ItemState.MISSING
        assert states["unavail0001"] is ItemState.UNAVAILABLE
        for vid in ("barevid0001", "escapevid01", "absvid00001", "dirvid00001", "txtvid00001"):
            assert states[vid] is ItemState.LEGACY

        # -- local file facts ----------------------------------------------
        lf = store.get_local_file("goodvid0001")
        assert lf is not None
        assert lf.relative_path == "Artist/Album/Artist - Good.opus"
        assert lf.format == "opus"
        assert lf.size_bytes == good.stat().st_size
        assert lf.mtime_ns == good.stat().st_mtime_ns
        assert lf.tagged_at == good_mtime
        assert lf.artwork_embedded is True
        assert lf.artwork_source == "embedded_existing"
        assert lf.published_at == NOW

        # Unreadable/raising tag readers still become READY with no artwork facts.
        for vid, name in (("unreadvid01", "Unreadable"), ("raisevid001", "Raising")):
            lf = store.get_local_file(vid)
            assert lf is not None and lf.relative_path.endswith(f"Artist - {name}.opus")
            assert lf.artwork_embedded is False
            assert lf.artwork_source == "none"

        # Missing path keeps its frozen local_files row (path + format only).
        missing_lf = store.get_local_file("missvid0001")
        assert missing_lf is not None
        assert missing_lf.relative_path == "Artist/Album/Artist - Gone.opus"
        assert missing_lf.format == "opus"
        assert missing_lf.size_bytes is None and missing_lf.mtime_ns is None
        assert missing_lf.tagged_at is None and missing_lf.published_at is None
        assert missing_lf.artwork_embedded is False

        # No local rows for unavailable / legacy / invalid entries.
        for vid in ("unavail0001", "barevid0001", "escapevid01", "absvid00001", "dirvid00001", "txtvid00001"):
            assert store.get_local_file(vid) is None

        # -- unavailable fields --------------------------------------------
        unavail = store.get_item("unavail0001")
        assert unavail is not None
        assert unavail.unavailable_reason == "legacy_unavailable"
        assert unavail.last_error == "legacy UNAVAILABLE sentinel"
        assert unavail.unavailable_at == NOW

        # -- planner sees the missing item as repair ------------------------
        decision = plan_track(ItemState.MISSING, now=NOW)
        assert decision.action is PlannedAction.DOWNLOAD_REPAIR

        # -- meta ------------------------------------------------------------
        assert store.get_meta(LEGACY_IMPORTED_META_KEY) == NOW_ISO
        assert store.legacy_imported == NOW_ISO

    # The archive is only ever read.
    assert snapshot_tree(root)["downloaded.txt"] == before_archive
    assert archive.read_text(encoding="utf-8").startswith("goodvid0001\t")


def test_migrate_missing_archive_sets_meta_and_creates_nothing(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    before = snapshot_tree(root)
    with StateStore.open(root, read_only=False) as store:
        report = migrate_legacy(store, root, now=NOW)
        assert report.archive_exists is False
        assert report.entries == ()
        assert report.total == 0
        assert report.imported_at == NOW
        assert store.get_meta(LEGACY_IMPORTED_META_KEY) == NOW_ISO
    assert not (root / ARCHIVE_FILENAME).exists()
    after = snapshot_tree(root)
    after.pop(".ytm-sync/state.sqlite3", None)
    assert after == before


def test_migrate_is_idempotent_and_never_resurrects_existing_or_tombstoned(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Artist/Album/Artist - Good.opus", b"good")
    touch(root, "Artist/Album/Artist - Tomb.opus", b"tomb")
    touch(root, "Artist/Album/Artist - Legacy.opus", b"legacy")
    (root / ARCHIVE_FILENAME).write_text(
        "\n".join(
            [
                "goodvid0001\tArtist/Album/Artist - Good.opus",
                "tombvid0001\tArtist/Album/Artist - Tomb.opus",
                "barevid0001\tArtist/Album/Artist - Legacy.opus",
                "newvid00001\tArtist/Album/Artist - New.opus",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    reader = make_audio_info({})
    with StateStore.open(root, read_only=False) as store:
        # Pre-existing state: READY good at a different path, tombstone tomb,
        # and a bare LEGACY entry for barevid0001 that the archive now maps to
        # a file.  None of these may be overwritten by the import.
        touch(root, "Existing/Good.opus", b"existing")
        from ytm_sync.models import LocalFile

        store.record_ready(
            "goodvid0001",
            LocalFile(video_id="goodvid0001", relative_path="Existing/Good.opus"),
            now=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        store.record_tombstone(
            "tombvid0001", relative_path="Artist/Album/Artist - Tomb.opus", reason="navidrome_delete", now=NOW
        )
        store.record_legacy("barevid0001", now=NOW)
        store.set_meta(LEGACY_IMPORTED_META_KEY, "old-marker")

        report = migrate_legacy(store, root, now=NOW, audio_info=reader)
        # meta was already present: this call must be a no-op.
        assert report.skipped_already_imported is True
        assert report.entries == ()
        assert store.get_meta(LEGACY_IMPORTED_META_KEY) == "old-marker"
        assert store.get_item("newvid00001") is None

        # force=True re-imports but still never overrides existing items.
        touch(root, "Artist/Album/Artist - New.opus", b"new")
        forced = migrate_legacy(store, root, now=NOW, audio_info=reader, force=True)
        assert forced.skipped_already_imported is False
        assert forced.counts["skipped_existing"] == 3
        assert forced.counts["ready"] == 1
        assert forced.counts["missing"] == 0
        assert store.get_item("newvid00001").state is ItemState.READY
        assert store.get_meta(LEGACY_IMPORTED_META_KEY) == NOW_ISO

        good = store.get_item("goodvid0001")
        assert good.state is ItemState.READY
        lf = store.get_local_file("goodvid0001")
        assert lf is not None and lf.relative_path == "Existing/Good.opus"
        tomb = store.get_item("tombvid0001")
        assert tomb.state is ItemState.TOMBSTONED
        assert store.get_local_file("tombvid0001") is None
        assert store.get_tombstone("tombvid0001") is not None
        bare = store.get_item("barevid0001")
        assert bare.state is ItemState.LEGACY
        assert store.get_local_file("barevid0001") is None
        # the tombstoned/legacy videos' files are not adopted by migration
        assert store.get_local_file("newvid00001").relative_path == "Artist/Album/Artist - New.opus"


def test_migrate_duplicate_video_ids_last_wins(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Artist/Album/Artist - Real.opus", b"real")
    (root / ARCHIVE_FILENAME).write_text(
        "dupvid00001\tArtist/Album/Artist - Missing.opus\n"
        "dupvid00001\tArtist/Album/Artist - Real.opus\n",
        encoding="utf-8",
    )
    with StateStore.open(root, read_only=False) as store:
        report = migrate_legacy(store, root, now=NOW, audio_info=make_audio_info({}))
        assert len(report.entries) == 1
        assert report.entries[0].outcome == "ready"
        assert report.entries[0].relative_path == "Artist/Album/Artist - Real.opus"
        assert [(d.video_id, d.line_no) for d in report.duplicates] == [("dupvid00001", 2)]
        assert store.get_item("dupvid00001").state is ItemState.READY
        lf = store.get_local_file("dupvid00001")
        assert lf is not None and lf.relative_path == "Artist/Album/Artist - Real.opus"
        assert len(store.list_items()) == 1


@pytest.mark.parametrize("existing", [True, False])
def test_migrate_duplicate_paths_single_owner_aliases(tmp_path, existing):
    root = tmp_path / "lib"
    root.mkdir()
    if existing:
        touch(root, "Artist/Album/Shared.opus", b"shared")
        target = "Artist/Album/Shared.opus"
    else:
        target = "Artist/Album/Gone.opus"
    (root / ARCHIVE_FILENAME).write_text(
        f"ownervid001\t{target}\n"
        f"aliasvid001\t{target}\n"
        f"aliasvid002\t{target}\n",
        encoding="utf-8",
    )
    with StateStore.open(root, read_only=False) as store:
        report = migrate_legacy(store, root, now=NOW, audio_info=make_audio_info({}))
        expected_outcome = "ready" if existing else "missing"
        assert report.counts[expected_outcome] == 1
        assert report.counts["duplicate_path"] == 2
        assert [e.outcome for e in report.entries] == [
            expected_outcome,
            "duplicate_path",
            "duplicate_path",
        ]
        assert len(report.warnings) == 2
        assert "already owned by video 'ownervid001'" in report.warnings[0]
        assert store.get_item("ownervid001").state is (
            ItemState.READY if existing else ItemState.MISSING
        )
        owner_lf = store.get_local_file("ownervid001")
        assert owner_lf is not None and owner_lf.relative_path == target
        assert len(store.list_local_files()) == 1
        for alias in ("aliasvid001", "aliasvid002"):
            assert store.get_item(alias).state is ItemState.LEGACY
            assert store.get_local_file(alias) is None
        assert store.integrity_check() == []


def test_migrate_duplicate_path_respects_preexisting_owner(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "A/Shared.opus", b"shared")
    (root / ARCHIVE_FILENAME).write_text("newvid00001\tA/Shared.opus\n", encoding="utf-8")
    from ytm_sync.models import LocalFile

    with StateStore.open(root, read_only=False) as store:
        # Existing state owns the path under another id -> new archive entry
        # must become a legacy alias instead of violating UNIQUE(path).
        touch(root, "B/Other.opus", b"other")
        store.record_ready(
            "previd00001",
            LocalFile(video_id="previd00001", relative_path="A/Shared.opus"),
            now=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        report = migrate_legacy(store, root, now=NOW, audio_info=make_audio_info({}))
        assert report.by_video_id["newvid00001"].outcome == "duplicate_path"
        assert store.get_item("newvid00001").state is ItemState.LEGACY
        assert store.get_local_file("newvid00001") is None
        assert store.get_local_file("previd00001").relative_path == "A/Shared.opus"
        assert store.integrity_check() == []


def test_migrate_works_on_read_only_in_memory_snapshot(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    touch(root, "Artist/Album/Artist - Good.opus", b"good")
    (root / ARCHIVE_FILENAME).write_text(
        "goodvid0001\tArtist/Album/Artist - Good.opus\n"
        "unavail0001\tUNAVAILABLE\n"
        "missvid0001\tArtist/Album/Artist - Gone.opus\n",
        encoding="utf-8",
    )
    before = snapshot_tree(root)
    with StateStore.open(root, read_only=True) as store:
        assert store.in_memory is True and store.writable is True and store.is_new is True
        report = migrate_legacy(store, root, now=NOW, audio_info=make_audio_info({}))
        assert report.counts["ready"] == 1 and report.counts["missing"] == 1
        assert store.get_item("goodvid0001").state is ItemState.READY
        assert store.get_item("missvid0001").state is ItemState.MISSING
        assert store.get_meta(LEGACY_IMPORTED_META_KEY) == NOW_ISO
    # Nothing was created on disk: no .ytm-sync, no sqlite files.
    assert snapshot_tree(root) == before
    assert not (root / ".ytm-sync").exists()
