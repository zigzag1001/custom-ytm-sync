"""Tests for snapshot-derived M3U8 playlist rendering and regeneration.

Uses the real SQLite StateStore, real WriteGate and real filesystem; audio tag
facts are injected through ``audio_info`` except for one real ffmpeg+mutagen
integration test at the bottom.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters.fs import WriteGate
from ytm_sync.adapters.state import StateStore
from ytm_sync.domain.naming import sanitize_component
from ytm_sync.errors import ReadOnlyViolation
from ytm_sync.models import AudioInfo, LocalFile, SourceKind, SourceRecord
from ytm_sync.services.playlists import (
    OmittedEntry,
    PlaylistRegenerationReport,
    PlaylistRender,
    PlaylistTrack,
    PlaylistWriteResult,
    regenerate_for_sources,
    regenerate_playlists,
    render_playlist,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
FFMPEG = shutil.which("ffmpeg")


def make_audio_map(root: Path, mapping: dict[str, AudioInfo]):
    def reader(path: Path) -> AudioInfo:
        try:
            rel = Path(path).relative_to(root).as_posix()
        except ValueError:
            rel = Path(path).name
        return mapping.get(rel, AudioInfo(readable=False))

    return reader


def add_ready(store: StateStore, root: Path, video_id: str, rel: str, data: bytes = b"x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    store.record_ready(video_id, LocalFile(video_id=video_id, relative_path=rel), now=NOW)
    return path


def add_source(
    store: StateStore,
    *,
    title: str,
    youtube_id: str,
    members: list[str] | None = None,
    kind: SourceKind = SourceKind.PLAYLIST,
    url: str = "",
    active: bool = True,
) -> SourceRecord:
    source = store.upsert_source(
        kind=kind,
        youtube_id=youtube_id,
        url=url or f"https://music.youtube.com/playlist?list={youtube_id}",
        title=title,
        active=active,
        now=NOW,
    )
    if members is not None:
        store.replace_source_members(source.id, members, now=NOW)
    return store.get_source(source.id) or source


def snapshot_tree(root: Path) -> dict[str, tuple[int, int, bytes] | str]:
    """All files (size, mtime_ns, bytes) and directories under root."""

    out: dict[str, tuple[int, int, bytes] | str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        for name in sorted(dirnames):
            out[(current / name).relative_to(root).as_posix() + "/"] = "dir"
        for name in sorted(filenames):
            path = current / name
            st = path.stat()
            out[path.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns, path.read_bytes())
    return out


def playlist_snapshot(root: Path) -> dict[str, tuple[int, int, bytes]]:
    return {
        key: value
        for key, value in snapshot_tree(root).items()
        if isinstance(value, tuple) and key.startswith("playlists/")
    }


# ---------------------------------------------------------------------------
# Pure render
# ---------------------------------------------------------------------------


def test_render_exact_content_order_duplicates_omissions_and_display(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - One.opus")
        add_ready(store, root, "vid00000002", "A/Alb/A - Two.opus")
        add_ready(store, root, "vid00000003", "A/Alb/A - Three.opus")
        add_ready(store, root, "vid00000004", "A/Alb/A - Four.opus")
        add_ready(store, root, "vid00000005", "A/Alb/A - Five.opus")
        six = add_ready(store, root, "vid00000006", "A/Alb/A - Six.opus")
        six.unlink()  # physical file vanished; state is still READY (render is read-only)
        store.record_unavailable("vid00000007", reason="copyright", message="removed", now=NOW)
        store.record_legacy("vid00000008", now=NOW)
        store.record_retryable_failure(
            "vid00000009",
            category="transient",
            message="429",
            attempt_count=1,
            next_retry_at=NOW + timedelta(hours=1),
            now=NOW,
        )
        store.record_local_failure("vid00000010", message="disk full", now=NOW)
        store.record_tombstone(
            "vid00000004", relative_path="A/Alb/A - Four.opus", reason="navidrome_delete", now=NOW
        )
        store.record_missing("vid00000005", now=NOW)

        source = add_source(
            store,
            title="My Mix",
            youtube_id="PLmix0000001",
            members=[
                "vid00000001",
                "vid00000007",
                "vid00000002",
                "vid00000003",
                "vid00000004",
                "vid00000005",
                "vid00000006",
                "vid00000008",
                "vid00000009",
                "vid00000010",
                "vid00000011",  # never tracked
                "vid00000002",  # duplicate snapshot entry preserved
            ],
        )
        info = make_audio_map(
            root,
            {
                "A/Alb/A - One.opus": AudioInfo(
                    readable=True, title="One", artists=("Alpha", "Beta"), duration_seconds=125
                ),
                "A/Alb/A - Two.opus": AudioInfo(
                    readable=True, title="Two", artists=(), duration_seconds=42
                ),
                "A/Alb/A - Three.opus": AudioInfo(
                    readable=True, title="", artists=("Gamma",), duration_seconds=-1
                ),
            },
        )
        render = render_playlist(store, root, source, audio_info=info)
        assert isinstance(render, PlaylistRender)
        assert render.source_id == source.id
        assert render.youtube_id == "PLmix0000001"
        assert render.kind == "playlist"
        assert render.title == "My Mix"
        assert render.filename == "My Mix.m3u8"
        assert render.relative_path == "playlists/My Mix.m3u8"
        assert render.path == root / "playlists" / "My Mix.m3u8"

        assert render.included_video_ids == (
            "vid00000001",
            "vid00000002",
            "vid00000003",
            "vid00000002",
        )
        assert render.durations == (125, 42, -1, 42)
        assert render.included == 4

        expected = (
            "#EXTM3U\n"
            "#PLAYLIST:My Mix\n"
            "\n"
            "#EXTINF:125,Alpha, Beta - One\n"
            "../A/Alb/A - One.opus\n"
            "\n"
            "#EXTINF:42,Two\n"
            "../A/Alb/A - Two.opus\n"
            "\n"
            "#EXTINF:-1,A - Three\n"
            "../A/Alb/A - Three.opus\n"
            "\n"
            "#EXTINF:42,Two\n"
            "../A/Alb/A - Two.opus\n"
        )
        assert render.content == expected
        assert render.content.endswith("\n") and not render.content.endswith("\n\n")

        first, second, third, fourth = render.tracks
        assert isinstance(first, PlaylistTrack)
        assert first.relative_path == "A/Alb/A - One.opus"
        assert first.playlist_path == "../A/Alb/A - One.opus"
        assert first.display == "Alpha, Beta - One"
        assert first.title == "One" and first.artists == ("Alpha", "Beta")
        assert second.display == "Two" and second.artists == ()
        assert third.display == "A - Three" and third.title == "" and third.artists == ()
        assert fourth.video_id == "vid00000002"

        # Omitted entries: snapshot order, one per occurrence, with reasons.
        assert [(o.video_id, o.reason, o.position) for o in render.omitted] == [
            ("vid00000007", "unavailable", 1),
            ("vid00000004", "tombstoned", 4),
            ("vid00000005", "missing", 5),
            ("vid00000006", "file_missing", 6),
            ("vid00000008", "legacy", 7),
            ("vid00000009", "retryable_failure", 8),
            ("vid00000010", "local_failure", 9),
            ("vid00000011", "not_downloaded", 10),
        ]
        omitted = {o.video_id: o for o in render.omitted}
        assert isinstance(omitted["vid00000007"], OmittedEntry)
        assert omitted["vid00000007"].detail == "copyright"
        assert render.omitted_count == 8

        # Pure read: the vanished READY item is not mutated, nothing written.
        assert store.get_item("vid00000006").state.value == "ready"
        assert store.get_local_file("vid00000006") is not None
        assert not (root / "playlists").exists()
        assert store.get_item("vid00000004").state.value == "tombstoned"
        assert store.get_local_file("vid00000004") is None
        # to_dict is JSON-friendly and carries the content.
        data = render.to_dict()
        assert data["included"] == 4 and data["omitted"] == 8
        assert data["content"] == expected
        assert data["tracks"][0]["playlist_path"] == "../A/Alb/A - One.opus"
    finally:
        store.close()


def test_render_unreadable_audio_falls_back_to_filename_stem(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "Art/Alb/Artist - Broken.opus")
        add_ready(store, root, "vid00000002", "Art/Alb/Artist - Good.opus")
        source = add_source(store, title="Mix", youtube_id="PL1", members=["vid00000001", "vid00000002"])

        def reader(path: Path) -> AudioInfo:
            if path.name == "Artist - Broken.opus":
                raise RuntimeError("mutagen exploded")
            return AudioInfo(readable=True, title="Good Song", artists=("Artist",), duration_seconds=7)

        render = render_playlist(store, root, source, audio_info=reader)
        assert render.included_video_ids == ("vid00000001", "vid00000002")
        assert render.tracks[0].display == "Artist - Broken"
        assert render.tracks[0].duration_seconds == -1
        assert render.tracks[1].display == "Artist - Good Song"
        assert render.tracks[1].duration_seconds == 7
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Read-only planning vs writes
# ---------------------------------------------------------------------------


def test_regenerate_read_only_never_writes_and_reports_would_write(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - One.opus")
        add_ready(store, root, "vid00000002", "A/Alb/A - Two.opus")
        source = add_source(store, title="Mix", youtube_id="PL1", members=["vid00000001", "vid00000002"])
        info = make_audio_map(
            root,
            {
                "A/Alb/A - One.opus": AudioInfo(readable=True, title="One", artists=("A",), duration_seconds=10),
                "A/Alb/A - Two.opus": AudioInfo(readable=True, title="Two", artists=("A",), duration_seconds=20),
            },
        )
        before = snapshot_tree(root)

        report = regenerate_playlists(store, root, read_only=True, audio_info=info)
        assert isinstance(report, PlaylistRegenerationReport)
        assert report.read_only is True and report.root == root
        assert report.playlists_dir == root / "playlists"
        assert report.errors == () and report.failed is False
        assert len(report.results) == len(report.entries) == len(report.playlists) == 1
        result = report.results[0]
        assert isinstance(result, PlaylistWriteResult)
        assert result.status == "would_write"
        assert result.changed is True and result.would_write is True and result.written is False
        assert result.existed is False and result.read_only is True
        assert result.filename == "Mix.m3u8" and result.relative_path == "playlists/Mix.m3u8"
        assert result.title == "Mix" and result.included == 2 and result.omitted == 0
        assert result.included_video_ids == ("vid00000001", "vid00000002")
        assert result.failed is False
        # Unified diff for a new file.
        assert "--- /dev/null" in result.diff
        assert "+++ b/playlists/Mix.m3u8" in result.diff
        assert "+#EXTM3U" in result.diff and "+#EXTINF:10,A - One" in result.diff
        assert result.diff_summary == "new file (2 tracks)"
        assert report.counts["would_write"] == 1
        assert report.would_write_count == 1 and report.unchanged_count == 0
        assert report.changed is True

        # Read-only: identical tree, no playlists dir, no temp files, no mtime change.
        assert snapshot_tree(root) == before
        assert not (root / "playlists").exists()
    finally:
        store.close()


def test_read_write_skips_unchanged_detects_update_and_rewrites_only_when_needed(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - One.opus")
        add_ready(store, root, "vid00000002", "A/Alb/A - Two.opus")
        source = add_source(store, title="Mix", youtube_id="PL1", members=["vid00000001", "vid00000002"])
        info = make_audio_map(
            root,
            {
                "A/Alb/A - One.opus": AudioInfo(readable=True, title="One", artists=("A",), duration_seconds=10),
                "A/Alb/A - Two.opus": AudioInfo(readable=True, title="Two", artists=("A",), duration_seconds=20),
            },
        )
        expected = render_playlist(store, root, source, audio_info=info).content

        # First write creates the playlists directory lazily and writes the file.
        gate = WriteGate(read_only=False, root=root)
        calls: list[str] = []
        original_atomic = gate.atomic_write_text

        def spy_atomic(path, text, encoding="utf-8"):
            calls.append(Path(path).name)
            return original_atomic(path, text, encoding=encoding)

        gate.atomic_write_text = spy_atomic  # type: ignore[method-assign]
        first = regenerate_playlists(store, root, read_only=False, gate=gate, audio_info=info)
        assert first.errors == () and first.failed is False
        first_result = first.results[0]
        assert first_result.status == "written"
        assert first_result.changed is True and first_result.written is True and first_result.existed is False
        assert first_result.diff_summary == "new file (2 tracks)"
        assert calls == ["Mix.m3u8"]
        target = root / "playlists" / "Mix.m3u8"
        assert target.read_text(encoding="utf-8") == expected
        assert target.read_bytes() == expected.encode("utf-8")
        assert first.counts["written"] == 1 and first.written_count == 1
        assert first.changed is True

        # Second write: identical content -> unchanged, no atomic write, mtime untouched.
        mtime_before = target.stat().st_mtime_ns
        second = regenerate_playlists(store, root, read_only=False, gate=gate, audio_info=info)
        second_result = second.results[0]
        assert second_result.status == "unchanged"
        assert second_result.changed is False and second_result.unchanged is True
        assert second_result.diff == "" and second_result.diff_summary == ""
        assert second_result.existed is True
        assert calls == ["Mix.m3u8"]  # no new write
        assert target.stat().st_mtime_ns == mtime_before
        assert second.errors == () and second.changed is False
        assert second.counts["unchanged"] == 1 and second.unchanged_count == 1

        # Read-only against matching content: unchanged, empty diff.
        ro = regenerate_playlists(store, root, read_only=True, audio_info=info)
        assert ro.results[0].status == "unchanged"
        assert ro.results[0].changed is False and ro.results[0].diff == ""

        # Drift on disk: read-only reports would_update + diff, leaves disk alone.
        target.write_text(expected + "# stale line\n", encoding="utf-8")
        before = snapshot_tree(root)
        ro_drift = regenerate_playlists(store, root, read_only=True, audio_info=info)
        drift = ro_drift.results[0]
        assert drift.status == "would_update"
        assert drift.changed is True and drift.existed is True and drift.would_write is True
        assert "-# stale line" in drift.diff
        assert drift.diff_summary.startswith("+") and "tracks)" in drift.diff_summary
        assert ro_drift.counts["would_update"] == 1 and ro_drift.changed is True
        assert snapshot_tree(root) == before
        assert target.read_text(encoding="utf-8") == expected + "# stale line\n"

        # Read-write repairs the drift -> updated, content restored.
        fixed = regenerate_playlists(store, root, read_only=False, gate=gate, audio_info=info)
        fixed_result = fixed.results[0]
        assert fixed_result.status == "updated"
        assert fixed_result.changed is True and fixed_result.written is True and fixed_result.existed is True
        assert target.read_text(encoding="utf-8") == expected
        assert calls == ["Mix.m3u8", "Mix.m3u8"]
        assert fixed.counts["updated"] == 1

        # Snapshot change (a track removed from the playlist) -> updated content.
        store.replace_source_members(source.id, ["vid00000002"], now=NOW + timedelta(minutes=5))
        changed = regenerate_playlists(store, root, read_only=False, gate=gate, audio_info=info)
        result = changed.results[0]
        assert result.status == "updated"
        assert result.included == 1 and result.omitted == 0
        assert result.included_video_ids == ("vid00000002",)
        assert "-#EXTINF:10,A - One" in result.diff
        assert "-../A/Alb/A - One.opus" in result.diff
        assert result.diff_summary == "+0 -3 lines (2 -> 1 tracks)" or "tracks)" in result.diff_summary
        content = target.read_text(encoding="utf-8")
        assert content == (
            "#EXTM3U\n#PLAYLIST:Mix\n\n#EXTINF:20,A - Two\n../A/Alb/A - Two.opus\n"
        )
        assert render_playlist(store, root, store.get_source(source.id), audio_info=info).content == content

        # Default gate when gate=None also writes (no gate passed).
        store.replace_source_members(source.id, ["vid00000001", "vid00000002"], now=NOW + timedelta(minutes=6))
        direct = regenerate_playlists(store, root, read_only=False, audio_info=info)
        assert direct.results[0].status == "updated"
        assert target.read_text(encoding="utf-8") == expected
    finally:
        store.close()


def test_zero_member_and_track_or_inactive_sources(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_source(store, title="Empty List", youtube_id="PLEmpty00001", members=[])
        add_source(
            store,
            title="Album: Deluxe?",
            youtube_id="OLAK5uy_album1",
            members=[],
            kind=SourceKind.ALBUM,
            url="https://music.youtube.com/playlist?list=OLAK5uy_album1",
        )
        add_source(store, title="Single Track", youtube_id="vid00000001", members=["vid00000001"], kind=SourceKind.TRACK)
        add_source(store, title="Inactive Mix", youtube_id="PLInactive01", members=[], active=False)
        before = snapshot_tree(root)

        ro = regenerate_playlists(store, root, read_only=True)
        assert [r.title for r in ro.results] == ["Empty List", "Album: Deluxe?"]
        assert [r.status for r in ro.results] == ["would_write", "would_write"]
        empty, album = ro.results
        assert empty.content == "#EXTM3U\n#PLAYLIST:Empty List\n"
        assert empty.included == 0 and empty.included_video_ids == () and empty.durations == ()
        assert album.filename == sanitize_component("Album: Deluxe?") + ".m3u8"
        assert album.content == f"#EXTM3U\n#PLAYLIST:Album: Deluxe?\n"
        assert snapshot_tree(root) == before
        assert not (root / "playlists").exists()

        rw = regenerate_playlists(store, root, read_only=False)
        assert [r.status for r in rw.results] == ["written", "written"]
        assert rw.errors == ()
        assert (root / "playlists" / "Empty List.m3u8").read_text(encoding="utf-8") == (
            "#EXTM3U\n#PLAYLIST:Empty List\n"
        )
        assert (root / "playlists" / album.filename).exists()
        assert not (root / "playlists" / "Single Track.m3u8").exists()
        assert not (root / "playlists" / "Inactive Mix.m3u8").exists()
        assert sorted(p.name for p in (root / "playlists").iterdir()) == sorted(
            ["Empty List.m3u8", album.filename]
        )

        # Explicit selection: inactive/track sources are skipped, duplicates deduped.
        only_album = regenerate_for_sources(
            store,
            root,
            [
                store.find_source_by_url("https://music.youtube.com/playlist?list=PLInactive01"),
                store.find_source_by_url("https://music.youtube.com/playlist?list=vid00000001"),
                store.get_source(album.source_id),
                store.get_source(album.source_id),
            ],
            read_only=True,
        )
        assert [r.title for r in only_album.results] == ["Album: Deluxe?"]
        assert only_album.results[0].status == "unchanged"
    finally:
        store.close()

    # A root with only track/inactive sources: read-write creates no playlists dir.
    root2 = tmp_path / "lib2"
    root2.mkdir()
    store2 = StateStore.open(root2, read_only=False)
    try:
        add_source(store2, title="Track", youtube_id="vid00000001", members=[], kind=SourceKind.TRACK)
        add_source(store2, title="Off", youtube_id="PLoff", members=[], active=False)
        report = regenerate_playlists(store2, root2, read_only=False)
        assert report.results == () and report.errors == ()
        assert report.failed is False and report.changed is False
        assert report.counts == {
            "written": 0,
            "updated": 0,
            "unchanged": 0,
            "would_write": 0,
            "would_update": 0,
            "failed": 0,
        }
        assert not (root2 / "playlists").exists()
    finally:
        store2.close()


# ---------------------------------------------------------------------------
# Filenames / title sanitisation
# ---------------------------------------------------------------------------


def test_title_sanitization_fallback_and_header_single_line(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        cases = [
            ("AC/DC: Best? <Mix> \"Live\" | 100% ", "PLclean00001", "AC/DC: Best? <Mix> \"Live\" | 100%"),
            ("  Spaced Out  ", "PLspace00001", "Spaced Out"),
            ("", "PLfallback01", "PLfallback01"),
            ("   ", "PLfallback02", "PLfallback02"),
            ("Line1\nLine2\r\nLine3", "PLmulti00001", "Line1 Line2 Line3"),
        ]
        for index, (raw_title, youtube_id, expected_title) in enumerate(cases):
            source = add_source(store, title=raw_title, youtube_id=youtube_id, members=[])
            render = render_playlist(store, root, source)
            assert render.title == expected_title, raw_title
            assert render.content == f"#EXTM3U\n#PLAYLIST:{expected_title}\n"
            assert render.filename == sanitize_component(expected_title, fallback=youtube_id) + ".m3u8"
            assert render.filename.endswith(".m3u8")
            assert "/" not in render.filename and "\\" not in render.filename and "\n" not in render.filename
            assert render.relative_path == "playlists/" + render.filename
            assert render.path == root / "playlists" / render.filename

        # Long titles are bounded (sanitize_component max 180 UTF-8 bytes + .m3u8).
        long_title = "Ω" * 300
        long_source = add_source(store, title=long_title, youtube_id="PLlong000001", members=[])
        long_render = render_playlist(store, root, long_source)
        assert len(long_render.filename.encode("utf-8")) <= 180 + len(".m3u8")
        assert long_render.filename.endswith(".m3u8")

        # A real write with a sanitized name lands inside playlists/ only.
        report = regenerate_for_sources(
            store,
            root,
            [store.find_source_by_url("https://music.youtube.com/playlist?list=PLclean00001")],
            read_only=False,
        )
        written = report.results[0]
        assert written.status == "written"
        assert written.path.parent == root / "playlists"
        assert written.path.name == written.filename
        assert written.path.exists()
        assert not (root / "playlists" / "AC").exists()
        assert written.content.startswith("#EXTM3U\n#PLAYLIST:AC/DC: Best? <Mix>")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Regeneration after state changes
# ---------------------------------------------------------------------------


def test_playlist_tracks_tombstone_missing_and_moved_file(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - One.opus")
        add_ready(store, root, "vid00000002", "A/Alb/A - Two.opus")
        add_ready(store, root, "vid00000003", "A/Alb/A - Three.opus")
        source = add_source(
            store, title="Mix", youtube_id="PL1", members=["vid00000001", "vid00000002", "vid00000003"]
        )
        info = make_audio_map(
            root,
            {
                "A/Alb/A - One.opus": AudioInfo(readable=True, title="One", artists=("A",), duration_seconds=1),
                "A/Alb/A - Two.opus": AudioInfo(readable=True, title="Two", artists=("A",), duration_seconds=2),
                "A/Alb/A - Three.opus": AudioInfo(readable=True, title="Three", artists=("A",), duration_seconds=3),
                "B/New/A - One.opus": AudioInfo(readable=True, title="One", artists=("A",), duration_seconds=1),
            },
        )
        target = root / "playlists" / "Mix.m3u8"
        first = regenerate_playlists(store, root, read_only=False, audio_info=info)
        assert first.results[0].status == "written"
        assert first.results[0].included == 3
        assert target.read_text(encoding="utf-8").count("#EXTINF:") == 3

        # 1. Tombstone a track: local row is removed atomically; playlist drops it.
        store.record_tombstone(
            "vid00000002", relative_path="A/Alb/A - Two.opus", reason="navidrome_delete", now=NOW
        )
        ro = regenerate_playlists(store, root, read_only=True, audio_info=info)
        assert ro.results[0].status == "would_update"
        assert ro.results[0].included_video_ids == ("vid00000001", "vid00000003")
        assert [(o.video_id, o.reason) for o in ro.results[0].omitted_entries] == [("vid00000002", "tombstoned")]
        assert "-#EXTINF:2,A - Two" in ro.results[0].diff
        assert target.read_text(encoding="utf-8").count("#EXTINF:") == 3  # read-only did not rewrite
        rw = regenerate_playlists(store, root, read_only=False, audio_info=info)
        assert rw.results[0].status == "updated"
        assert target.read_text(encoding="utf-8").count("#EXTINF:") == 2
        assert "Two" not in target.read_text(encoding="utf-8")

        # 2. Physical file disappears while state is still READY -> omitted as file_missing.
        (root / "A/Alb/A - Three.opus").unlink()
        ro2 = regenerate_playlists(store, root, read_only=True, audio_info=info)
        assert ro2.results[0].status == "would_update"
        assert ro2.results[0].included_video_ids == ("vid00000001",)
        assert [(o.video_id, o.reason) for o in ro2.results[0].omitted_entries] == [
            ("vid00000002", "tombstoned"),
            ("vid00000003", "file_missing"),
        ]
        rw2 = regenerate_playlists(store, root, read_only=False, audio_info=info)
        assert rw2.results[0].status == "updated"
        assert target.read_text(encoding="utf-8").count("#EXTINF:") == 1
        assert "../A/Alb/A - Three.opus" not in target.read_text(encoding="utf-8")

        # 3. Track moved: state's local file row updated to the new relative path.
        new_path = root / "B/New/A - One.opus"
        new_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(root / "A/Alb/A - One.opus", new_path)
        store.record_ready(
            "vid00000001",
            LocalFile(video_id="vid00000001", relative_path="B/New/A - One.opus"),
            now=NOW + timedelta(minutes=1),
        )
        ro3 = regenerate_playlists(store, root, read_only=True, audio_info=info)
        assert ro3.results[0].status == "would_update"
        assert ro3.results[0].included_video_ids == ("vid00000001",)
        assert ro3.results[0].tracks[0].playlist_path == "../B/New/A - One.opus"
        assert "-../A/Alb/A - One.opus" in ro3.results[0].diff
        assert "+../B/New/A - One.opus" in ro3.results[0].diff
        rw3 = regenerate_playlists(store, root, read_only=False, audio_info=info)
        assert rw3.results[0].status == "updated"
        content = target.read_text(encoding="utf-8")
        assert content == (
            "#EXTM3U\n#PLAYLIST:Mix\n\n#EXTINF:1,A - One\n../B/New/A - One.opus\n"
        )
        assert regenerate_playlists(store, root, read_only=True, audio_info=info).results[0].status == "unchanged"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Failure handling / gate semantics
# ---------------------------------------------------------------------------


class FailingGate(WriteGate):
    def __init__(self, root: Path, fail_name: str) -> None:
        super().__init__(read_only=False, root=root)
        self.fail_name = fail_name
        self.calls: list[str] = []

    def atomic_write_text(self, path, text, encoding: str = "utf-8") -> None:
        self.calls.append(Path(path).name)
        if Path(path).name == self.fail_name:
            raise OSError("simulated disk full")
        super().atomic_write_text(path, text, encoding=encoding)


def test_write_failure_is_captured_and_other_playlists_continue(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - Good.opus")
        add_source(store, title="A Good", youtube_id="PLgood", members=["vid00000001"])
        add_source(store, title="B Bad", youtube_id="PLbad", members=["vid00000001"])
        info = make_audio_map(
            root,
            {"A/Alb/A - Good.opus": AudioInfo(readable=True, title="Good", artists=("A",), duration_seconds=5)},
        )
        gate = FailingGate(root, "B Bad.m3u8")
        report = regenerate_playlists(store, root, read_only=False, gate=gate, audio_info=info)
        assert [r.status for r in report.results] == ["written", "failed"]
        good, bad = report.results
        assert good.failed is False and good.changed is True and good.written is True
        assert bad.failed is True and bad.changed is False and bad.written is False
        assert "B Bad.m3u8" in bad.error and "simulated disk full" in bad.error
        assert bad.included == 1  # render still succeeded; only the write failed
        assert report.failed is True
        assert len(report.errors) == 1
        assert "playlists/B Bad.m3u8" in report.errors[0]
        assert "simulated disk full" in report.errors[0]
        assert report.counts["written"] == 1 and report.counts["failed"] == 1
        assert report.written_count == 1 and report.failed_count == 1
        assert report.changed is True
        assert (root / "playlists" / "A Good.m3u8").exists()
        assert not (root / "playlists" / "B Bad.m3u8").exists()
        # Failed entry still serialises safely for run records.
        data = bad.to_dict()
        assert data["status"] == "failed" and data["error"] == bad.error
        assert data["included"] == 1 and data["diff"] == bad.diff_summary
        assert bad.diff_summary == "new file (1 track)"
    finally:
        store.close()


def test_read_only_gate_is_never_mutated_in_read_only_mode_and_raises_in_write_mode(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    store = StateStore.open(root, read_only=False)
    try:
        add_ready(store, root, "vid00000001", "A/Alb/A - One.opus")
        add_source(store, title="Mix", youtube_id="PL1", members=["vid00000001"])
        before = snapshot_tree(root)
        gate = WriteGate(read_only=True, root=root)

        # read_only=True: full plan without calling a single gate mutator.
        report = regenerate_playlists(store, root, read_only=True, gate=gate)
        assert report.results[0].status == "would_write"
        assert report.errors == ()
        assert snapshot_tree(root) == before
        assert not (root / "playlists").exists()

        # read_only=False with a read-only gate is a programming error: the
        # WriteGate refuses before touching the filesystem and we re-raise.
        with pytest.raises(ReadOnlyViolation):
            regenerate_playlists(store, root, read_only=False, gate=gate)
        assert snapshot_tree(root) == before
        assert not (root / "playlists").exists()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Real audio integration (ffmpeg + mutagen + real read_audio_info)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not available on PATH")
def test_real_tagged_opus_tags_drive_extinf(tmp_path):
    from mutagen.oggopus import OggOpus

    root = tmp_path / "lib"
    root.mkdir()
    tagged = root / "Real Artist" / "Real Album" / "Real Artist - Real Song.opus"
    tagged.parent.mkdir(parents=True)
    subprocess.run(
        [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
            "-y",
            str(tagged),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    audio = OggOpus(tagged)
    audio["title"] = ["Real Song"]
    audio["artist"] = ["Real Artist", "Featured Artist"]
    audio["youtube_id"] = ["vidreal00001"]
    audio.save()

    untagged = root / "Loose" / "Mystery - Untitled.opus"
    untagged.parent.mkdir(parents=True)
    subprocess.run(
        [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=2.0",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
            "-y",
            str(untagged),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )

    store = StateStore.open(root, read_only=False)
    try:
        store.record_ready(
            "vidreal00001",
            LocalFile(video_id="vidreal00001", relative_path=tagged.relative_to(root).as_posix()),
            now=NOW,
        )
        store.record_ready(
            "vidreal00002",
            LocalFile(video_id="vidreal00002", relative_path=untagged.relative_to(root).as_posix()),
            now=NOW,
        )
        source = add_source(
            store, title="Real Mix", youtube_id="PLreal", members=["vidreal00001", "vidreal00002"]
        )
        # audio_info omitted -> real adapters.audio.read_audio_info is used.
        render = render_playlist(store, root, source)
        assert render.included_video_ids == ("vidreal00001", "vidreal00002")
        first, second = render.tracks
        assert first.display == "Real Artist, Featured Artist - Real Song"
        assert first.title == "Real Song"
        assert first.artists == ("Real Artist", "Featured Artist")
        assert 1 <= first.duration_seconds <= 2
        assert "../Real Artist/Real Album/Real Artist - Real Song.opus" in render.content
        # Untagged audio: tags carry no title -> filename stem fallback; duration still read.
        assert second.display == "Mystery - Untitled"
        assert second.title == "" and second.artists == ()
        assert 1 <= second.duration_seconds <= 2
        assert render.content.splitlines() == [
            "#EXTM3U",
            "#PLAYLIST:Real Mix",
            "",
            f"#EXTINF:{first.duration_seconds},Real Artist, Featured Artist - Real Song",
            "../Real Artist/Real Album/Real Artist - Real Song.opus",
            "",
            f"#EXTINF:{second.duration_seconds},Mystery - Untitled",
            "../Loose/Mystery - Untitled.opus",
        ]
        written = regenerate_playlists(store, root, read_only=False)
        assert written.results[0].status == "written"
        assert (root / "playlists" / "Real Mix.m3u8").read_text(encoding="utf-8") == render.content
    finally:
        store.close()
