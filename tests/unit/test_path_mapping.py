from __future__ import annotations

import os
from pathlib import Path

import pytest

from ytm_sync.adapters.path_mapping import (
    PathMapper,
    PathMappingError,
    check_audio_target,
)
from ytm_sync.config import PathMapping


def test_mapping_beats_shorter_identity_prefix() -> None:
    # Both /music/org -> /music and identity /music -> /music could match;
    # the longest remote prefix must win so org is stripped once.
    mapper = PathMapper(
        [Path("/music")],
        [PathMapping(remote_prefix="/music/org", local_root=Path("/music"))],
    )
    resolved = mapper.resolve("/music/org/Zedd/Clarity/Zedd, Foxes - Clarity.mp3")
    assert resolved.root == Path("/music")
    assert resolved.relative_path == "Zedd/Clarity/Zedd, Foxes - Clarity.mp3"
    assert resolved.absolute_path == Path("/music/Zedd/Clarity/Zedd, Foxes - Clarity.mp3")
    # Only a single /org prefix is stripped.
    again = mapper.resolve("/music/org/org/Artist/file.opus")
    assert again.relative_path == "org/Artist/file.opus"


def test_identity_mapping_for_posix_root() -> None:
    mapper = PathMapper([Path("/music"), Path("/emma_music")])
    resolved = mapper.resolve("/emma_music/Artist/Album/Track.opus")
    assert resolved.root == Path("/emma_music")
    assert resolved.relative_path == "Artist/Album/Track.opus"


def test_configured_mapping_for_windows_root(tmp_path: Path) -> None:
    mapper = PathMapper(
        [tmp_path],
        [PathMapping(remote_prefix="/music/org/", local_root=tmp_path)],
    )
    resolved = mapper.resolve("/music/org/Artist/Album/Track.opus")
    assert resolved.root == tmp_path
    assert resolved.relative_path == "Artist/Album/Track.opus"
    assert resolved.absolute_path == tmp_path / "Artist" / "Album" / "Track.opus"


@pytest.mark.parametrize(
    "reported",
    [
        "",
        "relative/path/file.opus",
        "/other/root/file.opus",
        "/music/org",
        "/music/org/",
        "/music/org//file.opus",
        "/music/org/./Artist/file.opus",
        "/music/org/../../etc/passwd",
        "/music/org/Artist/../../../etc/passwd",
        "/music/org/Artist\\Album\\file.opus",
        "/music/org/Artist/file.opus\x00.txt",
        " /music/org/Artist/file.opus",
        "/music/org/C:/Windows/file.opus",
    ],
)
def test_unsafe_or_unmapped_reported_paths_are_rejected(tmp_path: Path, reported: str) -> None:
    mapper = PathMapper(
        [tmp_path],
        [PathMapping(remote_prefix="/music/org", local_root=tmp_path)],
    )
    with pytest.raises(PathMappingError):
        mapper.resolve(reported)


def test_prefix_boundary_not_confused(tmp_path: Path) -> None:
    mapper = PathMapper(
        [tmp_path],
        [PathMapping(remote_prefix="/music/org", local_root=tmp_path)],
    )
    with pytest.raises(PathMappingError):
        mapper.resolve("/music/organic/Artist/file.opus")


def _write_audio(path: Path, data: bytes = b"not-real-audio") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_check_audio_target_accepts_regular_audio(tmp_path: Path) -> None:
    target = tmp_path / "Artist" / "Album" / "Artist - Track.opus"
    _write_audio(target)
    result = check_audio_target(tmp_path, "Artist/Album/Artist - Track.opus")
    assert result.ok
    assert result.path == target
    assert result.relative_path == "Artist/Album/Artist - Track.opus"


@pytest.mark.parametrize("suffix", [".mp3", ".flac", ".m4a", ".ogg", ".wav", ".OPUS"])
def test_check_accepts_supported_audio_suffixes(tmp_path: Path, suffix: str) -> None:
    rel = f"Artist/Album/Track{suffix}"
    _write_audio(tmp_path / rel)
    assert check_audio_target(tmp_path, rel).ok


def test_missing_file_is_distinct_failure(tmp_path: Path) -> None:
    result = check_audio_target(tmp_path, "Artist/Album/Gone.opus")
    assert result.status == "missing"
    assert not result.ok


def test_non_audio_and_directories_rejected(tmp_path: Path) -> None:
    _write_audio(tmp_path / "Artist" / "notes.txt")
    assert check_audio_target(tmp_path, "Artist/notes.txt").status == "non_audio"
    (tmp_path / "Artist" / "Folder.opus").mkdir(parents=True)
    assert check_audio_target(tmp_path, "Artist/Folder.opus").status == "unsafe"
    # A missing non-audio suffix is still rejected before any API mutation.
    assert check_audio_target(tmp_path, "Artist/missing.txt").status == "non_audio"


def test_traversal_and_absolute_relative_paths_rejected(tmp_path: Path) -> None:
    for bad in ("../secret.opus", "/etc/passwd.opus", "Artist/../../secret.opus", "Artist//x.opus", "C:/x.opus"):
        assert check_audio_target(tmp_path, bad).status in {"unsafe", "non_audio"}


def test_missing_root_reported(tmp_path: Path) -> None:
    result = check_audio_target(tmp_path / "not-mounted", "Artist/file.opus")
    assert result.status == "root_unavailable"


def _symlink_supported(tmp_path: Path) -> bool:
    try:
        src = tmp_path / "_link_src"
        dst = tmp_path / "_link_dst"
        src.write_text("x", encoding="utf-8")
        os.symlink(src, dst)
        dst.unlink()
        src.unlink()
        return True
    except (OSError, NotImplementedError):
        return False


def test_symlinks_rejected(tmp_path: Path) -> None:
    if not _symlink_supported(tmp_path):
        pytest.skip("symlink creation not permitted on this platform/account")
    root = tmp_path / "lib"
    outside = tmp_path / "outside"
    _write_audio(outside / "secret.opus")
    # Symlinked target file inside the library.
    root.mkdir()
    os.symlink(outside / "secret.opus", root / "evil.opus")
    assert check_audio_target(root, "evil.opus").status == "unsafe"
    # Symlinked directory inside the library pointing outside.
    os.symlink(outside, root / "linked")
    assert check_audio_target(root, "linked/secret.opus").status == "unsafe"
    # Symlink to another file inside the root is still not followed.
    _write_audio(root / "real.opus")
    os.symlink(root / "real.opus", root / "inside-link.opus")
    assert check_audio_target(root, "inside-link.opus").status == "unsafe"
