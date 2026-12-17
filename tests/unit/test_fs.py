"""Focused tests for ytm_sync.adapters.fs (WriteGate + safe path helpers)."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ytm_sync.adapters import fs
from ytm_sync.adapters.fs import (
    CONTROL_DIR,
    TRASH_DIR,
    ReadOnlyAuditGuard,
    UnsafePathError,
    WriteGate,
    ensure_within_root,
    is_safe_relative_path,
    normalize_relative_path,
    resolve_within_root,
    validate_relative_path,
)
from ytm_sync.errors import ReadOnlyViolation

NOW = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)
STAMP = "20260102T030405123456Z"


def tree_snapshot(root: Path) -> dict[str, object]:
    """Paths + contents + mtimes + sizes; used to prove nothing changed."""

    if not root.exists():
        return {}
    out: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            out[rel] = ("dir",)
        elif path.is_file():
            st = path.stat()
            out[rel] = ("file", path.read_bytes(), st.st_size, st.st_mtime_ns)
        else:
            out[rel] = ("other",)
    return out


def make_dir_link(link: Path, target: Path) -> bool:
    """Create a directory symlink, or a Windows junction when symlinks are denied."""

    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and link.exists()
    return False


def require_dir_link(link: Path, target: Path) -> None:
    if not make_dir_link(link, target):
        pytest.skip("cannot create symlink/junction on this platform")


# ---------------------------------------------------------------------------
# Relative path validation / normalisation
# ---------------------------------------------------------------------------


class TestNormalizeRelativePath:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Artist/Album/Artist - Title.opus", "Artist/Album/Artist - Title.opus"),
            ("Track.opus", "Track.opus"),
            ("Artist\\Album\\Track.opus", "Artist/Album/Track.opus"),
            ("./Artist/./Album//Track.opus", "Artist/Album/Track.opus"),
            ("Artist/Album/Track.opus/", "Artist/Album/Track.opus"),
            ("  Artist/Album/Track.opus  ", "Artist/Album/Track.opus"),
            ("Artist/Album/.hidden", "Artist/Album/.hidden"),
            ("...", "..."),
        ],
    )
    def test_normalises(self, raw: str, expected: str) -> None:
        assert normalize_relative_path(raw) == expected
        assert validate_relative_path(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            ".",
            "./",
            "..",
            "../escape.opus",
            "Artist/../../escape.opus",
            "Artist/Album/..",
            "Artist/..hidden/Track.opus",  # "..hidden" is a normal component
        ],
    )
    def test_rejects_empty_and_dotdot(self, raw: str) -> None:
        if raw == "Artist/..hidden/Track.opus":
            assert normalize_relative_path(raw) == raw
            return
        with pytest.raises(UnsafePathError):
            normalize_relative_path(raw)

    @pytest.mark.parametrize(
        "raw",
        [
            "/etc/passwd",
            "/abs/Track.opus",
            "//server/share/Track.opus",
            "\\\\server\\share\\Track.opus",
            "\\abs\\Track.opus",
            "C:\\Music\\Track.opus",
            "C:/Music/Track.opus",
            "c:Track.opus",
            "D:",
            "Artist/Track\x00.opus",
            "Artist/Track\n.opus",
            "Artist/Track\t.opus",
            "Artist/Track\x7f.opus",
        ],
    )
    def test_rejects_absolute_drive_control(self, raw: str) -> None:
        with pytest.raises(UnsafePathError):
            normalize_relative_path(raw)

    def test_rejects_non_string(self) -> None:
        with pytest.raises(UnsafePathError):
            normalize_relative_path(123)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("raw", "safe"),
        [
            ("Artist/Album/Track.opus", True),
            ("Track.opus", True),
            ("..hidden", True),
            ("a\\b.opus", False),  # needs normalisation -> not canonical
            ("./a.opus", False),
            ("a//b.opus", False),
            ("a/b.opus/", False),
            ("/abs.opus", False),
            ("../up.opus", False),
            ("", False),
            ("C:\\x.opus", False),
            ("Artist/Track\n.opus", False),
        ],
    )
    def test_is_safe_relative_path(self, raw: str, safe: bool) -> None:
        assert is_safe_relative_path(raw) is safe

    def test_pathlike_input_accepted(self) -> None:
        assert normalize_relative_path(Path("Artist") / "Track.opus") == "Artist/Track.opus"


class TestEnsureWithinRoot:
    def test_inside_file_and_root_itself(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        (root / "Artist").mkdir(parents=True)
        inside = root / "Artist" / "Track.opus"
        inside.write_text("x", encoding="utf-8")
        assert ensure_within_root(root, inside) == inside.resolve()
        assert ensure_within_root(root, "Artist/Track.opus") == inside.resolve()
        assert ensure_within_root(root, ".") == root.resolve()
        assert ensure_within_root(root, "new/not-yet-created.opus") == (root / "new" / "not-yet-created.opus").resolve()

    @pytest.mark.parametrize("candidate", ["../outside.opus", "Artist/../../outside.opus", ".."])
    def test_relative_escape_rejected(self, tmp_path: Path, candidate: str) -> None:
        root = tmp_path / "root"
        root.mkdir()
        with pytest.raises(UnsafePathError):
            ensure_within_root(root, candidate)

    def test_absolute_outside_and_sibling_prefix_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        other = tmp_path / "root-sibling" / "x.opus"
        other.parent.mkdir()
        with pytest.raises(UnsafePathError):
            ensure_within_root(root, other)
        with pytest.raises(UnsafePathError):
            ensure_within_root(root, tmp_path / "root-evil" / "x.opus")

    def test_escaping_directory_link_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.opus").write_text("secret", encoding="utf-8")
        require_dir_link(root / "linked", outside)
        with pytest.raises(UnsafePathError):
            ensure_within_root(root, root / "linked" / "secret.opus")
        with pytest.raises(UnsafePathError):
            resolve_within_root(root, "linked/secret.opus")

    def test_resolve_within_root_valid_and_unsafe(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        assert resolve_within_root(root, "A/B/Track.opus") == (root / "A" / "B" / "Track.opus").resolve()
        with pytest.raises(UnsafePathError):
            resolve_within_root(root, "../escape.opus")
        with pytest.raises(UnsafePathError):
            resolve_within_root(root, "/abs.opus")


# ---------------------------------------------------------------------------
# WriteGate in read-only mode
# ---------------------------------------------------------------------------


class TestReadOnlyWriteGate:
    def _calls(self, gate: WriteGate, root: Path, outside: Path):
        return [
            ("ensure_write", lambda: gate.ensure_write("mkdir", root / "x")),
            ("mkdir", lambda: gate.mkdir(root / "newdir")),
            ("mkdir existing", lambda: gate.mkdir(root / "sub")),
            ("write_text", lambda: gate.write_text(root / "new.txt", "data")),
            ("write_text existing", lambda: gate.write_text(root / "existing.txt", "changed")),
            ("write_bytes", lambda: gate.write_bytes(root / "new.bin", b"data")),
            ("atomic_write_text", lambda: gate.atomic_write_text(root / "new.txt", "data")),
            ("atomic_write_text existing", lambda: gate.atomic_write_text(root / "existing.txt", "changed")),
            ("atomic_write_bytes", lambda: gate.atomic_write_bytes(root / "new.bin", b"data")),
            ("write_text_if_changed same", lambda: gate.write_text_if_changed(root / "existing.txt", "hello\n")),
            ("write_text_if_changed new", lambda: gate.write_text_if_changed(root / "new.txt", "data")),
            ("unlink", lambda: gate.unlink(root / "existing.txt")),
            ("unlink missing_ok", lambda: gate.unlink(root / "missing.txt", missing_ok=True)),
            ("replace", lambda: gate.replace(root / "existing.txt", root / "moved.txt")),
            ("rename", lambda: gate.rename(root / "existing.txt", root / "moved.txt")),
            ("link_no_clobber", lambda: gate.link_no_clobber(root / "existing.txt", root / "linked.txt")),
            ("rmtree", lambda: gate.rmtree(root / "sub")),
            ("rmtree missing_ok", lambda: gate.rmtree(root / "nope", missing_ok=True)),
            ("quarantine", lambda: gate.quarantine(root, "existing.txt", now=NOW)),
            ("quarantine unsafe", lambda: gate.quarantine(root, "../outside.opus", now=NOW)),
        ]

    def test_every_mutator_raises_and_touches_nothing(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        (root / "sub").mkdir(parents=True)
        (root / "existing.txt").write_text("hello\n", encoding="utf-8")
        outside = tmp_path / "outside.opus"
        outside.write_text("outside", encoding="utf-8")
        gate = WriteGate(read_only=True, root=root)
        assert gate.read_only is True
        before = tree_snapshot(tmp_path)
        for label, call in self._calls(gate, root, outside):
            with pytest.raises(ReadOnlyViolation):
                call()
            assert tree_snapshot(tmp_path) == before, f"{label} mutated the tree"
        # The error names the operation and the path where available.
        with pytest.raises(ReadOnlyViolation) as excinfo:
            gate.write_text(root / "new.txt", "x")
        assert "read-only" in str(excinfo.value).lower()
        assert "new.txt" in str(excinfo.value)
        # Read-only gate allows reads/ensuring without mutation.
        assert (root / "existing.txt").read_text(encoding="utf-8") == "hello\n"

    def test_rootless_gate_blocks_too(self, tmp_path: Path) -> None:
        gate = WriteGate(read_only=True)
        target = tmp_path / "somewhere.txt"
        with pytest.raises(ReadOnlyViolation):
            gate.write_text(target, "x")
        with pytest.raises(ReadOnlyViolation):
            gate.ensure_write("any-op")
        assert not target.exists()

    def test_read_only_gate_works_under_audit_guard(self, tmp_path: Path) -> None:
        target = tmp_path / "x.txt"
        guard = ReadOnlyAuditGuard(active=False)
        try:
            with guard:
                with pytest.raises(ReadOnlyViolation):
                    WriteGate(read_only=True).write_text(target, "x")
                assert not target.exists()
        finally:
            guard.deactivate()


# ---------------------------------------------------------------------------
# WriteGate read-write behaviour
# ---------------------------------------------------------------------------


class TestDirectWrites:
    def test_mkdir_defaults_and_flags(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        nested = gate.mkdir(tmp_path / "a" / "b" / "c")
        assert nested == tmp_path / "a" / "b" / "c"
        assert nested.is_dir()
        assert gate.mkdir(nested) == nested  # idempotent by default
        with pytest.raises(FileExistsError):
            gate.mkdir(nested, exist_ok=False)
        with pytest.raises(FileNotFoundError):
            gate.mkdir(tmp_path / "missing-parent" / "child", parents=False)
        blocking_file = tmp_path / "file.txt"
        blocking_file.write_text("x", encoding="utf-8")
        with pytest.raises(FileExistsError):
            gate.mkdir(blocking_file)

    def test_write_text_creates_parents_and_exact_lf_bytes(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "new" / "dir" / "note.txt"
        gate.write_text(target, "line1\nline2\n")
        assert target.read_bytes() == b"line1\nline2\n"  # no CRLF translation on Windows
        gate.write_text(target, "replaced")
        assert target.read_bytes() == b"replaced"
        unicode_target = tmp_path / "unicode.txt"
        gate.write_text(unicode_target, "café 🎵\n")
        assert unicode_target.read_bytes() == "café 🎵\n".encode("utf-8")
        encoded_target = tmp_path / "latin.txt"
        gate.write_text(encoded_target, "café", encoding="latin-1")
        assert encoded_target.read_bytes() == "café".encode("latin-1")

    def test_write_bytes_creates_parents(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "blobs" / "raw.bin"
        gate.write_bytes(target, b"\x00\x01\xff")
        assert target.read_bytes() == b"\x00\x01\xff"
        gate.write_bytes(target, bytearray(b"new"))
        assert target.read_bytes() == b"new"

    def test_unlink(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "a.txt"
        target.write_text("x", encoding="utf-8")
        gate.unlink(target)
        assert not target.exists()
        with pytest.raises(FileNotFoundError):
            gate.unlink(target)
        gate.unlink(target, missing_ok=True)
        (tmp_path / "sub").mkdir()
        with pytest.raises(OSError):
            gate.unlink(tmp_path / "sub")

    def test_replace_and_rename(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "src.txt"
        dst = tmp_path / "dst.txt"
        src.write_text("new", encoding="utf-8")
        dst.write_text("old", encoding="utf-8")
        gate.replace(src, dst)
        assert not src.exists()
        assert dst.read_text(encoding="utf-8") == "new"
        src2 = tmp_path / "src2.txt"
        dst2 = tmp_path / "dst2.txt"
        src2.write_text("renamed", encoding="utf-8")
        gate.rename(src2, dst2)
        assert not src2.exists()
        assert dst2.read_text(encoding="utf-8") == "renamed"


class TestAtomicWrites:
    def test_atomic_write_text_creates_replaces_and_uses_same_dir_temp(self, tmp_path: Path, monkeypatch) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "nested" / "out.txt"
        real_replace = fs.os.replace
        seen: list[tuple[Path, Path]] = []

        def recording_replace(src, dst):
            seen.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        monkeypatch.setattr(fs.os, "replace", recording_replace)
        gate.atomic_write_text(target, "first\nline\n")
        assert target.read_bytes() == b"first\nline\n"
        gate.atomic_write_text(target, "second\n")
        assert target.read_bytes() == b"second\n"
        assert len(seen) == 2
        for src, dst in seen:
            assert dst == target
            assert src.parent == target.parent  # same-directory temp file
            assert src != target
        assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    def test_atomic_write_bytes(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "nested" / "blob.bin"
        gate.atomic_write_bytes(target, b"\x00\xffdata")
        assert target.read_bytes() == b"\x00\xffdata"
        gate.atomic_write_bytes(target, b"replaced")
        assert target.read_bytes() == b"replaced"
        assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    def test_atomic_failure_keeps_original_and_cleans_temp(self, tmp_path: Path, monkeypatch) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "out.txt"
        target.write_text("original", encoding="utf-8")

        def boom(src, dst):
            raise OSError(errno.EIO, "injected replace failure")

        monkeypatch.setattr(fs.os, "replace", boom)
        with pytest.raises(OSError):
            gate.atomic_write_text(target, "new content")
        assert target.read_bytes() == b"original"
        leftovers = [p.name for p in tmp_path.iterdir() if p.name != "out.txt"]
        assert leftovers == [], f"temp files left behind: {leftovers}"

    def test_write_text_if_changed_noop_and_rewrite(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "playlists" / "list.m3u8"
        assert gate.write_text_if_changed(target, "#EXTM3U\n") is True
        assert target.read_bytes() == b"#EXTM3U\n"
        stat_before = target.stat()
        assert gate.write_text_if_changed(target, "#EXTM3U\n") is False
        stat_after = target.stat()
        assert stat_after.st_mtime_ns == stat_before.st_mtime_ns
        assert stat_after.st_size == stat_before.st_size
        assert gate.write_text_if_changed(target, "#EXTM3U\n#new\n") is True
        assert target.read_bytes() == b"#EXTM3U\n#new\n"
        assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    def test_write_text_if_changed_crlf_difference_is_a_change(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        target = tmp_path / "crlf.txt"
        target.write_bytes(b"a\r\nb")
        assert gate.write_text_if_changed(target, "a\nb") is True
        assert target.read_bytes() == b"a\nb"
        assert gate.write_text_if_changed(target, "a\nb") is False


class TestLinkNoClobber:
    def test_moves_via_hardlink_and_unlinks_source(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "staging" / "track.opus"
        src.parent.mkdir()
        src.write_bytes(b"audio-bytes")
        dst = tmp_path / "library" / "Artist" / "Album" / "Track.opus"
        dst.parent.mkdir(parents=True)
        gate.link_no_clobber(src, dst)
        assert not src.exists()
        assert dst.read_bytes() == b"audio-bytes"

    def test_collision_raises_file_exists_and_preserves_both(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "src.opus"
        dst = tmp_path / "dst.opus"
        src.write_bytes(b"new-video")
        dst.write_bytes(b"existing-different-video")
        with pytest.raises(FileExistsError):
            gate.link_no_clobber(src, dst)
        assert src.read_bytes() == b"new-video"
        assert dst.read_bytes() == b"existing-different-video"
        with pytest.raises(FileExistsError):
            gate.link_no_clobber(src, src)  # destination is the existing source
        assert src.exists()

    def test_missing_source_or_parent_raises(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        with pytest.raises(FileNotFoundError):
            gate.link_no_clobber(tmp_path / "nope.opus", tmp_path / "dst.opus")
        src = tmp_path / "src.opus"
        src.write_bytes(b"x")
        with pytest.raises(FileNotFoundError):
            gate.link_no_clobber(src, tmp_path / "missing-parent" / "dst.opus")
        assert src.exists()
        assert not (tmp_path / "missing-parent").exists()

    def test_link_like_source_rejected(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "x.opus").write_bytes(b"x")
        link = tmp_path / "link"
        require_dir_link(link, outside)
        with pytest.raises(UnsafePathError):
            gate.link_no_clobber(link, tmp_path / "dst.opus")
        assert link.exists()
        assert not (tmp_path / "dst.opus").exists()

    def test_fallback_copy_when_hardlink_unsupported(self, tmp_path: Path, monkeypatch) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "src.opus"
        dst = tmp_path / "dst.opus"
        src.write_bytes(b"fallback-payload")

        def unsupported(a, b, *args, **kwargs):
            raise OSError(errno.EPERM, "hardlinks not supported here")

        monkeypatch.setattr(fs.os, "link", unsupported)
        gate.link_no_clobber(src, dst)
        assert not src.exists()
        assert dst.read_bytes() == b"fallback-payload"

    def test_fallback_never_overwrites_existing_destination(self, tmp_path: Path, monkeypatch) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "src.opus"
        dst = tmp_path / "dst.opus"
        src.write_bytes(b"new")
        dst.write_bytes(b"existing")

        def unsupported(a, b, *args, **kwargs):
            raise OSError(errno.EPERM, "hardlinks not supported here")

        monkeypatch.setattr(fs.os, "link", unsupported)
        with pytest.raises(FileExistsError):
            gate.link_no_clobber(src, dst)
        assert dst.read_bytes() == b"existing"
        assert src.read_bytes() == b"new"

    def test_fallback_copy_failure_keeps_source_and_removes_partial_destination(self, tmp_path: Path, monkeypatch) -> None:
        gate = WriteGate(root=tmp_path)
        src = tmp_path / "src.opus"
        dst = tmp_path / "dst.opus"
        src.write_bytes(b"fallback-payload")

        def unsupported(a, b, *args, **kwargs):
            raise OSError(errno.EPERM, "hardlinks not supported here")

        def failing_write(fd, data):
            raise OSError(errno.ENOSPC, "injected disk full")

        monkeypatch.setattr(fs.os, "link", unsupported)
        monkeypatch.setattr(fs.os, "write", failing_write)
        with pytest.raises(OSError):
            gate.link_no_clobber(src, dst)
        monkeypatch.undo()
        assert src.read_bytes() == b"fallback-payload"
        assert not dst.exists()


class TestRmtree:
    def test_removes_directory_tree_inside_root(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        target = root / "work" / "run-1"
        target.mkdir(parents=True)
        (target / "a.txt").write_text("a", encoding="utf-8")
        (target / "sub").mkdir()
        (target / "sub" / "b.txt").write_text("b", encoding="utf-8")
        gate = WriteGate(root=root)
        gate.rmtree(target)
        assert not target.exists()
        assert root.exists()
        # Relative paths are interpreted under the configured root.
        other = root / "work" / "run-2"
        other.mkdir()
        (other / "c.txt").write_text("c", encoding="utf-8")
        gate.rmtree("work/run-2")
        assert not other.exists()

    def test_refuses_root_itself_and_outside_paths(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.txt").write_text("keep", encoding="utf-8")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        gate = WriteGate(root=root)
        for candidate in (root, root.resolve(), ".", "work/.."):
            with pytest.raises(UnsafePathError):
                gate.rmtree(candidate)
        for candidate in (outside, tmp_path, root / ".." / "outside", "../outside"):
            with pytest.raises(UnsafePathError):
                gate.rmtree(candidate)
        assert (root / "keep.txt").exists()
        assert (outside / "keep.txt").exists()

    def test_missing_and_not_a_directory(self, tmp_path: Path) -> None:
        gate = WriteGate(root=tmp_path)
        with pytest.raises(FileNotFoundError):
            gate.rmtree(tmp_path / "nope")
        gate.rmtree(tmp_path / "nope", missing_ok=True)
        f = tmp_path / "file.txt"
        f.write_text("x", encoding="utf-8")
        with pytest.raises(NotADirectoryError):
            gate.rmtree(f)
        assert f.exists()

    def test_refuses_directory_links_without_following(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "precious.txt").write_text("precious", encoding="utf-8")
        link = root / "linked"
        require_dir_link(link, outside)
        gate = WriteGate(root=root)
        with pytest.raises(UnsafePathError):
            gate.rmtree(link)
        assert (outside / "precious.txt").read_text(encoding="utf-8") == "precious"
        # Without a configured root the guard still refuses links.
        with pytest.raises(UnsafePathError):
            WriteGate(read_only=False).rmtree(link)
        assert (outside / "precious.txt").read_text(encoding="utf-8") == "precious"

    def test_without_root_guards_filesystem_root(self, tmp_path: Path) -> None:
        gate = WriteGate(read_only=False)
        anchor = Path(tmp_path.anchor)
        with pytest.raises(UnsafePathError):
            gate.rmtree(anchor)
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "x.txt").write_text("x", encoding="utf-8")
        gate.rmtree(sub)
        assert not sub.exists()


class TestQuarantine:
    def _root(self, tmp_path: Path) -> tuple[Path, Path, WriteGate]:
        root = tmp_path / "root"
        track = root / "Artist" / "Album" / "Track.opus"
        track.parent.mkdir(parents=True)
        track.write_bytes(b"track-bytes")
        return root, track, WriteGate(root=root)

    def test_moves_to_trash_with_explicit_token(self, tmp_path: Path) -> None:
        root, track, gate = self._root(tmp_path)
        dest = gate.quarantine(root, "Artist/Album/Track.opus", now=NOW, token="tok123")
        expected = root.resolve() / CONTROL_DIR / TRASH_DIR / f"{STAMP}-tok123-Track.opus"
        assert dest == expected
        assert dest.read_bytes() == b"track-bytes"
        assert not track.exists()
        assert sorted(p.name for p in (root / ".ytm-sync" / "trash").iterdir()) == [f"{STAMP}-tok123-Track.opus"]

    def test_default_token_is_random_hex_and_normalises_relative_path(self, tmp_path: Path) -> None:
        root, track, gate = self._root(tmp_path)
        dest = gate.quarantine(root, "Artist\\Album\\Track.opus", now=NOW)
        assert dest.parent == root.resolve() / CONTROL_DIR / TRASH_DIR
        prefix = f"{STAMP}-"
        assert dest.name.startswith(prefix)
        token_part, _, filename = dest.name[len(prefix):].partition("-")
        assert len(token_part) == 8 and all(ch in "0123456789abcdef" for ch in token_part)
        assert filename == "Track.opus"
        assert dest.read_bytes() == b"track-bytes"
        assert not track.exists()
        # A second quarantine at the same instant still gets a distinct name.
        other = root / "Artist" / "Album" / "Track2.opus"
        other.write_bytes(b"second")
        dest2 = gate.quarantine(root, "Artist/Album/Track2.opus", now=NOW)
        assert dest2 != dest
        assert dest2.read_bytes() == b"second"
        assert dest.read_bytes() == b"track-bytes"

    def test_explicit_token_collision_never_overwrites(self, tmp_path: Path) -> None:
        root, track, gate = self._root(tmp_path)
        dest = gate.quarantine(root, "Artist/Album/Track.opus", now=NOW, token="same")
        assert dest.read_bytes() == b"track-bytes"
        # Put another file at the same relative path and try again with the same token/now.
        track.write_bytes(b"new-bytes")
        with pytest.raises(FileExistsError):
            gate.quarantine(root, "Artist/Album/Track.opus", now=NOW, token="same")
        assert dest.read_bytes() == b"track-bytes"  # original quarantined file untouched
        assert track.read_bytes() == b"new-bytes"  # source stays where it was

    @pytest.mark.parametrize("token", ["", "a/b", "../x", "a b", "x" * 65, "tok:en", "."])
    def test_invalid_explicit_token_rejected(self, tmp_path: Path, token: str) -> None:
        root, track, gate = self._root(tmp_path)
        with pytest.raises(ValueError):
            gate.quarantine(root, "Artist/Album/Track.opus", now=NOW, token=token)
        assert track.read_bytes() == b"track-bytes"
        assert not (root / ".ytm-sync").exists()

    @pytest.mark.parametrize(
        "relative",
        [
            "",
            "   ",
            "../outside.opus",
            "Artist/../../outside.opus",
            "/abs/Track.opus",
            "C:\\Music\\Track.opus",
            "\\\\server\\share\\Track.opus",
            "Track\x00.opus",
        ],
    )
    def test_unsafe_relative_paths_rejected(self, tmp_path: Path, relative: str) -> None:
        root, track, gate = self._root(tmp_path)
        outside = tmp_path / "outside.opus"
        outside.write_bytes(b"outside")
        before = tree_snapshot(tmp_path)
        with pytest.raises(UnsafePathError):
            gate.quarantine(root, relative, now=NOW)
        assert tree_snapshot(tmp_path) == before

    @pytest.mark.parametrize("relative", [".ytm-sync/state.sqlite3", ".ytm-sync/trash/x.opus", ".ytm-sync/work/x"])
    def test_internal_control_paths_rejected(self, tmp_path: Path, relative: str) -> None:
        root, track, gate = self._root(tmp_path)
        state = root / ".ytm-sync" / "state.sqlite3"
        state.parent.mkdir(parents=True)
        state.write_bytes(b"db")
        before = tree_snapshot(tmp_path)
        with pytest.raises(UnsafePathError):
            gate.quarantine(root, relative, now=NOW)
        assert tree_snapshot(tmp_path) == before

    def test_missing_and_non_regular_sources(self, tmp_path: Path) -> None:
        root, track, gate = self._root(tmp_path)
        with pytest.raises(FileNotFoundError):
            gate.quarantine(root, "Artist/Album/Missing.opus", now=NOW)
        assert not (root / ".ytm-sync").exists()
        with pytest.raises(UnsafePathError):
            gate.quarantine(root, "Artist", now=NOW)
        assert (root / "Artist").is_dir()
        with pytest.raises(FileNotFoundError):
            gate.quarantine(tmp_path / "no-such-root", "Artist/Album/Track.opus", now=NOW)

    def test_escaping_directory_link_rejected(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "Track.opus").write_bytes(b"outside-track")
        require_dir_link(root / "linked", outside)
        gate = WriteGate(root=root)
        with pytest.raises(UnsafePathError):
            gate.quarantine(root, "linked/Track.opus", now=NOW)
        assert (outside / "Track.opus").read_bytes() == b"outside-track"
        assert not (root / ".ytm-sync").exists()

    def test_symlinked_control_or_trash_dir_rejected(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        for target_name in ("control", "trash"):
            root = tmp_path / f"root-{target_name}"
            track = root / "Artist" / "Track.opus"
            track.parent.mkdir(parents=True)
            track.write_bytes(b"track")
            if target_name == "control":
                require_dir_link(root / ".ytm-sync", outside)
            else:
                (root / ".ytm-sync").mkdir()
                require_dir_link(root / ".ytm-sync" / "trash", outside)
            before = tree_snapshot(outside)
            with pytest.raises(UnsafePathError):
                WriteGate(root=root).quarantine(root, "Artist/Track.opus", now=NOW)
            assert track.read_bytes() == b"track"
            assert tree_snapshot(outside) == before
            assert list(outside.iterdir()) == []

    def test_now_must_be_datetime(self, tmp_path: Path) -> None:
        root, track, gate = self._root(tmp_path)
        with pytest.raises(TypeError):
            gate.quarantine(root, "Artist/Album/Track.opus", now="2026-01-02")  # type: ignore[arg-type]
        assert track.exists()
        # Naive datetimes are treated as UTC by timeutil; non-UTC aware values convert to UTC.
        naive_now = datetime(2026, 1, 2, 3, 4, 5, 123456)
        dest = gate.quarantine(root, "Artist/Album/Track.opus", now=naive_now, token="naive")
        assert dest.name == f"{STAMP}-naive-Track.opus"
        other = root / "Artist" / "Album" / "Other.opus"
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_bytes(b"other")
        plus_two = timezone(timedelta(hours=2))
        aware_now = datetime(2026, 1, 2, 5, 4, 5, 123456, tzinfo=plus_two)
        dest2 = gate.quarantine(root, "Artist/Album/Other.opus", now=aware_now, token="aware")
        assert dest2.name == f"{STAMP}-aware-Other.opus"
