"""Filesystem safety primitives for ytm-sync.

This module owns the three defence layers around filesystem mutations:

* :class:`WriteGate` -- the only code path services use to mutate the
  library.  In read-only mode every mutator raises
  :class:`~ytm_sync.errors.ReadOnlyViolation` before touching the disk.
* :class:`ReadOnlyAuditGuard` -- a process-wide ``sys.addaudithook`` that
  turns any accidental write ``open``, mutating ``os`` call, destructive
  ``shutil`` call or process spawn into a :class:`ReadOnlyViolation`.
* Safe path helpers (:func:`normalize_relative_path`,
  :func:`ensure_within_root`, :func:`resolve_within_root`) shared with the
  state store and the control/delete code.

Notes on policy:

* Text written by :class:`WriteGate` uses ``newline=""`` so file bytes are
  exactly ``text.encode(encoding)`` on every platform.  That makes
  :meth:`WriteGate.write_text_if_changed` deterministic (no LF/CRLF churn).
* ``atomic_write_text`` creates a short-named temporary file in the same
  directory, fsyncs it and ``os.replace``\\s it over the destination.
  Parent directories are created when needed by the high-level text
  helpers; the low-level ``unlink``/``replace``/``rename``/``link``
  helpers do not create parents.
* ``link_no_clobber`` and ``quarantine`` never overwrite an existing file.
  On filesystems without hardlink support ``link_no_clobber`` falls back to
  an exclusive-create copy with fsync followed by unlinking the source; the
  destination is only created with ``O_CREAT|O_EXCL`` so a collision can
  never clobber anything, and the source is kept when the copy fails.
"""

from __future__ import annotations

import errno
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import ReadOnlyViolation
from ..timeutil import ensure_utc

__all__ = [
    "CONTROL_DIR",
    "TRASH_DIR",
    "ReadOnlyAuditGuard",
    "UnsafePathError",
    "WriteGate",
    "audit_guard_active",
    "ensure_within_root",
    "is_safe_relative_path",
    "normalize_relative_path",
    "resolve_within_root",
    "safe_join",
    "validate_relative_path",
]

CONTROL_DIR = ".ytm-sync"
TRASH_DIR = "trash"

# ---------------------------------------------------------------------------
# Safe relative paths and root confinement
# ---------------------------------------------------------------------------


class UnsafePathError(ValueError):
    """A path is absolute, empty, escapes its root, or is otherwise unsafe."""


_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_QUARANTINE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _is_forbidden_char(ch: str) -> bool:
    code = ord(ch)
    return code < 0x20 or code == 0x7F


def normalize_relative_path(path: str | os.PathLike[str]) -> str:
    """Validate a library-relative path and return its canonical POSIX form.

    Accepted input may use ``\\`` or ``/`` separators; redundant ``/`` and
    ``.`` components are collapsed.  The returned value always uses ``/``
    separators with no leading/trailing slash, no empty components, no
    ``.``/``..`` components, no control characters and no drive/UNC/root
    prefix.

    Raises :class:`UnsafePathError` (a ``ValueError``) for empty,
    absolute, drive-qualified, ``..``-containing or otherwise unsafe paths.
    """

    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        raise UnsafePathError(f"relative path must be a string, got {type(path).__name__}")
    if "\x00" in path:
        raise UnsafePathError("relative path contains a NUL byte")
    raw = path.strip()
    if not raw:
        raise UnsafePathError("relative path is empty")
    if any(_is_forbidden_char(ch) for ch in raw):
        raise UnsafePathError(f"relative path contains a control character: {path!r}")
    # Treat backslash as a separator for validation/normalisation, so
    # Windows-style input is either converted to POSIX or rejected when it
    # tries to be absolute / escape.
    unified = raw.replace("\\", "/")
    if unified.startswith("/"):
        raise UnsafePathError(f"absolute paths are not allowed: {path!r}")
    if _WINDOWS_DRIVE_RE.match(unified):
        raise UnsafePathError(f"drive-qualified paths are not allowed: {path!r}")
    parts: list[str] = []
    for part in unified.split("/"):
        if part == "" or part == ".":
            continue
        if part == "..":
            raise UnsafePathError(f"'..' components are not allowed: {path!r}")
        if any(_is_forbidden_char(ch) for ch in part):
            raise UnsafePathError(f"relative path contains a control character: {path!r}")
        parts.append(part)
    if not parts:
        raise UnsafePathError(f"relative path resolves to nothing: {path!r}")
    normalized = "/".join(parts)
    if _WINDOWS_DRIVE_RE.match(normalized):  # defensive; cannot normally happen here
        raise UnsafePathError(f"drive-qualified paths are not allowed: {path!r}")
    return normalized


def validate_relative_path(path: str | os.PathLike[str]) -> str:
    """Alias of :func:`normalize_relative_path` returning the safe POSIX form."""

    return normalize_relative_path(path)


def is_safe_relative_path(path: str | os.PathLike[str]) -> bool:
    """Return True iff *path* is already a canonical safe relative POSIX path.

    A path that only becomes safe after normalisation (for example
    ``"a\\\\b"`` or ``"./a"``) is reported as not safe; callers that accept
    user/legacy input should use :func:`normalize_relative_path` instead.
    """

    try:
        return normalize_relative_path(path) == path
    except (UnsafePathError, TypeError):
        return False


def _resolve_no_follow_final(path: Path) -> Path:
    """Resolve *path* lexically to an absolute path, following any symlinks.

    ``Path.resolve(strict=False)`` follows existing symlinks (including a
    symlink in the final component) and normalises ``..``/``.``.  Missing
    trailing components are kept as-is.
    """

    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:  # pragma: no cover - exotic FS errors
        raise UnsafePathError(f"cannot resolve path {path!s}: {exc}") from exc


def _is_within(root: Path, candidate: Path) -> bool:
    """True when resolved *candidate* equals or is below resolved *root*."""

    try:
        common = os.path.commonpath(
            [os.path.normcase(os.path.normpath(str(root))), os.path.normcase(os.path.normpath(str(candidate)))]
        )
    except ValueError:  # different drives / mixed absolute-relative
        return False
    return common == os.path.normcase(os.path.normpath(str(root)))


def ensure_within_root(root: str | os.PathLike[str], candidate: str | os.PathLike[str]) -> Path:
    """Resolve *candidate* and guarantee it is *root* or inside *root*.

    Relative candidates are interpreted relative to *root*.  Symlinks are
    resolved, so a link inside the root pointing outside is rejected.  The
    root itself is allowed (callers that delete trees must separately
    refuse the root itself).  Raises :class:`UnsafePathError` on escape.
    """

    root_resolved = _resolve_no_follow_final(Path(root))
    candidate_path = Path(candidate)
    if not candidate_path.is_absolute():
        candidate_path = root_resolved / candidate_path
    resolved = _resolve_no_follow_final(candidate_path)
    if resolved == root_resolved:
        return resolved
    if not _is_within(root_resolved, resolved):
        raise UnsafePathError(f"path escapes root {root_resolved}: {candidate}")
    return resolved


def resolve_within_root(root: str | os.PathLike[str], relative_path: str | os.PathLike[str]) -> Path:
    """Resolve a validated relative path under *root*, rejecting escapes.

    The relative path is normalised to POSIX, joined under the resolved
    root and checked again after symlink resolution.  Returns the resolved
    absolute candidate (which may not exist yet).
    """

    rel = normalize_relative_path(relative_path)
    root_resolved = _resolve_no_follow_final(Path(root))
    candidate = root_resolved.joinpath(*rel.split("/"))
    resolved = _resolve_no_follow_final(candidate)
    if not _is_within(root_resolved, resolved):
        raise UnsafePathError(f"path escapes root {root_resolved}: {relative_path!r}")
    return resolved


# Historical/ergonomic alias: "safe_join(root, relative_path)".
safe_join = resolve_within_root


def _is_link_like(path: Path) -> bool:
    """True for symlinks (and Windows junctions, where detectable)."""

    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    is_junction = getattr(path, "is_junction", None)
    if is_junction is not None:
        try:
            return bool(is_junction())
        except OSError:  # pragma: no cover - exotic FS errors
            return True
    return False


# ---------------------------------------------------------------------------
# WriteGate
# ---------------------------------------------------------------------------


class WriteGate:
    """Single choke point for library filesystem mutations.

    ``read_only=True`` makes every mutator raise
    :class:`~ytm_sync.errors.ReadOnlyViolation` before any filesystem call
    (even when the operation would be a no-op).  ``root`` optionally
    confines :meth:`rmtree` to a library root; :meth:`quarantine` always
    takes its own explicit root.
    """

    def __init__(self, read_only: bool = False, root: Path | str | None = None) -> None:
        self.read_only = bool(read_only)
        self.root: Path | None = Path(root) if root is not None else None

    # -- guard ---------------------------------------------------------
    def ensure_write(self, op: str, path: str | os.PathLike[str] | None = None) -> None:
        """Raise :class:`ReadOnlyViolation` when this gate is read-only."""

        if not self.read_only:
            return
        location = ""
        if path is not None:
            try:
                location = f" on {os.fspath(path)}"
            except TypeError:
                location = f" on {path!r}"
        raise ReadOnlyViolation(f"read-only mode: refusing filesystem mutation {op}{location}")

    @staticmethod
    def _p(path: str | os.PathLike[str]) -> Path:
        return Path(path)

    def _ensure_parent(self, target: Path) -> None:
        parent = target.parent
        if parent and not parent.exists():
            self.mkdir(parent, parents=True, exist_ok=True)

    # -- directories ---------------------------------------------------
    def mkdir(self, path: str | os.PathLike[str], parents: bool = True, exist_ok: bool = True) -> Path:
        """Create a directory (by default like ``mkdir -p``, idempotent)."""

        self.ensure_write("mkdir", path)
        target = self._p(path)
        if parents:
            os.makedirs(target, exist_ok=exist_ok)
        else:
            os.mkdir(target)
        return target

    # -- direct writes -------------------------------------------------
    def write_text(self, path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
        """Write text directly (truncate/create); creates parent dirs."""

        self.ensure_write("write_text", path)
        target = self._p(path)
        self._ensure_parent(target)
        with open(target, "w", encoding=encoding, newline="") as handle:
            handle.write(text)

    def write_bytes(self, path: str | os.PathLike[str], data: bytes | bytearray | memoryview) -> None:
        """Write bytes directly (truncate/create); creates parent dirs."""

        self.ensure_write("write_bytes", path)
        target = self._p(path)
        self._ensure_parent(target)
        with open(target, "wb") as handle:
            handle.write(bytes(data))

    # -- atomic writes -------------------------------------------------
    def atomic_write_text(self, path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
        """Atomically replace *path* with *text* via a same-directory temp file."""

        self.ensure_write("atomic_write_text", path)
        target = self._p(path)
        self._ensure_parent(target)
        directory = target.parent if str(target.parent) else Path(".")
        fd, tmp_name = tempfile.mkstemp(prefix=f"{CONTROL_DIR}-tmp-", suffix=".tmp", dir=str(directory))
        tmp_path = Path(tmp_name)
        try:
            try:
                with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                # fdopen may not have taken ownership if it failed early.
                raise
            # mkstemp creates 0o600; library artifacts (playlists, logs, run
            # JSON) are meant to be readable by the rest of the deployment.
            try:
                os.chmod(tmp_path, 0o644)
            except OSError:  # pragma: no cover - exotic filesystems
                pass
            os.replace(tmp_path, target)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def atomic_write_bytes(self, path: str | os.PathLike[str], data: bytes | bytearray | memoryview) -> None:
        """Atomically replace *path* with *data* via a same-directory temp file."""

        self.ensure_write("atomic_write_bytes", path)
        target = self._p(path)
        self._ensure_parent(target)
        directory = target.parent if str(target.parent) else Path(".")
        fd, tmp_name = tempfile.mkstemp(prefix=f"{CONTROL_DIR}-tmp-", suffix=".tmp", dir=str(directory))
        tmp_path = Path(tmp_name)
        try:
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(bytes(data))
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                raise
            try:
                os.chmod(tmp_path, 0o644)
            except OSError:  # pragma: no cover - exotic filesystems
                pass
            os.replace(tmp_path, target)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def write_text_if_changed(self, path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> bool:
        """Write *text* atomically only when current bytes differ.

        Returns ``True`` when the file was (re)written and ``False`` when
        it already contained exactly ``text.encode(encoding)`` (in which
        case no write, rename or mtime change happens).  Still a mutator:
        read-only gates raise :class:`ReadOnlyViolation` up front.
        """

        self.ensure_write("write_text_if_changed", path)
        target = self._p(path)
        encoded = text.encode(encoding)
        try:
            existing = target.read_bytes()
        except FileNotFoundError:
            existing = None
        if existing == encoded:
            return False
        self.atomic_write_text(target, text, encoding=encoding)
        return True

    # -- low-level mutations -------------------------------------------
    def unlink(self, path: str | os.PathLike[str], missing_ok: bool = False) -> None:
        """Remove a file (does not remove directories)."""

        self.ensure_write("unlink", path)
        target = self._p(path)
        try:
            os.unlink(target)
        except FileNotFoundError:
            if not missing_ok:
                raise

    def replace(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        """Atomically replace *dst* with *src* (``os.replace`` semantics)."""

        self.ensure_write("replace", dst)
        os.replace(self._p(src), self._p(dst))

    def rename(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        """Rename *src* to *dst* (``os.rename`` semantics; no overwrite on Windows)."""

        self.ensure_write("rename", dst)
        os.rename(self._p(src), self._p(dst))

    def link_no_clobber(self, src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        """Move *src* to *dst* by hardlinking then unlinking, never overwriting.

        * ``dst`` existing (file or symlink) -> :class:`FileExistsError`;
          the source and the existing destination are left untouched.
        * On success the destination has the source's complete content and
          the source path no longer exists.
        * If the filesystem cannot hardlink, falls back to creating ``dst``
          with ``O_CREAT|O_EXCL``, copying + fsyncing, then unlinking
          ``src``.  A collision still raises :class:`FileExistsError`; if
          the copy fails the partial destination is removed and the source
          is kept.
        * Symbolic-link sources are rejected with :class:`UnsafePathError`.
        """

        self.ensure_write("link_no_clobber", dst)
        src_path = self._p(src)
        dst_path = self._p(dst)
        if _is_link_like(src_path):
            raise UnsafePathError(f"refusing to link symbolic link source: {src_path}")
        if dst_path.exists() or _is_link_like(dst_path):
            raise FileExistsError(errno.EEXIST, "destination already exists", str(dst_path))
        try:
            os.link(src_path, dst_path)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError):
            self._copy_exclusive_then_unlink(src_path, dst_path)
            return
        try:
            os.unlink(src_path)
        except BaseException:
            # Roll back the new link so the move is all-or-nothing.
            try:
                os.unlink(dst_path)
            except OSError:
                pass
            raise

    def _copy_exclusive_then_unlink(self, src_path: Path, dst_path: Path) -> None:
        """Safe fallback for filesystems without hardlink support."""

        self.ensure_write("link_no_clobber", dst_path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        dst_fd: int | None = None
        created = False
        try:
            dst_fd = os.open(dst_path, flags, 0o666)
            created = True
            with open(src_path, "rb") as src_handle:
                while True:
                    chunk = src_handle.read(1024 * 1024)
                    if not chunk:
                        break
                    view = memoryview(chunk)
                    while view:
                        written = os.write(dst_fd, view)
                        if written <= 0:  # pragma: no cover - defensive
                            raise OSError(errno.EIO, "short write while copying", str(dst_path))
                        view = view[written:]
            os.fsync(dst_fd)
            os.close(dst_fd)
            dst_fd = None
        except BaseException:
            if dst_fd is not None:
                try:
                    os.close(dst_fd)
                except OSError:
                    pass
            if created:
                try:
                    os.unlink(dst_path)
                except OSError:
                    pass
            raise
        try:
            os.unlink(src_path)
        except BaseException:
            try:
                os.unlink(dst_path)
            except OSError:
                pass
            raise

    def rmtree(self, path: str | os.PathLike[str], missing_ok: bool = False) -> None:
        """Guarded recursive directory removal.

        Refuses symbolic links, the filesystem root and (when this gate has
        a ``root``) the library root itself or anything resolving outside
        it.  Relative paths with a configured root are interpreted under
        that root; without one they follow normal CWD resolution.
        """

        self.ensure_write("rmtree", path)
        raw = self._p(path)
        if self.root is not None:
            root_resolved = _resolve_no_follow_final(self.root)
            candidate = raw if raw.is_absolute() else root_resolved / raw
            if _is_link_like(candidate):
                raise UnsafePathError(f"refusing to rmtree a symbolic link: {raw}")
            resolved = ensure_within_root(root_resolved, candidate)
            if resolved == root_resolved:
                raise UnsafePathError(f"refusing to rmtree the library root: {raw}")
        else:
            if _is_link_like(raw):
                raise UnsafePathError(f"refusing to rmtree a symbolic link: {raw}")
            resolved = _resolve_no_follow_final(raw)
            if resolved.parent == resolved:
                raise UnsafePathError(f"refusing to rmtree a filesystem root: {raw}")
            if resolved == _resolve_no_follow_final(Path.home()):  # pragma: no cover - safety net
                raise UnsafePathError(f"refusing to rmtree the home directory: {raw}")
        if not resolved.exists():
            if missing_ok:
                return
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(resolved))
        if not resolved.is_dir():
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(resolved))
        shutil.rmtree(resolved)

    # -- quarantine ----------------------------------------------------
    def quarantine(
        self,
        root: str | os.PathLike[str],
        relative_path: str | os.PathLike[str],
        *,
        now: datetime,
        token: str | None = None,
    ) -> Path:
        """Atomically move a library file into ``<root>/.ytm-sync/trash``.

        Destination name is ``<UTC timestamp>-<token>-<filename>`` where the
        timestamp is compact UTC (``YYYYMMDDTHHMMSSffffffZ``) and the default
        token is random hex; an explicit token must match
        ``[A-Za-z0-9_-]{1,64}``.  The move never overwrites: an existing
        destination with an explicit token raises :class:`FileExistsError`
        and the source is left in place.

        The relative path is validated and confined to *root*; symlink
        sources, paths through symlinked components, paths escaping the
        root and paths inside ``.ytm-sync`` are rejected.  Returns the
        absolute destination path.
        """

        self.ensure_write("quarantine", relative_path)
        if not isinstance(now, datetime):
            raise TypeError("quarantine requires an aware datetime 'now'")
        stamp = ensure_utc(now).strftime("%Y%m%dT%H%M%S%fZ")
        root_resolved = _resolve_no_follow_final(self._p(root))
        rel = normalize_relative_path(relative_path)
        parts = rel.split("/")
        if parts[0] == CONTROL_DIR:
            raise UnsafePathError(f"refusing to quarantine internal control path: {rel!r}")
        # Reject any symlink/junction component below the root so a link
        # cannot redirect the move to (or through) another location.
        cursor = root_resolved
        for part in parts:
            cursor = cursor / part
            if _is_link_like(cursor):
                raise UnsafePathError(f"refusing to quarantine a path through a symbolic link: {rel!r}")
        candidate = root_resolved.joinpath(*parts)
        resolved_src = ensure_within_root(root_resolved, candidate)
        if not resolved_src.exists():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(candidate))
        if not resolved_src.is_file():
            raise UnsafePathError(f"refusing to quarantine non-regular file: {rel!r}")

        control_dir = root_resolved / CONTROL_DIR
        if _is_link_like(control_dir):
            raise UnsafePathError(f"control directory must not be a symbolic link: {control_dir}")
        trash_candidate = control_dir / TRASH_DIR
        if _is_link_like(trash_candidate):
            raise UnsafePathError(f"trash directory must not be a symbolic link: {trash_candidate}")
        trash_dir = ensure_within_root(root_resolved, trash_candidate)
        if trash_dir != trash_candidate:  # defensive: something resolved elsewhere
            raise UnsafePathError(f"trash directory escapes the library root: {trash_dir}")

        explicit = token is not None
        if explicit:
            if not isinstance(token, str) or not _QUARANTINE_TOKEN_RE.fullmatch(token):
                raise ValueError("quarantine token must match [A-Za-z0-9_-]{1,64}")
            token_value = token
        filename = parts[-1]
        # Check an explicit destination before creating the trash dir so a
        # collision leaves no new empty directory behind.
        if explicit:
            existing_dest = trash_dir / f"{stamp}-{token_value}-{filename}"
            if existing_dest.exists() or _is_link_like(existing_dest):
                raise FileExistsError(errno.EEXIST, "quarantine destination already exists", str(existing_dest))
        self.mkdir(trash_dir, parents=True, exist_ok=True)
        for _ in range(64):
            token_value = token if explicit else secrets.token_hex(4)
            dest = trash_dir / f"{stamp}-{token_value}-{filename}"
            ensure_within_root(trash_dir, dest)
            if dest.exists() or _is_link_like(dest):
                if explicit:
                    raise FileExistsError(errno.EEXIST, "quarantine destination already exists", str(dest))
                continue
            try:
                self.link_no_clobber(resolved_src, dest)
            except FileExistsError:
                if explicit:
                    raise
                continue
            return dest
        raise FileExistsError(errno.EEXIST, "could not allocate a unique quarantine destination", str(trash_dir))


# ---------------------------------------------------------------------------
# Process-wide read-only audit guard
# ---------------------------------------------------------------------------

_GUARD_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_ACTIVE_GUARDS: set["ReadOnlyAuditGuard"] = set()

_WRITE_OPEN_FLAGS = 0
for _flag_name in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND", "O_EXCL", "O_TMPFILE"):
    _WRITE_OPEN_FLAGS |= getattr(os, _flag_name, 0)
del _flag_name

_WRITE_MODE_CHARS = frozenset("wax+")

# Audit events that always represent a filesystem mutation or process launch.
# ``os.replace`` and ``os.ftruncate`` are reported by CPython as
# ``os.rename`` and ``os.truncate`` respectively (verified on Windows 3.12).
_BLOCKED_EVENTS = frozenset(
    {
        "os.mkdir",
        "os.rmdir",
        "os.remove",
        "os.rename",
        "os.link",
        "os.symlink",
        "os.chmod",
        "os.chown",
        "os.utime",
        "os.truncate",
        "os.mkfifo",
        "os.mknod",
        "os.system",
        "os.exec",
        "os.spawn",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.startfile",
        "shutil.rmtree",
        "shutil.move",
        "shutil.copyfile",
        "subprocess.Popen",
        # tempfile normally emits these before opening/creating, and its
        # mkstemp retry loop swallows PermissionError on Windows directories
        # (our ReadOnlyViolation is a PermissionError).  Blocking the audit
        # event itself makes the failure immediate instead of retrying.
        "tempfile.mkstemp",
        "tempfile.mkdtemp",
    }
)


def _open_is_write(mode: Any, flags: Any) -> bool:
    """Classify an ``open`` audit event as a write (True) or read (False)."""

    if isinstance(mode, str) and any(ch in _WRITE_MODE_CHARS for ch in mode):
        return True
    if isinstance(flags, int) and (flags & _WRITE_OPEN_FLAGS):
        return True
    return False


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    """Process-wide audit hook installed at most once."""

    if not _ACTIVE_GUARDS:
        return
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if _open_is_write(mode, flags):
            target = args[0] if args else "?"
            raise ReadOnlyViolation(f"read-only mode: refusing write open of {target!r} (mode={mode!r})")
        return
    if event in _BLOCKED_EVENTS:
        raise ReadOnlyViolation(f"read-only mode: refusing {event}")


def _ensure_hook_installed() -> None:
    global _HOOK_INSTALLED
    with _GUARD_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit_hook)
            _HOOK_INSTALLED = True


def audit_guard_active() -> bool:
    """True while at least one :class:`ReadOnlyAuditGuard` is active."""

    return bool(_ACTIVE_GUARDS)


class ReadOnlyAuditGuard:
    """Process-wide read-only audit hook with reference-counted instances.

    Constructing with ``active=True`` (the default) installs the shared
    audit hook (once per process) and registers this instance as active.
    ``ReadOnlyAuditGuard(active=False)`` neither registers nor blocks until
    :meth:`activate` or ``with`` is used.

    Multiple instances cooperate: while any instance is active the hook
    blocks; :meth:`deactivate` only removes that instance, so another active
    guard keeps blocking.  The hook cannot be uninstalled from CPython, but
    once no guard is active it is a cheap no-op and normal writes (including
    pytest's own capture/tmp handling) work again.

    While active, the hook raises :class:`ReadOnlyViolation` for:

    * ``open``/``os.open`` calls whose mode or flags permit writing,
      creating, appending or truncating (read-only opens are allowed);
    * ``os.mkdir``/``rmdir``/``remove``/``rename``/``replace``/``link``/
      ``symlink``/``chmod``/``chown``/``utime``/``truncate``/``ftruncate``
      and equivalent ``shutil``/``pathlib`` operations;
    * ``subprocess.Popen`` (and ``os.system``/spawn/exec style launches).

    Read-only ``open`` calls, ``os.stat``/``listdir``/``scandir``, in-memory
    SQLite databases and read-only SQLite connections are allowed.
    """

    def __init__(self, active: bool = True) -> None:
        self._active = bool(active)
        self._registered = False
        if self._active:
            _ensure_hook_installed()
            self._register()

    # -- instance state ------------------------------------------------
    @property
    def active(self) -> bool:
        """True while this instance is registered as an active guard."""

        return self._registered and self in _ACTIVE_GUARDS

    def _register(self) -> None:
        with _GUARD_LOCK:
            _ACTIVE_GUARDS.add(self)
        self._registered = True

    def install(self) -> "ReadOnlyAuditGuard":
        """Install the process-wide audit hook (idempotent); chainable."""

        _ensure_hook_installed()
        if self._active and not self._registered:
            self._register()
        return self

    def activate(self) -> "ReadOnlyAuditGuard":
        """Make this guard active (installing the hook if needed)."""

        _ensure_hook_installed()
        self._active = True
        if not self._registered:
            self._register()
        return self

    def deactivate(self) -> "ReadOnlyAuditGuard":
        """Stop blocking on behalf of this guard; other active guards remain."""

        self._active = False
        self._registered = False
        _ACTIVE_GUARDS.discard(self)
        return self

    # -- context manager ----------------------------------------------
    def __enter__(self) -> "ReadOnlyAuditGuard":
        return self.activate()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.deactivate()
        return False

    def __repr__(self) -> str:
        return f"ReadOnlyAuditGuard(active={self.active!r})"
