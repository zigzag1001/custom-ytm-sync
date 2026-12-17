"""Cross-process advisory locks for a library root.

The lock file lives under ``<root>/.ytm-sync/locks``.  It is never opened in
read-only mode: read-only runs do not create, modify or delete any file.
Advisory OS locks are released automatically if the process crashes.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..errors import LockError, ReadOnlyViolation
from ..state_paths import lock_dir


class RootJobLock:
    """Non-blocking (default) exclusive file lock scoped to one root and name."""

    def __init__(
        self,
        root: Path,
        *,
        name: str = "job",
        read_only: bool = False,
        state_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if name not in {"job", "control"}:
            raise ValueError(f"unsupported lock name: {name!r}")
        if read_only:
            raise ReadOnlyViolation("locks must not be acquired in read-only mode")
        self.root = Path(root)
        self.name = name
        self.state_dir: Path | None = Path(state_dir).expanduser() if state_dir is not None else None
        self.lock_dir = lock_dir(self.root, self.state_dir)
        self.path = self.lock_dir / f"{name}.lock"
        self._fd: int | None = None
        self._owned = False

    @property
    def held(self) -> bool:
        return self._owned

    def acquire(self) -> bool:
        """Try to acquire the lock without blocking.

        Returns True on success, False when another process/instance holds it.
        Raises LockError for unexpected filesystem/permission errors.
        """

        if self._owned:
            return True
        try:
            self.lock_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise LockError(f"cannot open lock file {self.path}: {exc}") from exc

        acquired = False
        try:
            if os.name == "nt":
                import msvcrt

                # msvcrt.locking needs a byte range inside the file.
                try:
                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError:
                    acquired = False
            else:
                import fcntl

                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    acquired = False
                except OSError as exc:
                    if exc.errno in (11, 35):  # EAGAIN / EWOULDBLOCK
                        acquired = False
                    else:
                        raise
        except OSError as exc:
            try:
                os.close(fd)
            except OSError:
                pass
            raise LockError(f"cannot acquire lock {self.path}: {exc}") from exc

        if not acquired:
            try:
                os.close(fd)
            except OSError:
                pass
            return False
        self._fd = fd
        self._owned = True
        return True

    def release(self) -> None:
        if not self._owned or self._fd is None:
            return
        fd = self._fd
        self._fd = None
        self._owned = False
        try:
            if os.name == "nt":
                import msvcrt

                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "RootJobLock":
        if not self.acquire():
            raise LockError(f"lock is already held: {self.path}")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


__all__ = ["RootJobLock"]
