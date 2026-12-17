"""Active (host-local) state and cold (in-library) state snapshots.

The working SQLite database and advisory locks live on a local directory
(``YTM_SYNC_STATE_DIR``; in Compose a host bind mount such as ``./state``),
keyed per root.  A second, *cold* copy of each root's database lives inside
the library at ``<root>/.ytm-sync/state.sqlite3`` so backing up or moving the
library automatically carries its state.

Rules:

* Only the active DB is ever used as a live SQLite database.
* The cold copy is a single, self-contained SQLite file written via SQLite's
  online backup API to a temporary file in ``<root>/.ytm-sync/`` and atomically
  renamed.  No ``-wal``/``-shm`` sidecars are left in the library.
* After each mutating operation the services call :func:`mirror_cold_state`.
* On a writable open, if the active DB is missing/empty but the cold copy
  exists, the active DB is bootstrapped from the cold copy.  Read-only opens
  fall back to snapshotting the cold copy without writing anything.
* The active DB is authoritative whenever it exists.  A restored older
  library/cold copy therefore does not override an existing active DB; clear
  the active state directory (or the root's key directory) to force a cold
  restore.
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import stat
from pathlib import Path

from .errors import StateError
from .state_paths import state_db_path

__all__ = [
    "bootstrap_active_from_cold",
    "cold_state_db_path",
    "existing_state_db_path",
    "mirror_cold_state",
    "state_db_exists",
]


def cold_state_db_path(root: str | os.PathLike[str]) -> Path:
    """Fixed in-library cold-copy path (independent of the active root key)."""

    return state_db_path(root, None)


def _is_nonempty_regular(path: Path) -> bool:
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def existing_state_db_path(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Return the DB a read-only command would use (active, else cold)."""

    active = state_db_path(root, state_dir)
    if _is_nonempty_regular(active):
        return active
    if state_dir is not None:
        cold = cold_state_db_path(root)
        if active != cold and _is_nonempty_regular(cold):
            return cold
    return None


def state_db_exists(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> bool:
    return existing_state_db_path(root, state_dir) is not None


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def bootstrap_active_from_cold(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Seed a missing/empty active DB from the in-library cold copy.

    Returns the active path when bootstrapped, or ``None`` when relocation is
    not in use / active already exists / no cold copy exists.  The cold copy
    is only read (never modified).  A cold copy with a non-empty ``-wal``
    sidecar fails closed: copying just its main file could lose committed
    transactions.
    """

    if state_dir is None:
        return None
    active = state_db_path(root, state_dir)
    cold = cold_state_db_path(root)
    if active == cold or _is_nonempty_regular(active) or not _is_nonempty_regular(cold):
        return None
    cold_wal = Path(str(cold) + "-wal")
    try:
        if cold_wal.stat().st_size > 0:
            raise StateError(
                f"cannot restore working state from cold copy {cold}: a non-empty WAL sidecar "
                f"exists at {cold_wal}; checkpoint it with the previous layout or remove the "
                "stale cold copy before retrying"
            )
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise StateError(f"cannot inspect cold state copy {cold}: {exc}") from exc
    try:
        with open(cold, "rb") as handle:
            header = handle.read(16)
    except OSError as exc:
        raise StateError(f"cannot read cold state copy {cold}: {exc}") from exc
    if header != b"SQLite format 3\x00":
        raise StateError(
            f"cold state copy {cold} is not a SQLite database; remove or replace it before retrying"
        )
    try:
        active.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StateError(f"cannot create active state directory {active.parent}: {exc}") from exc
    temp = active.parent / f".{active.name}.bootstrap.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        with open(cold, "rb") as src, open(temp, "wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp, active)
        # A failed/old active attempt may have left sidecars; the cold copy is
        # a clean standalone DB, so stale active sidecars must not be replayed.
        for suffix in ("-wal", "-shm", "-journal"):
            _unlink_quiet(Path(str(active) + suffix))
    except OSError as exc:
        _unlink_quiet(temp)
        raise StateError(
            f"could not restore working state {active} from cold copy {cold}: {exc}"
        ) from exc
    except BaseException:
        _unlink_quiet(temp)
        raise
    return active


def mirror_cold_state(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
    *,
    timeout: float = 5.0,
) -> Path | None:
    """Write a consistent cold copy of the active DB into the library.

    Returns the cold path when written, or ``None`` when relocation is not in
    use / there is no active DB yet.  Raises :class:`StateError` on failure;
    the active DB is never modified.
    """

    if state_dir is None:
        return None
    active = state_db_path(root, state_dir)
    cold = cold_state_db_path(root)
    if active == cold or not _is_nonempty_regular(active):
        return None
    try:
        cold.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StateError(f"cannot create cold state directory {cold.parent}: {exc}") from exc

    temp = cold.parent / f".{cold.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    source: sqlite3.Connection | None = None
    dest: sqlite3.Connection | None = None
    try:
        try:
            uri = active.resolve().as_uri() + "?mode=ro"
            source = sqlite3.connect(uri, uri=True, timeout=timeout, isolation_level=None)
            source.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
            dest = sqlite3.connect(str(temp), timeout=timeout)
            source.backup(dest)
            check = dest.execute("PRAGMA quick_check").fetchone()
            if check is None or str(check[0]).lower() != "ok":
                raise StateError(f"cold snapshot quick_check failed: {check!r}")
            dest.close()
            dest = None
            source.close()
            source = None
        finally:
            if dest is not None:
                try:
                    dest.close()
                except sqlite3.Error:
                    pass
            if source is not None:
                try:
                    source.close()
                except sqlite3.Error:
                    pass
        # Make the snapshot durable before atomically replacing the old cold copy.
        with open(temp, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temp, cold)
        # The cold copy is a standalone rollback-journal database; any stale
        # sidecars next to it from older layouts or interrupted copies must not
        # be mistaken for part of it.
        for suffix in ("-wal", "-shm", "-journal"):
            _unlink_quiet(Path(str(cold) + suffix))
        try:
            dir_fd = os.open(str(cold.parent), os.O_RDONLY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            except OSError:
                pass
            finally:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass
    except StateError:
        _unlink_quiet(temp)
        raise
    except (OSError, sqlite3.Error) as exc:
        _unlink_quiet(temp)
        raise StateError(
            f"could not write cold state copy {cold} from active state {active}: {exc}"
        ) from exc
    except BaseException:
        _unlink_quiet(temp)
        raise
    return cold
