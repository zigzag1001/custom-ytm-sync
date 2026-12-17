"""Active (host-local) state and cold (in-library) state snapshots.

The working SQLite database and advisory locks live on a local directory
(``YTM_SYNC_STATE_DIR``; in Compose a host bind mount such as ``./state``),
keyed per root.  A second, *cold* copy of each root's database lives inside
the library at ``<root>/.ytm-sync/state.sqlite3`` so backing up or moving the
library automatically carries its state.

Rules:

* SQLite only ever runs on local active-state storage.  The cold copy is a
  single, self-contained SQLite file built from a local online-backup snapshot
  (quick-checked locally), then copied as plain bytes to a temp file in
  ``<root>/.ytm-sync/``, fsynced and atomically renamed.  No SQLite database,
  journal, lock or directory fsync is created on the library filesystem; no
  ``-wal``/``-shm``/``-journal`` sidecars are left in the library.
* The library-side mirror runs under a hard timeout so a stalled SMB/NFS/FUSE
  mount is reported as a failed mirror (active DB intact, nonzero exit)
  instead of hanging the run.  Stage logs identify where it stopped.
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

import logging
import os
import secrets
import sqlite3
import stat
import threading
import time
from pathlib import Path

from .errors import StateError
from .state_paths import state_db_path

logger = logging.getLogger("ytm_sync.state")

#: Default wall-clock budget for mirroring into the library.  A stuck SMB/NFS/
#: FUSE write, fsync or rename must not lock up the entire run indefinitely.
DEFAULT_LIBRARY_MIRROR_TIMEOUT_SECONDS = 60.0
_MIRROR_CHUNK_BYTES = 1024 * 1024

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
    library_timeout: float | None = None,
) -> Path | None:
    """Write a consistent cold copy of the active DB into the library.

    The SQLite online backup is taken into a temporary file on the *local*
    active-state filesystem (where SQLite locking/fsync is reliable).  The
    finished standalone snapshot is then copied as plain bytes to a temporary
    file inside ``<root>/.ytm-sync/``, fsynced, and atomically renamed over the
    cold copy.  SQLite never opens or writes a database on the library
    filesystem, which may be SMB/NFS/mergerfs/FUSE.

    The mirror work runs in a daemon worker bounded by ``library_timeout``
    (default 60s).  If the library filesystem stalls, a :class:`StateError` is
    raised with the last step reached; the active DB is untouched and the run
    can continue/report instead of hanging forever.  A slow-but-healthy mirror
    can get a larger budget via ``YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS``.  No
    directory fsync is attempted on the library filesystem (a known stall
    point on network/FUSE mounts); the cold copy is regenerable and the active
    DB stays authoritative.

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
        active_bytes = active.stat().st_size
    except OSError:
        active_bytes = 0
    limit = (
        DEFAULT_LIBRARY_MIRROR_TIMEOUT_SECONDS
        if library_timeout is None
        else float(library_timeout)
    )
    if limit <= 0:
        limit = DEFAULT_LIBRARY_MIRROR_TIMEOUT_SECONDS
    token = f"{os.getpid()}.{secrets.token_hex(6)}"
    local_temp = active.parent / f".{active.name}.mirror.{token}.local.tmp"
    library_temp = cold.parent / f".{cold.name}.mirror.{token}.tmp"
    cancel_event = threading.Event()
    state: dict[str, object] = {
        "step": "starting mirror worker",
        "error": None,
        "result": None,
    }

    def set_step(step: str) -> None:
        state["step"] = step

    logger.info(
        "Cold mirror for %s: taking local snapshot of active DB %s (%d bytes) for cold copy %s ...",
        root,
        active,
        active_bytes,
        cold,
    )
    logger.debug(
        "Cold mirror for %s: local temp=%s library temp=%s timeout=%gs",
        root,
        local_temp,
        library_temp,
        limit,
    )

    def worker() -> None:
        source: sqlite3.Connection | None = None
        dest: sqlite3.Connection | None = None
        try:
            set_step("creating library control directory")
            logger.debug("Cold mirror for %s: ensuring %s exists", root, cold.parent)
            if cancel_event.is_set():
                return
            try:
                cold.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise StateError(
                    f"cannot create cold state directory {cold.parent}: {exc}"
                ) from exc
            if cancel_event.is_set():
                return

            set_step("opening active DB read-only")
            logger.debug("Cold mirror for %s: opening active DB read-only", root)
            uri = active.resolve().as_uri() + "?mode=ro"
            source = sqlite3.connect(uri, uri=True, timeout=timeout, isolation_level=None)
            source.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
            if cancel_event.is_set():
                return

            set_step("building local SQLite snapshot")
            logger.debug("Cold mirror for %s: building local snapshot %s", root, local_temp)
            _unlink_quiet(local_temp)
            dest = sqlite3.connect(str(local_temp), timeout=timeout)
            source.backup(dest)
            if cancel_event.is_set():
                return
            set_step("running quick_check on local snapshot")
            check = dest.execute("PRAGMA quick_check").fetchone()
            if check is None or str(check[0]).lower() != "ok":
                raise StateError(f"cold snapshot quick_check failed: {check!r}")
            dest.close()
            dest = None
            source.close()
            source = None
            if cancel_event.is_set():
                return
            try:
                snapshot_size = local_temp.stat().st_size
            except OSError as exc:
                raise StateError(
                    f"local cold snapshot is missing or unreadable: {local_temp}: {exc}"
                ) from exc
            logger.debug(
                "Cold mirror for %s: local snapshot complete (%d bytes, quick_check ok)",
                root,
                snapshot_size,
            )

            set_step("copying snapshot bytes to library temp")
            logger.info(
                "Cold mirror for %s: local snapshot ready (%d bytes, quick_check ok); copying to library temp ...",
                root,
                snapshot_size,
            )
            if cancel_event.is_set():
                return
            copied = 0
            last_progress = time.monotonic()
            with open(local_temp, "rb") as src_handle, open(library_temp, "wb") as dst_handle:
                while True:
                    if cancel_event.is_set():
                        return
                    chunk = src_handle.read(_MIRROR_CHUNK_BYTES)
                    if not chunk:
                        break
                    dst_handle.write(chunk)
                    copied += len(chunk)
                    now = time.monotonic()
                    if now - last_progress >= 1.0:
                        logger.debug(
                            "Cold mirror for %s: copied %d/%d bytes to library temp",
                            root,
                            copied,
                            snapshot_size,
                        )
                        last_progress = now
                dst_handle.flush()
                if copied != snapshot_size:
                    raise StateError(
                        f"short copy to library temp: copied {copied} of {snapshot_size} bytes"
                    )
                if cancel_event.is_set():
                    return
                set_step("fsyncing library temp")
                logger.info(
                    "Cold mirror for %s: copy written (%d bytes); fsyncing library temp ...",
                    root,
                    copied,
                )
                os.fsync(dst_handle.fileno())
            if cancel_event.is_set():
                return

            set_step("atomically replacing cold copy")
            logger.info(
                "Cold mirror for %s: library temp synced; replacing cold copy atomically ...",
                root,
            )
            os.replace(library_temp, cold)
            if cancel_event.is_set():
                return
            set_step("cleaning stale cold sidecars")
            state["result"] = cold
            for suffix in ("-wal", "-shm", "-journal"):
                _unlink_quiet(Path(str(cold) + suffix))
            logger.info("Cold mirror for %s: cold copy replaced (%d bytes)", root, copied)
        except BaseException as exc:  # noqa: BLE001 - reported to the caller thread
            state["error"] = exc
            logger.debug("Cold mirror for %s: worker stopped: %r", root, exc)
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
            _unlink_quiet(local_temp)
            _unlink_quiet(library_temp)

    thread = threading.Thread(target=worker, name="ytm-cold-mirror", daemon=True)
    thread.start()
    thread.join(limit)
    if thread.is_alive():
        cancel_event.set()
        step = state["step"]
        raise StateError(
            f"cold state copy {cold} timed out after {limit:g}s while {step}; "
            f"active DB {active} is intact and no longer held by this mirror. "
            "If the atomic rename had not completed, the previous cold copy is unchanged. "
            f"The mirror worker was abandoned; a stale temp file may remain under {cold.parent} "
            f"or {local_temp.parent} and can be deleted once no ytm-sync process is running. "
            "Check the library filesystem (SMB/NFS/FUSE) health/load, or raise "
            "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS if the storage is simply slow."
        )
    error = state["error"]
    if error is not None:
        if isinstance(error, StateError):
            raise error
        if isinstance(error, (OSError, sqlite3.Error)):
            raise StateError(
                f"could not write cold state copy {cold} from active state {active}: {error}"
            ) from error
        raise error  # type: ignore[misc]
    result = state["result"]
    return result if isinstance(result, Path) else None
