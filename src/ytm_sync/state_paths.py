"""Location helpers for per-root SQLite state and advisory locks.

By default state lives inside the library root at
``<root>/.ytm-sync/state.sqlite3`` (and locks in ``<root>/.ytm-sync/locks``).
That keeps everything self-contained, but SQLite WAL mode requires working
shared-memory/locking semantics; some network/FUSE/union filesystems (SMB,
NFS without working locks, mergerfs, ...) return ``database is locked``.

Setting ``YTM_SYNC_STATE_DIR`` to a directory on a local filesystem relocates
each root's SQLite database and lock files there, keyed by a stable hash of
the root's resolved absolute path:

    <state_dir>/<root-key>/state.sqlite3
    <state_dir>/<root-key>/locks/{job,control}.lock

The library root, logs, run records, playlists, staging and trash stay in
place.  ``root_key`` is derived from the resolved library root path, so a
mount must appear at the same path inside every container/command that
should share state.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .adapters.fs import CONTROL_DIR

STATE_DB_FILENAME = "state.sqlite3"


def root_key(root: str | os.PathLike[str]) -> str:
    """Stable short key for a library root's resolved absolute path."""

    resolved = str(Path(root).resolve())
    # normcase makes Windows paths case-insensitive like the filesystem.
    normalized = os.path.normcase(resolved)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def root_state_dir(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Directory holding a root's extra state (relocated DB + locks)."""

    if state_dir is None:
        return Path(root) / CONTROL_DIR
    return Path(state_dir).expanduser() / root_key(root)


def state_db_path(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """On-disk SQLite path for *root* (relocated when *state_dir* is set)."""

    return root_state_dir(root, state_dir) / STATE_DB_FILENAME


def lock_dir(
    root: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Directory holding advisory lock files for *root*."""

    return root_state_dir(root, state_dir) / "locks"


__all__ = [
    "STATE_DB_FILENAME",
    "lock_dir",
    "root_key",
    "root_state_dir",
    "state_db_path",
]
