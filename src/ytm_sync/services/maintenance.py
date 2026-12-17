"""Library maintenance: incremental ReplayGain ledger and discovery index.

ReplayGain is the expensive maintenance step (it decodes audio).  The default
``incremental`` mode keeps a per-root ledger of every audio file's post-scan
``(size_bytes, mtime_ns)`` fingerprint, including files not managed by
ytm-sync (external additions).  Each sync only invokes rsgain on files that
are new, changed since the last successful scan, or previously failed.  When
everything is up to date rsgain is not invoked at all.

Discovery is accelerated by a per-root directory-mtime index stored in the
state ``meta`` table:

* ``fast`` (default) — stat directories only.  A directory whose mtime is
  unchanged reuses its cached audio file fingerprints without listing or
  statting those files.  Added/removed/renamed entries change the directory
  mtime, so new external files and deletions are seen immediately.  An
  *in-place* edit of an existing file does not change its directory mtime; it
  is picked up when the periodic audit is due (``YTM_SYNC_REPLAYGAIN_AUDIT_HOURS``,
  default 24h) or by a full / full-force run.
* ``safe`` — uses the directory index to avoid re-reading unchanged
  directories but still stats every known audio file each sync, so in-place
  edits are seen immediately.
* ``full`` — ignores/saves no index; performs a complete walk and stat every
  sync (the pre-index behavior).

Additionally, files published/recovered by the current sync pass are passed
as hint paths and force their parent directories to be rescanned even in
``fast`` mode, so a newly downloaded track is never missed because of a
lagging directory mtime (e.g. on a network share).

ReplayGain modes:

* ``incremental`` — new files via explicit-file ``rsgain custom ... -S``;
  changed/failed files force-rescanned without ``-S``.
* ``full`` — ``rsgain easy -p no_album -S <root>``: whole-root repair sweep;
  rsgain skips files that already carry ReplayGain.
* ``full-force`` — ``rsgain easy -p no_album <root>`` (no ``-S``): rewrites
  ReplayGain tags for every file, including already-tagged ones.
* ``off`` — no rsgain invocation, no ledger/index writes.
"""

from __future__ import annotations

import json
import logging
import os
import stat as stat_module
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..adapters.fs import normalize_relative_path
from ..adapters.state import StateStore
from ..errors import ReadOnlyViolation
from ..models import ReplaygainRecord, ReplaygainStatus
from ..timeutil import ensure_utc, parse_iso, to_iso

logger = logging.getLogger("ytm_sync.maintenance")

#: File types rsgain can tag.  This is intentionally broader than the library's
#: Opus/adoption format set: external downloads in FLAC/MP3/M4A/etc. (and even
#: audio-bearing Matroska/WebM files) must still receive ReplayGain.
REPLAYGAIN_EXTENSIONS = frozenset(
    {
        ".aif",
        ".aifc",
        ".aiff",
        ".ape",
        ".dsf",
        ".flac",
        ".m4a",
        ".m4b",
        ".mka",
        ".mkv",
        ".mp2",
        ".mp3",
        ".mp4",
        ".mpc",
        ".oga",
        ".ogg",
        ".opus",
        ".spx",
        ".tak",
        ".wav",
        ".wave",
        ".webm",
        ".wma",
        ".wv",
    }
)

EXCLUDED_SCAN_DIRS = frozenset({".ytm-sync", "playlists", ".tmp_ytdl"})

MODE_INCREMENTAL = "incremental"
MODE_FULL = "full"
MODE_FULL_FORCE = "full-force"
MODE_OFF = "off"
VALID_MODES = frozenset({MODE_INCREMENTAL, MODE_FULL, MODE_FULL_FORCE, MODE_OFF})

DISCOVERY_FAST = "fast"
DISCOVERY_SAFE = "safe"
DISCOVERY_FULL = "full"
VALID_DISCOVERY = frozenset({DISCOVERY_FAST, DISCOVERY_SAFE, DISCOVERY_FULL})

#: State meta key holding the serialized directory index (no schema bump).
DIR_INDEX_META_KEY = "replaygain_directory_index"
DIR_INDEX_VERSION = 1


@dataclass(frozen=True, slots=True)
class AudioFingerprint:
    relative_path: str
    path: Path
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class DirectoryIndexEntry:
    """Cached facts for one directory (immediate files + child dir paths)."""

    mtime_ns: int
    children: tuple[str, ...] = ()
    files: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class DirectoryIndex:
    dirs: Mapping[str, DirectoryIndexEntry]
    last_verified_at: datetime
    extensions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DirectoryDiscovery:
    files: tuple[AudioFingerprint, ...]
    index: DirectoryIndex | None
    full_scan: bool
    dirs_scanned: int = 0
    dirs_cached: int = 0
    files_statted: int = 0
    changed: bool = False


@dataclass(frozen=True, slots=True)
class ReplayGainPlan:
    all_files: tuple[AudioFingerprint, ...] = ()
    new_files: tuple[AudioFingerprint, ...] = ()
    changed_files: tuple[AudioFingerprint, ...] = ()
    up_to_date: tuple[AudioFingerprint, ...] = ()
    stale_ledger_paths: tuple[str, ...] = ()

    @property
    def candidates(self) -> tuple[AudioFingerprint, ...]:
        return self.new_files + self.changed_files

    @property
    def candidate_count(self) -> int:
        return len(self.new_files) + len(self.changed_files)


@dataclass(slots=True)
class ReplayGainResult:
    mode: str
    status: str = "not_run"  # ok | failed | would_run | disabled | not_run
    discovery: str = ""
    total_files: int = 0
    new_files: int = 0
    changed_files: int = 0
    up_to_date: int = 0
    candidates: int = 0
    processed: int = 0
    failed_files: int = 0
    pruned: int = 0
    dirs_scanned: int = 0
    dirs_cached: int = 0
    files_statted: int = 0
    error: str = ""
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Full walks (also used by discovery=full and external helpers)
# ---------------------------------------------------------------------------


def discover_audio_files(root: Path) -> list[AudioFingerprint]:
    """Enumerate all rsgain-supported audio files under ``root`` (full walk).

    Skips ytm-sync control/playlist/hidden directories, directory symlinks and
    symlinked files.  Only directory entries and ``stat`` are used; no audio
    content or tags are read here.
    """

    files, _ = _walk_full(Path(root), REPLAYGAIN_EXTENSIONS)
    return files


def _walk_full(
    root: Path,
    extensions: frozenset[str],
) -> tuple[list[AudioFingerprint], int]:
    found: list[AudioFingerprint] = []
    dirs_visited = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirs_visited += 1
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDED_SCAN_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            path = current / filename
            if path.suffix.lower() not in extensions:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                info = path.stat()
                rel = path.relative_to(root).as_posix()
            except OSError:
                continue
            found.append(
                AudioFingerprint(
                    relative_path=rel,
                    path=path,
                    size_bytes=int(info.st_size),
                    mtime_ns=int(info.st_mtime_ns),
                )
            )
    found.sort(key=lambda item: item.relative_path)
    return found, dirs_visited


# ---------------------------------------------------------------------------
# Directory-mtime index
# ---------------------------------------------------------------------------


def serialize_directory_index(index: DirectoryIndex) -> str:
    payload = {
        "version": DIR_INDEX_VERSION,
        "extensions": list(index.extensions),
        "last_verified_at": to_iso(index.last_verified_at),
        "dirs": {
            rel: {
                "mtime_ns": entry.mtime_ns,
                "children": list(entry.children),
                "files": [[frel, size, mtime] for frel, size, mtime in entry.files],
            }
            for rel, entry in sorted(index.dirs.items())
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _valid_rel(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        return normalize_relative_path(value) == value
    except (ValueError, TypeError):
        return False


def parse_directory_index(raw: str | None) -> DirectoryIndex | None:
    """Parse/validate a persisted directory index; any inconsistency -> None.

    Returning ``None`` simply makes the caller fall back to a full walk, so a
    corrupted/old index can never cause files to be skipped or paths outside
    the root to be accessed.
    """

    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("version") != DIR_INDEX_VERSION:
        return None
    raw_ext = data.get("extensions")
    if not isinstance(raw_ext, list) or not all(isinstance(item, str) for item in raw_ext):
        return None
    if tuple(sorted(raw_ext)) != tuple(sorted(REPLAYGAIN_EXTENSIONS)):
        return None
    try:
        verified = parse_iso(data.get("last_verified_at"))
    except (ValueError, TypeError):
        return None
    if verified is None:
        return None
    raw_dirs = data.get("dirs")
    if not isinstance(raw_dirs, dict) or "" not in raw_dirs:
        return None
    dirs: dict[str, DirectoryIndexEntry] = {}
    for rel, entry in raw_dirs.items():
        if not isinstance(rel, str):
            return None
        if rel != "" and not _valid_rel(rel):
            return None
        if not isinstance(entry, dict):
            return None
        mtime_ns = entry.get("mtime_ns")
        if isinstance(mtime_ns, bool) or not isinstance(mtime_ns, int) or mtime_ns < 0:
            return None
        raw_children = entry.get("children")
        raw_files = entry.get("files")
        if not isinstance(raw_children, list) or not isinstance(raw_files, list):
            return None
        prefix = f"{rel}/" if rel else ""
        children: list[str] = []
        for child in raw_children:
            if not isinstance(child, str) or not _valid_rel(child):
                return None
            if not child.startswith(prefix):
                return None
            remainder = child[len(prefix) :]
            if not remainder or "/" in remainder:
                return None
            children.append(child)
        files: list[tuple[str, int, int]] = []
        for item in raw_files:
            if not isinstance(item, list) or len(item) != 3:
                return None
            frel, size, mtime = item
            if not isinstance(frel, str) or not _valid_rel(frel):
                return None
            if not frel.startswith(prefix):
                return None
            remainder = frel[len(prefix) :]
            if not remainder or "/" in remainder:
                return None
            if Path(frel).suffix.lower() not in REPLAYGAIN_EXTENSIONS:
                return None
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                return None
            if isinstance(mtime, bool) or not isinstance(mtime, int) or mtime < 0:
                return None
            files.append((frel, size, mtime))
        dirs[rel] = DirectoryIndexEntry(
            mtime_ns=mtime_ns,
            children=tuple(sorted(children)),
            files=tuple(sorted(files)),
        )
    return DirectoryIndex(
        dirs=dirs,
        last_verified_at=verified,
        extensions=tuple(sorted(raw_ext)),
    )


def load_directory_index(store: StateStore) -> DirectoryIndex | None:
    """Return the validated persisted index, or None (full scan fallback)."""

    raw = store.get_meta(DIR_INDEX_META_KEY)
    if raw is None:
        return None
    return parse_directory_index(raw)


def _scan_directory(
    directory: Path,
    rel: str,
    extensions: frozenset[str],
) -> tuple[tuple[tuple[str, int, int], ...], tuple[str, ...]] | None:
    files: list[tuple[str, int, int]] = []
    children: list[str] = []
    try:
        with os.scandir(directory) as iterator:
            for entry in iterator:
                name = entry.name
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if name in EXCLUDED_SCAN_DIRS or name.startswith("."):
                            continue
                        children.append(f"{rel}/{name}" if rel else name)
                    elif (
                        entry.is_file(follow_symlinks=False)
                        and Path(name).suffix.lower() in extensions
                    ):
                        info = entry.stat(follow_symlinks=False)
                        if not stat_module.S_ISREG(info.st_mode):
                            continue
                        files.append(
                            (
                                f"{rel}/{name}" if rel else name,
                                int(info.st_size),
                                int(info.st_mtime_ns),
                            )
                        )
                except OSError:
                    continue
    except OSError:
        return None
    files.sort(key=lambda item: item[0])
    children.sort()
    return tuple(files), tuple(children)


def _hint_force_dirs(hint_paths: Iterable[str]) -> set[str]:
    """Directory rel-paths (incl. ancestors) that must be rescanned for hints."""

    force_dirs: set[str] = set()
    for raw in hint_paths:
        if not isinstance(raw, str):
            continue
        try:
            rel = normalize_relative_path(raw)
        except (ValueError, TypeError):
            continue
        parts = rel.split("/")
        force_dirs.add("")
        acc = ""
        for part in parts[:-1]:
            acc = f"{acc}/{part}" if acc else part
            force_dirs.add(acc)
    return force_dirs


def discover_audio_files_indexed(
    root: Path,
    previous: DirectoryIndex | None,
    *,
    now: datetime,
    force_full: bool = False,
    discovery: str = DISCOVERY_FAST,
    force_dirs: Iterable[str] = (),
    extensions: frozenset[str] = REPLAYGAIN_EXTENSIONS,
) -> DirectoryDiscovery:
    """Walk the directory tree using cached directory entries where safe.

    ``fast`` reuses cached file fingerprints for directories whose mtime and
    entry set are unchanged (zero per-file stats there).  ``safe`` still stats
    each cached file so in-place edits are noticed immediately.
    """

    if discovery not in (DISCOVERY_FAST, DISCOVERY_SAFE):
        raise ValueError(f"indexed discovery must be fast or safe, got {discovery!r}")
    root = Path(root)
    now = ensure_utc(now)
    ext = frozenset(item.lower() for item in extensions)
    forced = set(force_dirs or ())
    use_cache = previous is not None and not force_full
    old_dirs = previous.dirs if use_cache and previous is not None else {}
    new_dirs: dict[str, DirectoryIndexEntry] = {}
    found: list[AudioFingerprint] = []
    dirs_scanned = 0
    dirs_cached = 0
    files_statted = 0
    changed = False

    stack: list[tuple[str, Path]] = [("", root)]
    while stack:
        rel, path = stack.pop()
        try:
            dir_info = path.stat()
        except OSError:
            continue
        if not stat_module.S_ISDIR(dir_info.st_mode):
            continue
        cached = old_dirs.get(rel) if use_cache else None
        entry: DirectoryIndexEntry | None = None
        must_scan = force_full or rel in forced or cached is None
        if not must_scan and cached is not None:
            current_mtime = int(dir_info.st_mtime_ns)
            if cached.mtime_ns == current_mtime:
                if discovery == DISCOVERY_FAST:
                    # Directory entries unchanged: trust cached file facts.
                    entry = cached
                    dirs_cached += 1
                else:
                    # Safe: directory entries unchanged, but stat every file so
                    # in-place modifications are still detected this pass.
                    fresh: list[tuple[str, int, int]] = []
                    consistent = True
                    for frel, _size, _mtime in cached.files:
                        try:
                            info = (root / frel).stat()
                        except OSError:
                            consistent = False
                            break
                        if not stat_module.S_ISREG(info.st_mode):
                            consistent = False
                            break
                        fresh.append((frel, int(info.st_size), int(info.st_mtime_ns)))
                        files_statted += 1
                    if consistent:
                        entry = DirectoryIndexEntry(
                            mtime_ns=cached.mtime_ns,
                            children=cached.children,
                            files=tuple(fresh),
                        )
                        dirs_cached += 1
                        if entry.files != cached.files:
                            changed = True
                    # Inconsistent cache (e.g. race) falls through to a scan.
        if entry is None:
            scanned = _scan_directory(path, rel, ext)
            if scanned is None:
                continue
            files, children = scanned
            files_statted += len(files)
            entry = DirectoryIndexEntry(
                mtime_ns=int(dir_info.st_mtime_ns),
                children=children,
                files=files,
            )
            dirs_scanned += 1
            changed = True
        new_dirs[rel] = entry
        for frel, size, mtime in entry.files:
            found.append(AudioFingerprint(frel, root / frel, size, mtime))
        for child_rel in entry.children:
            stack.append((child_rel, root / child_rel))

    found.sort(key=lambda item: item.relative_path)
    if previous is None or force_full or set(new_dirs) != set(previous.dirs):
        changed = True
    if force_full or previous is None or discovery == DISCOVERY_SAFE:
        verified_at = now
    else:
        verified_at = previous.last_verified_at
    index = DirectoryIndex(
        dirs=new_dirs,
        last_verified_at=verified_at,
        extensions=tuple(sorted(ext)),
    )
    return DirectoryDiscovery(
        files=tuple(found),
        index=index,
        full_scan=bool(force_full or previous is None),
        dirs_scanned=dirs_scanned,
        dirs_cached=dirs_cached,
        files_statted=files_statted,
        changed=changed,
    )


def _persist_directory_index(
    store: StateStore,
    index: DirectoryIndex,
    *,
    facts: Mapping[str, tuple[int, int]] | None = None,
    removed: Iterable[str] = (),
    now: datetime,
) -> None:
    """Write the index to state meta after applying post-RG file facts."""

    updates = facts or {}
    removed_set = set(removed)
    new_dirs: dict[str, DirectoryIndexEntry] = {}
    for rel, entry in index.dirs.items():
        new_files: list[tuple[str, int, int]] = []
        for frel, size, mtime in entry.files:
            if frel in removed_set:
                continue
            if frel in updates:
                size, mtime = updates[frel]
            new_files.append((frel, size, mtime))
        new_dirs[rel] = DirectoryIndexEntry(
            mtime_ns=entry.mtime_ns,
            children=entry.children,
            files=tuple(new_files),
        )
    updated = DirectoryIndex(
        dirs=new_dirs,
        last_verified_at=index.last_verified_at,
        extensions=index.extensions,
    )
    store.set_meta(DIR_INDEX_META_KEY, serialize_directory_index(updated), now=now)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def plan_replaygain(
    files: Sequence[AudioFingerprint],
    ledger: Iterable[ReplaygainRecord],
) -> ReplayGainPlan:
    """Pure classification of discovered files against ledger rows."""

    by_path = {record.relative_path: record for record in ledger}
    new_files: list[AudioFingerprint] = []
    changed_files: list[AudioFingerprint] = []
    up_to_date: list[AudioFingerprint] = []
    present: set[str] = set()
    for fp in files:
        present.add(fp.relative_path)
        record = by_path.get(fp.relative_path)
        if record is None:
            new_files.append(fp)
        elif (
            record.status == ReplaygainStatus.OK.value
            and record.size_bytes == fp.size_bytes
            and record.mtime_ns == fp.mtime_ns
        ):
            up_to_date.append(fp)
        else:
            # Changed file, or a previous failure with the same/other
            # fingerprint: retry and force a rescan (no -S).
            changed_files.append(fp)
    stale = tuple(sorted(path for path in by_path if path not in present))
    return ReplayGainPlan(
        all_files=tuple(files),
        new_files=tuple(new_files),
        changed_files=tuple(changed_files),
        up_to_date=tuple(up_to_date),
        stale_ledger_paths=stale,
    )


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------


def _stat_facts(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat_module.S_ISREG(info.st_mode):
        return None
    return int(info.st_size), int(info.st_mtime_ns)


def _collect_post_facts(
    files: Iterable[AudioFingerprint],
) -> tuple[dict[str, tuple[int, int]], set[str]]:
    facts: dict[str, tuple[int, int]] = {}
    removed: set[str] = set()
    for fp in files:
        current = _stat_facts(fp.path)
        if current is None:
            removed.add(fp.relative_path)
        else:
            facts[fp.relative_path] = current
    return facts, removed


def _post_scan_record(
    fp: AudioFingerprint,
    *,
    status: ReplaygainStatus,
    now: datetime,
    error: str | None = None,
) -> ReplaygainRecord:
    """Build a ledger row using the file's facts *after* rsgain touched it."""

    current = _stat_facts(fp.path)
    size, mtime_ns = current if current is not None else (fp.size_bytes, fp.mtime_ns)
    return ReplaygainRecord(
        relative_path=fp.relative_path,
        size_bytes=size,
        mtime_ns=mtime_ns,
        status=status.value,
        scanned_at=now,
        last_error=None if status == ReplaygainStatus.OK else (error or "ReplayGain failed"),
    )


def _chunks(items: Sequence[AudioFingerprint], size: int) -> Iterable[Sequence[AudioFingerprint]]:
    step = max(1, int(size))
    for index in range(0, len(items), step):
        yield items[index : index + step]


def _is_fatal_launch_error(message: str) -> bool:
    lowered = message.lower()
    return (
        "executable not found" in lowered
        or "could not be executed" in lowered
        or "failed to run" in lowered
    )


def _audit_due(
    index: DirectoryIndex | None,
    *,
    now: datetime,
    audit_hours: float,
) -> bool:
    if index is None or audit_hours <= 0:
        return False
    try:
        elapsed = ensure_utc(now) - index.last_verified_at
    except (TypeError, ValueError):
        return True
    return elapsed >= timedelta(hours=float(audit_hours))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_replaygain_maintenance(
    root: Path,
    store: StateStore,
    adapter: Any | None,
    *,
    mode: str = MODE_INCREMENTAL,
    discovery: str = DISCOVERY_FAST,
    audit_hours: float = 24.0,
    hint_paths: Sequence[str] = (),
    read_only: bool = False,
    now: datetime,
    batch_size: int = 50,
    redact: Callable[[object], str] | None = None,
) -> ReplayGainResult:
    """Plan and (outside read-only mode) execute ReplayGain maintenance."""

    root = Path(root)
    normalized_mode = (mode or MODE_INCREMENTAL).strip().lower()
    if normalized_mode not in VALID_MODES:
        raise ValueError(f"unknown ReplayGain mode: {mode!r}")
    normalized_discovery = (discovery or DISCOVERY_FAST).strip().lower()
    if normalized_discovery not in VALID_DISCOVERY:
        raise ValueError(f"unknown ReplayGain discovery mode: {discovery!r}")
    if audit_hours is None or float(audit_hours) < 0:
        raise ValueError("audit_hours must be >= 0")
    now = ensure_utc(now)
    safe = redact if redact is not None else (lambda value: str(value))

    # ---- discovery ----------------------------------------------------------
    loaded_index: DirectoryIndex | None = None
    index_active = normalized_discovery in (DISCOVERY_FAST, DISCOVERY_SAFE)
    if normalized_mode == MODE_OFF or not index_active:
        # Off mode reports accurate discovery totals via a full walk but does
        # not read or write the index.  discovery=full is the legacy full walk.
        full_files, dirs_visited = _walk_full(root, REPLAYGAIN_EXTENSIONS)
        files = list(full_files)
        effective_discovery = DISCOVERY_FULL
        dir_disc = DirectoryDiscovery(
            files=tuple(files),
            index=None,
            full_scan=True,
            dirs_scanned=dirs_visited,
            dirs_cached=0,
            files_statted=len(files),
            changed=True,
        )
    else:
        effective_discovery = normalized_discovery
        loaded_index = load_directory_index(store)
        audit_due = (
            normalized_discovery == DISCOVERY_FAST
            and _audit_due(loaded_index, now=now, audit_hours=float(audit_hours))
        )
        force_full = (
            normalized_mode in (MODE_FULL, MODE_FULL_FORCE)
            or loaded_index is None
            or audit_due
        )
        force_dirs = () if force_full else _hint_force_dirs(hint_paths)
        dir_disc = discover_audio_files_indexed(
            root,
            loaded_index,
            now=now,
            force_full=force_full,
            discovery=normalized_discovery,
            force_dirs=force_dirs,
            extensions=REPLAYGAIN_EXTENSIONS,
        )
        files = list(dir_disc.files)

    if (
        not read_only
        and normalized_discovery == DISCOVERY_FULL
        and normalized_mode != MODE_OFF
    ):
        # discovery=full deliberately does not use the directory index.  Clear
        # any older fast/safe index so switching back rebuilds it from scratch
        # instead of consulting stale cached facts.
        try:
            if store.get_meta(DIR_INDEX_META_KEY) is not None:
                store.set_meta(DIR_INDEX_META_KEY, "", now=now)
        except Exception:  # noqa: BLE001 - index cleanup must not break RG
            logger.warning("could not clear stale ReplayGain directory index", exc_info=True)

    ledger = store.list_replaygain_files()
    plan = plan_replaygain(files, ledger)
    total = len(files)
    counts = dict(
        total_files=total,
        new_files=len(plan.new_files),
        changed_files=len(plan.changed_files),
        up_to_date=len(plan.up_to_date),
    )
    meta = dict(
        discovery=effective_discovery,
        dirs_scanned=dir_disc.dirs_scanned,
        dirs_cached=dir_disc.dirs_cached,
        files_statted=dir_disc.files_statted,
    )
    logger.info(
        "ReplayGain plan %s: mode=%s discovery=%s files=%d new=%d changed=%d up_to_date=%d stale=%d "
        "[dirs_scanned=%d, dirs_cached=%d, files_statted=%d]%s",
        root,
        normalized_mode,
        effective_discovery,
        total,
        len(plan.new_files),
        len(plan.changed_files),
        len(plan.up_to_date),
        len(plan.stale_ledger_paths),
        dir_disc.dirs_scanned,
        dir_disc.dirs_cached,
        dir_disc.files_statted,
        " [read-only]" if read_only else "",
    )
    for fp in plan.candidates:
        logger.debug(
            "ReplayGain candidate: %s (%s)",
            fp.relative_path,
            "changed" if fp in plan.changed_files else "new",
        )

    def _finish(
        result: ReplayGainResult,
        *,
        facts: Mapping[str, tuple[int, int]] | None = None,
        removed: Iterable[str] = (),
    ) -> ReplayGainResult:
        """Persist the refreshed directory index (write mode only)."""

        if (
            not read_only
            and normalized_mode != MODE_OFF
            and dir_disc.index is not None
        ):
            should_save = (
                facts is not None
                or bool(removed)
                or dir_disc.full_scan
                or dir_disc.changed
                or normalized_discovery == DISCOVERY_SAFE
            )
            if should_save:
                _persist_directory_index(
                    store,
                    dir_disc.index,
                    facts=facts,
                    removed=removed,
                    now=now,
                )
        return result

    if normalized_mode == MODE_OFF:
        logger.info("ReplayGain disabled by configuration (mode=off) for %s", root)
        return ReplayGainResult(
            mode=normalized_mode,
            status="disabled",
            notes=["ReplayGain disabled (YTM_SYNC_REPLAYGAIN_MODE=off)"],
            **meta,
            **counts,
        )

    # ---- read-only planning -------------------------------------------------
    if read_only:
        logger.info("ReplayGain read-only: planning only; rsgain will not be invoked")
        if normalized_mode in (MODE_FULL, MODE_FULL_FORCE):
            if total == 0:
                return ReplayGainResult(
                    mode=normalized_mode,
                    status="ok",
                    notes=["ReplayGain: no audio files found; nothing to scan"],
                    **meta,
                    **counts,
                )
            if normalized_mode == MODE_FULL_FORCE:
                note = (
                    f"would force-recompute ReplayGain for {total} audio file(s) "
                    "(rsgain easy -p no_album <root>; existing tags rewritten)"
                )
            else:
                note = (
                    f"would run full ReplayGain over {total} audio file(s) "
                    "(rsgain easy -p no_album -S <root>)"
                )
            return ReplayGainResult(
                mode=normalized_mode,
                status="would_run",
                candidates=total,
                notes=[note],
                **meta,
                **counts,
            )
        if plan.candidate_count:
            return ReplayGainResult(
                mode=normalized_mode,
                status="would_run",
                candidates=plan.candidate_count,
                notes=[
                    f"would run ReplayGain on {plan.candidate_count} file(s): "
                    f"{len(plan.new_files)} new, {len(plan.changed_files)} changed; "
                    f"{len(plan.up_to_date)} up to date"
                ],
                **meta,
                **counts,
            )
        notes = [
            f"ReplayGain up to date: {len(plan.up_to_date)} file(s) tracked, 0 to scan"
        ]
        if plan.stale_ledger_paths:
            notes.append(
                f"would prune {len(plan.stale_ledger_paths)} stale ReplayGain ledger row(s)"
            )
        return ReplayGainResult(
            mode=normalized_mode,
            status="ok",
            candidates=0,
            notes=notes,
            **meta,
            **counts,
        )

    # ---- write mode ---------------------------------------------------------
    if adapter is None:
        logger.error("ReplayGain failed for %s: rsgain adapter is not configured", root)
        return _finish(
            ReplayGainResult(
                mode=normalized_mode,
                status="failed",
                error="rsgain adapter is not configured",
                **meta,
                **counts,
            )
        )

    if normalized_mode in (MODE_FULL, MODE_FULL_FORCE):
        force_recompute = normalized_mode == MODE_FULL_FORCE
        if total == 0:
            pruned = len(plan.stale_ledger_paths)
            if pruned:
                store.update_replaygain_files((), delete_paths=plan.stale_ledger_paths, now=now)
            return _finish(
                ReplayGainResult(
                    mode=normalized_mode,
                    status="ok",
                    candidates=0,
                    pruned=pruned,
                    notes=["ReplayGain: no audio files found; nothing to scan"],
                    **meta,
                    **counts,
                ),
                facts={},
            )
        try:
            logger.info(
                "ReplayGain full sweep%s for %s over %d audio file(s) ...",
                " (force recompute, no -S)" if force_recompute else " (-S: skip existing tags)",
                root,
                total,
            )
            if force_recompute:
                adapter.run(root, skip_existing=False)
            else:
                adapter.run(root)
        except ReadOnlyViolation:
            raise
        except Exception as exc:
            message = safe(str(exc))
            logger.error("ReplayGain full sweep failed for %s: %s", root, message)
            # Reflect the filesystem as it actually is after the partial run so
            # the index never points at pre-run fingerprints for rewritten files.
            facts_after, removed_after = _collect_post_facts(files)
            return _finish(
                ReplayGainResult(
                    mode=normalized_mode,
                    status="failed",
                    candidates=total,
                    error=message,
                    notes=[
                        "full ReplayGain sweep failed; the ReplayGain ledger was left unchanged for retry"
                    ],
                    **meta,
                    **counts,
                ),
                facts=facts_after,
                removed=removed_after,
            )
        facts, removed = _collect_post_facts(files)
        records = [
            ReplaygainRecord(
                relative_path=fp.relative_path,
                size_bytes=facts[fp.relative_path][0],
                mtime_ns=facts[fp.relative_path][1],
                status=ReplaygainStatus.OK.value,
                scanned_at=now,
                last_error=None,
            )
            for fp in files
            if fp.relative_path in facts
        ]
        stale = tuple(sorted(set(plan.stale_ledger_paths) | set(removed)))
        store.update_replaygain_files(records, delete_paths=stale, now=now)
        logger.info(
            "ReplayGain full sweep complete for %s: %d file(s) recorded ok, %d stale row(s) pruned",
            root,
            len(records),
            len(stale),
        )
        return _finish(
            ReplayGainResult(
                mode=normalized_mode,
                status="ok",
                candidates=total,
                processed=len(records),
                pruned=len(stale),
                notes=[
                    f"full ReplayGain sweep complete: {len(records)} audio file(s); "
                    f"ledger updated ({len(plan.stale_ledger_paths)} stale row(s) pruned)"
                ],
                **meta,
                **counts,
            ),
            facts=facts,
            removed=removed,
        )

    # ---- incremental write mode --------------------------------------------
    if not plan.candidates:
        pruned = len(plan.stale_ledger_paths)
        if pruned:
            store.update_replaygain_files((), delete_paths=plan.stale_ledger_paths, now=now)
        note = (
            f"ReplayGain up to date: {len(plan.up_to_date)} file(s) tracked, 0 scanned"
            if total
            else "ReplayGain: no audio files found; nothing to scan"
        )
        notes = [note]
        if pruned:
            notes.append(f"pruned {pruned} stale ReplayGain ledger row(s)")
        return _finish(
            ReplayGainResult(
                mode=normalized_mode,
                status="ok",
                candidates=0,
                pruned=pruned,
                notes=notes,
                **meta,
                **counts,
            )
        )

    records_by_path: dict[str, ReplaygainRecord] = {}
    errors: list[str] = []
    groups: tuple[tuple[Sequence[AudioFingerprint], bool], ...] = (
        (plan.new_files, True),
        (plan.changed_files, False),
    )
    for group, skip_existing in groups:
        for batch in _chunks(group, batch_size):
            logger.info(
                "ReplayGain scanning %d %s file(s) with rsgain custom%s ...",
                len(batch),
                "new" if skip_existing else "changed/failed",
                " (-S: skip files already carrying ReplayGain)" if skip_existing else " (force rescan, no -S)",
            )
            logger.debug(
                "ReplayGain batch: %s",
                ", ".join(fp.relative_path for fp in batch),
            )
            batch_error: str | None = None
            try:
                adapter.run_files(
                    root,
                    [fp.path for fp in batch],
                    skip_existing=skip_existing,
                )
            except ReadOnlyViolation:
                raise
            except Exception as exc:
                batch_error = safe(str(exc))

            if batch_error is None:
                logger.debug("ReplayGain batch succeeded: %d file(s)", len(batch))
                for fp in batch:
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp, status=ReplaygainStatus.OK, now=now
                    )
                continue

            if _is_fatal_launch_error(batch_error):
                logger.error("ReplayGain launch failed for %s: %s", root, batch_error)
                # Missing/unexecutable rsgain (or runner failure): retrying each
                # file would fail identically; record the batch failure once.
                for fp in batch:
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp,
                        status=ReplaygainStatus.FAILED,
                        now=now,
                        error=batch_error,
                    )
                    errors.append(f"{fp.relative_path}: {batch_error}")
                continue

            # Isolate a bad file (or a transient batch failure) with per-file
            # retries; successful files are recorded immediately.
            logger.warning(
                "ReplayGain batch of %d file(s) failed (%s); retrying individually",
                len(batch),
                batch_error,
            )
            for fp in batch:
                try:
                    adapter.run_files(
                        root,
                        [fp.path],
                        skip_existing=skip_existing,
                    )
                except ReadOnlyViolation:
                    raise
                except Exception as exc:
                    message = safe(str(exc))
                    logger.warning(
                        "ReplayGain failed for %s: %s", fp.relative_path, message
                    )
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp,
                        status=ReplaygainStatus.FAILED,
                        now=now,
                        error=message,
                    )
                    errors.append(f"{fp.relative_path}: {message}")
                else:
                    logger.debug("ReplayGain single-file retry succeeded: %s", fp.relative_path)
                    records_by_path[fp.relative_path] = _post_scan_record(
                        fp, status=ReplaygainStatus.OK, now=now
                    )

    store.update_replaygain_files(
        list(records_by_path.values()),
        delete_paths=plan.stale_ledger_paths,
        now=now,
    )
    facts_after, removed_after = _collect_post_facts(plan.candidates)
    failed = sum(
        1 for record in records_by_path.values() if record.status != ReplaygainStatus.OK.value
    )
    processed = len(records_by_path) - failed
    notes: list[str] = []
    error_text = ""
    if errors:
        logger.warning("ReplayGain finished with failures for %s: %s", root, error_text)
        summary = "; ".join(errors[:3])
        if len(errors) > 3:
            summary += f"; … and {len(errors) - 3} more"
        error_text = f"ReplayGain failed for {failed} file(s): {summary}"
        notes.append(
            f"ReplayGain partial failure: {failed} of {len(records_by_path)} candidate file(s) failed; "
            "failed files stay in the ledger and are retried next sync"
        )
    else:
        logger.info(
            "ReplayGain incremental complete for %s: scanned %d file(s) (%d new, %d changed); %d already up to date",
            root,
            processed,
            len(plan.new_files),
            len(plan.changed_files),
            len(plan.up_to_date),
        )
        notes.append(
            f"ReplayGain incremental: scanned {processed} file(s) "
            f"({len(plan.new_files)} new, {len(plan.changed_files)} changed); "
            f"{len(plan.up_to_date)} already up to date"
        )
    if plan.stale_ledger_paths:
        notes.append(f"pruned {len(plan.stale_ledger_paths)} stale ReplayGain ledger row(s)")
    return _finish(
        ReplayGainResult(
            mode=normalized_mode,
            status="failed" if errors else "ok",
            candidates=plan.candidate_count,
            processed=processed,
            failed_files=failed,
            pruned=len(plan.stale_ledger_paths),
            error=error_text,
            notes=notes,
            **meta,
            **counts,
        ),
        facts=facts_after,
        removed=removed_after,
    )


__all__ = [
    "AudioFingerprint",
    "DIR_INDEX_META_KEY",
    "DISCOVERY_FAST",
    "DISCOVERY_FULL",
    "DISCOVERY_SAFE",
    "DirectoryDiscovery",
    "DirectoryIndex",
    "DirectoryIndexEntry",
    "EXCLUDED_SCAN_DIRS",
    "MODE_FULL",
    "MODE_FULL_FORCE",
    "MODE_INCREMENTAL",
    "MODE_OFF",
    "REPLAYGAIN_EXTENSIONS",
    "ReplayGainPlan",
    "ReplayGainResult",
    "VALID_DISCOVERY",
    "VALID_MODES",
    "discover_audio_files",
    "discover_audio_files_indexed",
    "load_directory_index",
    "parse_directory_index",
    "plan_replaygain",
    "run_replaygain_maintenance",
    "serialize_directory_index",
]
