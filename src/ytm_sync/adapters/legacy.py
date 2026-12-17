"""Legacy ``downloaded.txt`` archive: read-only parser and one-shot importer.

The old downloader kept its whole index in ``<root>/downloaded.txt``, one
tab-separated record per line::

    <video_id>\\t<relative/path.opus>     # archived, file was published here
    <video_id>\\tUNAVAILABLE              # permanently unavailable sentinel
    <video_id>                            # bare legacy id (path unknown)

This module never writes the archive.  :func:`parse_downloaded_txt` parses it
into typed entries; :func:`migrate_legacy` imports those entries into a
:class:`~ytm_sync.adapters.state.StateStore` following the rules in
``docs/ARCHITECTURE.md``:

* ``UNAVAILABLE`` -> ``unavailable`` (reason ``legacy_unavailable``)
* bare id -> ``legacy`` (no local file; skipped forever, never re-downloaded)
* recorded path that resolves safely to an existing regular audio file ->
  ``ready`` plus a ``local_files`` row built from filesystem facts
* recorded path that resolves safely but does not exist -> ``missing`` with
  the frozen ``local_files`` row retained, so the new planner repairs it
* unsafe/invalid path (absolute, drive-letter, ``..`` traversal, symlink
  escaping the root, control characters, or a non-regular/non-audio target) ->
  ``legacy`` plus a reported warning
* two different video ids recorded with the same relative path (possible with
  the old artist-folder reuse heuristic): the first id in archive order owns
  the single ``local_files`` row (the DB allows one owner per path); later ids
  become ``legacy`` aliases and are reported as ``duplicate_path``

Duplicate video ids are last-wins for the imported value (matching the old
``load_archive`` dict behaviour) while every superseded occurrence is reported
in ``duplicates``.  Entries already present in the store are never
overwritten -- in particular tombstones are never resurrected -- so the import
is idempotent and safe to run against a partially initialised store.

``downloaded.txt`` is only ever opened for reading; the file's bytes and mtime
are left untouched.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

from ..errors import LegacyArchiveError
from ..models import (
    ARTWORK_SOURCE_NONE,
    AUDIO_EXTENSIONS,
    UNAVAILABLE_SENTINEL,
    AudioInfo,
    ItemState,
    LocalFile,
)
from ..timeutil import UTC, to_iso, utc_now

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids import cycles
    from .state import StateStore

ARCHIVE_FILENAME = "downloaded.txt"
LEGACY_IMPORTED_META_KEY = "legacy_archive_imported_at"
UNAVAILABLE_REASON = "legacy_unavailable"
UNAVAILABLE_MESSAGE = "legacy UNAVAILABLE sentinel"
#: Artwork provenance recorded for legacy files that already embed artwork;
#: the true origin (CAA vs YouTube) is unknown, so it is marked as generic
#: embedded-existing artwork, matching the reconciliation adoption code.
ARTWORK_SOURCE_EMBEDDED_EXISTING = "embedded_existing"

#: Video ids accepted from the archive / embedded tags.  Real YouTube ids are
#: 11 characters; the upper bound only rejects obvious junk while remaining
#: tolerant of short ids used by tests and historical tooling.
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

# Outcomes of a parsed entry's migration.
OUTCOME_UNAVAILABLE = "unavailable"
OUTCOME_LEGACY = "legacy"
OUTCOME_READY = "ready"
OUTCOME_MISSING = "missing"
OUTCOME_INVALID_PATH = "invalid_path"
OUTCOME_DUPLICATE_PATH = "duplicate_path"
OUTCOME_SKIPPED_EXISTING = "skipped_existing"

MIGRATION_OUTCOMES: tuple[str, ...] = (
    OUTCOME_READY,
    OUTCOME_MISSING,
    OUTCOME_UNAVAILABLE,
    OUTCOME_LEGACY,
    OUTCOME_INVALID_PATH,
    OUTCOME_DUPLICATE_PATH,
    OUTCOME_SKIPPED_EXISTING,
)

#: Assessment outcomes (before duplicate-path / existing-item handling).
ASSESSMENT_OUTCOMES: tuple[str, ...] = (
    OUTCOME_READY,
    OUTCOME_MISSING,
    OUTCOME_UNAVAILABLE,
    OUTCOME_LEGACY,
    OUTCOME_INVALID_PATH,
)

_STATE_BY_OUTCOME: dict[str, ItemState | None] = {
    OUTCOME_READY: ItemState.READY,
    OUTCOME_MISSING: ItemState.MISSING,
    OUTCOME_UNAVAILABLE: ItemState.UNAVAILABLE,
    OUTCOME_LEGACY: ItemState.LEGACY,
    OUTCOME_INVALID_PATH: ItemState.LEGACY,
    OUTCOME_DUPLICATE_PATH: ItemState.LEGACY,
    OUTCOME_SKIPPED_EXISTING: None,
}


def is_valid_video_id(value: str | None) -> bool:
    """True when *value* looks like a YouTube video id we accept from legacy data."""

    return bool(value) and bool(VIDEO_ID_RE.match(value))


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def normalize_relative_path(raw: str | None) -> str | None:
    """Normalise a legacy recorded path to a safe POSIX library-relative path.

    Legacy archives written on Windows contain backslash separators; those are
    converted to ``/``.  Returns ``None`` for values that are not safe relative
    paths: empty, absolute (POSIX, UNC or Windows drive-letter), containing a
    ``..`` component or control characters, or ending in a directory
    separator.  A leading ``./`` and repeated/``.`` components are normalised
    away.  The function is purely lexical; symlink escapes are detected by
    :func:`resolve_under_root`.
    """

    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if not value:
        return None
    # Reject NUL and every other control character (tabs inside a path are
    # never produced by the legacy downloader and would corrupt the archive).
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return None
    if "\\" in value:
        value = value.replace("\\", "/")
    if value.startswith("/"):
        return None
    if _WINDOWS_DRIVE_RE.match(value):
        return None
    if value.endswith("/"):
        return None
    parts: list[str] = []
    for part in value.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            return None
        parts.append(part)
    if not parts:
        return None
    return "/".join(parts)


def _is_within(root: Path, target: Path) -> bool:
    """True when *target* is *root* itself or lies underneath it."""

    try:
        target.relative_to(root)
        return True
    except ValueError:
        pass
    root_text = os.path.normcase(str(root)).rstrip("\\/")
    target_text = os.path.normcase(str(target))
    return target_text == root_text or target_text.startswith(root_text + os.sep)


def resolve_under_root(root: Path | str, relative_path: str | None) -> Path | None:
    """Resolve a recorded relative path under *root* safely.

    Returns the candidate absolute path (lexically ``root/relative``) when the
    path is a safe relative path and neither it nor any existing intermediate
    symlink escapes the resolved root.  Returns ``None`` for unsafe, absolute,
    ``..``-escaping or symlink-escaping paths.  Purely read-only.
    """

    rel = normalize_relative_path(relative_path)
    if rel is None:
        return None
    try:
        resolved_root = Path(root).resolve(strict=False)
        candidate = resolved_root.joinpath(*rel.split("/"))
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        return None
    if not _is_within(resolved_root, resolved):
        return None
    return candidate


def is_regular_file(path: Path) -> bool:
    """Regular file check that deliberately excludes symlinks."""

    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Parsed archive value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LegacyArchiveEntry:
    """One parsed record of ``downloaded.txt``.

    ``raw_value`` is the value as recorded (``"UNAVAILABLE"``, ``""`` for a
    bare id, otherwise the recorded relative path stripped of outer
    whitespace).  ``relative_path`` is the normalised POSIX path for path
    records, or ``None`` for sentinels, bare ids and invalid/unsafe paths.
    """

    video_id: str
    raw_value: str
    line_no: int
    is_unavailable: bool
    is_bare: bool
    relative_path: str | None

    @property
    def is_path(self) -> bool:
        """True for a record that recorded a path (valid or not)."""

        return not self.is_unavailable and not self.is_bare

    @property
    def is_valid_path(self) -> bool:
        return self.is_path and self.relative_path is not None

    @property
    def is_invalid_path(self) -> bool:
        return self.is_path and self.relative_path is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "raw_value": self.raw_value,
            "line_no": self.line_no,
            "is_unavailable": self.is_unavailable,
            "is_bare": self.is_bare,
            "relative_path": self.relative_path,
        }


@dataclass(frozen=True, slots=True)
class LegacyMalformedLine:
    """A non-blank, non-comment line that could not be interpreted."""

    line_no: int
    raw: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"line_no": self.line_no, "raw": self.raw, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class LegacyArchiveResult:
    """Result of parsing ``downloaded.txt``.

    ``entries`` contains every parsed record in file order.  ``duplicates``
    lists the superseded occurrences (every occurrence after the first of a
    video id).  Lookups use :attr:`last_wins` / :attr:`unique_entries`
    (last value wins, first-seen order preserved, matching the legacy
    ``load_archive`` dict).  The object is also iterable/indexable over
    ``entries`` so callers expecting a list keep working.
    """

    path: Path
    exists: bool
    entries: tuple[LegacyArchiveEntry, ...] = ()
    duplicates: tuple[LegacyArchiveEntry, ...] = ()
    malformed: tuple[LegacyMalformedLine, ...] = ()
    comments_ignored: int = 0
    blank_lines: int = 0

    @property
    def unique_entries(self) -> tuple[LegacyArchiveEntry, ...]:
        """One winning entry per video id (last value wins, first-seen order)."""

        order: list[str] = []
        winners: dict[str, LegacyArchiveEntry] = {}
        for entry in self.entries:
            if entry.video_id not in winners:
                order.append(entry.video_id)
            winners[entry.video_id] = entry
        return tuple(winners[video_id] for video_id in order)

    @property
    def last_wins(self) -> dict[str, LegacyArchiveEntry]:
        """``video_id -> winning entry`` (last value wins)."""

        return {entry.video_id: entry for entry in self.unique_entries}

    @property
    def video_ids(self) -> tuple[str, ...]:
        return tuple(entry.video_id for entry in self.unique_entries)

    @property
    def duplicate_ids(self) -> tuple[str, ...]:
        """Video ids that occurred more than once, in first-duplicate order."""

        seen: list[str] = []
        for entry in self.duplicates:
            if entry.video_id not in seen:
                seen.append(entry.video_id)
        return tuple(seen)

    def __iter__(self) -> Iterator[LegacyArchiveEntry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: Any) -> Any:
        return self.entries[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "exists": self.exists,
            "entries": [entry.to_dict() for entry in self.entries],
            "duplicates": [entry.to_dict() for entry in self.duplicates],
            "malformed": [line.to_dict() for line in self.malformed],
            "comments_ignored": self.comments_ignored,
            "blank_lines": self.blank_lines,
        }


def parse_downloaded_text(
    text: str, *, path: Path | str = Path(ARCHIVE_FILENAME)
) -> LegacyArchiveResult:
    """Parse archive *text* (pure; :func:`parse_downloaded_txt` adds the file read)."""

    archive_path = Path(path)
    entries: list[LegacyArchiveEntry] = []
    duplicates: list[LegacyArchiveEntry] = []
    malformed: list[LegacyMalformedLine] = []
    seen: set[str] = set()
    comments = 0
    blanks = 0

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            blanks += 1
            continue
        if line.startswith("#"):
            # downloaded.txt has no comment syntax, but tolerating '#' lines is
            # harmless (video ids never start with '#') and lets operators
            # annotate a hand-edited archive.
            comments += 1
            continue
        if "\t" in line:
            id_part, value_part = line.split("\t", 1)
            video_id = id_part.strip()
            raw_value = value_part.strip()
        else:
            video_id = line
            raw_value = ""
        raw_repr = line

        if video_id == UNAVAILABLE_SENTINEL:
            malformed.append(
                LegacyMalformedLine(
                    line_no,
                    raw_repr,
                    "'UNAVAILABLE' is a sentinel value, not a video id",
                )
            )
            continue
        if not video_id:
            malformed.append(LegacyMalformedLine(line_no, raw_repr, "missing video id"))
            continue
        if not VIDEO_ID_RE.match(video_id):
            malformed.append(
                LegacyMalformedLine(line_no, raw_repr, "invalid video id characters")
            )
            continue

        is_unavailable = raw_value == UNAVAILABLE_SENTINEL
        is_bare = raw_value == ""
        relative_path: str | None = None
        if not is_unavailable and not is_bare:
            relative_path = normalize_relative_path(raw_value)
        entry = LegacyArchiveEntry(
            video_id=video_id,
            raw_value=raw_value,
            line_no=line_no,
            is_unavailable=is_unavailable,
            is_bare=is_bare,
            relative_path=relative_path,
        )
        entries.append(entry)
        if video_id in seen:
            duplicates.append(entry)
        else:
            seen.add(video_id)

    return LegacyArchiveResult(
        path=archive_path,
        exists=True,
        entries=tuple(entries),
        duplicates=tuple(duplicates),
        malformed=tuple(malformed),
        comments_ignored=comments,
        blank_lines=blanks,
    )


def parse_downloaded_txt(path: Path | str) -> LegacyArchiveResult:
    """Parse ``downloaded.txt`` read-only; a missing file yields an empty result.

    Never creates or modifies any file.  Unreadable archives (permissions,
    directory instead of file) raise :class:`LegacyArchiveError`.  Invalid
    UTF-8 bytes are decoded with replacement so a single corrupt byte cannot
    make the whole legacy index unreadable.
    """

    archive_path = Path(path)
    try:
        data = archive_path.read_bytes()
    except FileNotFoundError:
        return LegacyArchiveResult(path=archive_path, exists=False)
    except IsADirectoryError as exc:
        raise LegacyArchiveError(
            f"legacy archive path is a directory, not a file: {archive_path}"
        ) from exc
    except OSError as exc:
        raise LegacyArchiveError(
            f"cannot read legacy archive {archive_path}: {exc}"
        ) from exc
    text = data.decode("utf-8-sig", errors="replace")
    return parse_downloaded_text(text, path=archive_path)


# ---------------------------------------------------------------------------
# Per-entry assessment (shared by migrate_legacy and read-only inventory)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LegacyEntryAssessment:
    """What the filesystem says about one parsed legacy entry.

    ``outcome`` is one of :data:`ASSESSMENT_OUTCOMES`.  ``local_file`` carries
    the facts for ``ready`` (size/mtime/artwork/timestamps) and the frozen
    path-only row for ``missing``.
    """

    entry: LegacyArchiveEntry
    outcome: str
    relative_path: str | None = None
    local_file: LocalFile | None = None
    warning: str = ""

    @property
    def state(self) -> ItemState:
        return _STATE_BY_OUTCOME[self.outcome] or ItemState.LEGACY


def _fallback_audio_info(path: Path) -> AudioInfo:
    """Conservative probe used only if the audio adapter is unavailable."""

    return AudioInfo(readable=False)


def _resolve_audio_info(
    audio_info: Callable[[Path], AudioInfo] | None,
) -> Callable[[Path], AudioInfo]:
    if audio_info is not None:
        return audio_info
    try:
        from .audio import read_audio_info
    except ModuleNotFoundError as exc:  # pragma: no cover - only during partial installs
        if exc.name in ("ytm_sync.adapters.audio", "ytm_sync.adapters"):
            return _fallback_audio_info
        raise
    return read_audio_info


def _safe_audio_info(audio_info: Callable[[Path], AudioInfo], path: Path) -> AudioInfo:
    """Call an audio-info reader defensively; failure means "unreadable"."""

    try:
        info = audio_info(path)
    except Exception:
        return AudioInfo(readable=False)
    if info is None:
        return AudioInfo(readable=False)
    return info


def _file_format(path: Path) -> str:
    return path.suffix.lower().lstrip(".") or "opus"


def _mtime_utc(stat: os.stat_result) -> datetime:
    try:
        return datetime.fromtimestamp(stat.st_mtime, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return datetime.fromtimestamp(0, tz=UTC)


def _ready_local_file(
    video_id: str,
    relative_path: str,
    candidate: Path,
    stat: os.stat_result,
    info: AudioInfo,
    *,
    now: datetime,
) -> LocalFile:
    artwork_embedded = bool(getattr(info, "has_artwork", False))
    return LocalFile(
        video_id=video_id,
        relative_path=relative_path,
        format=_file_format(candidate),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        tagged_at=_mtime_utc(stat),
        artwork_embedded=artwork_embedded,
        artwork_source=(
            ARTWORK_SOURCE_EMBEDDED_EXISTING if artwork_embedded else ARTWORK_SOURCE_NONE
        ),
        published_at=now,
    )


def _missing_local_file(video_id: str, relative_path: str) -> LocalFile:
    return LocalFile(
        video_id=video_id,
        relative_path=relative_path,
        format=_file_format(Path(relative_path)),
        size_bytes=None,
        mtime_ns=None,
        tagged_at=None,
        artwork_embedded=False,
        artwork_source=None,
        published_at=None,
    )


def assess_legacy_entry(
    root: Path | str,
    entry: LegacyArchiveEntry,
    *,
    now: datetime | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
) -> LegacyEntryAssessment:
    """Classify one legacy entry against the filesystem under *root*.

    Pure read-only: stats and (for an existing regular audio file) reads tags
    to record artwork facts.  Used by :func:`migrate_legacy` and by the
    read-only inventory so both agree on legacy path handling.
    """

    now = now or utc_now()
    if entry.is_unavailable:
        return LegacyEntryAssessment(entry=entry, outcome=OUTCOME_UNAVAILABLE)
    if not entry.is_path:
        return LegacyEntryAssessment(entry=entry, outcome=OUTCOME_LEGACY)

    root_path = Path(root)
    prefix = f"line {entry.line_no}: legacy path {entry.raw_value!r}"
    rel = entry.relative_path
    if rel is None:
        return LegacyEntryAssessment(
            entry=entry,
            outcome=OUTCOME_INVALID_PATH,
            warning=f"{prefix} is unsafe or invalid; kept as a legacy entry",
        )
    candidate = resolve_under_root(root_path, rel)
    if candidate is None:
        return LegacyEntryAssessment(
            entry=entry,
            outcome=OUTCOME_INVALID_PATH,
            relative_path=rel,
            warning=f"{prefix} escapes the library root; kept as a legacy entry",
        )

    try:
        is_link = candidate.is_symlink()
    except OSError:
        is_link = False
    regular = (not is_link) and is_regular_file(candidate)
    suffix = candidate.suffix.lower()
    if regular and suffix in AUDIO_EXTENSIONS:
        try:
            stat = candidate.stat()
        except OSError:
            stat = None
        if stat is not None:
            ai = _resolve_audio_info(audio_info)
            info = _safe_audio_info(ai, candidate)
            local = _ready_local_file(entry.video_id, rel, candidate, stat, info, now=now)
            return LegacyEntryAssessment(
                entry=entry,
                outcome=OUTCOME_READY,
                relative_path=rel,
                local_file=local,
            )

    # Something is present at the recorded path, but it is not a regular audio
    # file.  Never follow it or silently claim it is ready; preserve the entry
    # as a legacy alias and let the operator inspect the warning.
    try:
        exists = candidate.exists() or is_link
    except OSError:
        exists = False
    if exists:
        if is_link:
            detail = "is a symlink, not a regular audio file"
        elif regular:
            detail = f"is not a recognised audio file (suffix {candidate.suffix!r})"
        else:
            detail = "is not a regular file"
        return LegacyEntryAssessment(
            entry=entry,
            outcome=OUTCOME_INVALID_PATH,
            relative_path=rel,
            warning=f"{prefix} {detail}; kept as a legacy entry",
        )

    return LegacyEntryAssessment(
        entry=entry,
        outcome=OUTCOME_MISSING,
        relative_path=rel,
        local_file=_missing_local_file(entry.video_id, rel),
    )


# ---------------------------------------------------------------------------
# Migration into StateStore
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LegacyMigrationEntry:
    """Per-entry outcome of :func:`migrate_legacy`.

    ``outcome`` is one of :data:`MIGRATION_OUTCOMES`; ``state`` is the
    resulting item state (``None`` for ``skipped_existing``).
    """

    video_id: str
    line_no: int
    raw_value: str
    outcome: str
    relative_path: str | None = None
    warning: str = ""

    @property
    def state(self) -> ItemState | None:
        return _STATE_BY_OUTCOME.get(self.outcome)

    def to_dict(self) -> dict[str, Any]:
        state = self.state
        return {
            "video_id": self.video_id,
            "line_no": self.line_no,
            "raw_value": self.raw_value,
            "outcome": self.outcome,
            "state": state.value if state is not None else None,
            "relative_path": self.relative_path,
            "warning": self.warning,
        }


@dataclass(frozen=True, slots=True)
class MigrationReport:
    """Result of importing ``downloaded.txt`` into a state store."""

    root: Path
    archive_path: Path
    archive_exists: bool
    imported_at: datetime | None = None
    legacy_imported_at: str | None = None
    entries: tuple[LegacyMigrationEntry, ...] = ()
    duplicates: tuple[LegacyArchiveEntry, ...] = ()
    malformed: tuple[LegacyMalformedLine, ...] = ()
    warnings: tuple[str, ...] = ()
    skipped_already_imported: bool = False
    counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def by_video_id(self) -> dict[str, LegacyMigrationEntry]:
        return {entry.video_id: entry for entry in self.entries}

    @property
    def ready_count(self) -> int:
        return int(self.counts.get(OUTCOME_READY, 0))

    @property
    def missing_count(self) -> int:
        return int(self.counts.get(OUTCOME_MISSING, 0))

    @property
    def unavailable_count(self) -> int:
        return int(self.counts.get(OUTCOME_UNAVAILABLE, 0))

    @property
    def legacy_count(self) -> int:
        return int(self.counts.get(OUTCOME_LEGACY, 0))

    @property
    def invalid_path_count(self) -> int:
        return int(self.counts.get(OUTCOME_INVALID_PATH, 0))

    @property
    def duplicate_path_count(self) -> int:
        return int(self.counts.get(OUTCOME_DUPLICATE_PATH, 0))

    @property
    def skipped_existing_count(self) -> int:
        return int(self.counts.get(OUTCOME_SKIPPED_EXISTING, 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "archive_path": str(self.archive_path),
            "archive_exists": self.archive_exists,
            "imported_at": to_iso(self.imported_at) if self.imported_at else None,
            "legacy_imported_at": self.legacy_imported_at,
            "skipped_already_imported": self.skipped_already_imported,
            "total": self.total,
            "counts": {key: int(self.counts.get(key, 0)) for key in MIGRATION_OUTCOMES},
            "entries": [entry.to_dict() for entry in self.entries],
            "duplicates": [entry.to_dict() for entry in self.duplicates],
            "malformed": [line.to_dict() for line in self.malformed],
            "warnings": list(self.warnings),
        }


def _empty_counts() -> dict[str, int]:
    return {key: 0 for key in MIGRATION_OUTCOMES}


def _record_missing(
    store: "StateStore", video_id: str, local_file: LocalFile, *, now: datetime
) -> None:
    """Create MISSING + frozen local_files row atomically when supported."""

    helper = getattr(store, "record_missing_file", None)
    if callable(helper):
        helper(video_id, local_file, now=now)
        return
    # Fallback per contract: READY then MISSING (record_missing keeps the row).
    store.record_ready(video_id, local_file, now=now, delete_journal=False)
    store.record_missing(video_id, now=now)


def migrate_legacy(
    store: "StateStore",
    root: Path | str,
    *,
    now: datetime | None = None,
    audio_info: Callable[[Path], AudioInfo] | None = None,
    force: bool = False,
) -> MigrationReport:
    """Import ``<root>/downloaded.txt`` into *store*; never touches the archive.

    The caller decides *when* to migrate (the sync imports only when
    ``legacy_archive_imported_at`` is unset).  When the meta key is already set
    and ``force`` is false this is a no-op returning a report with
    ``skipped_already_imported=True``.  When it runs, the meta key is set to
    ``to_iso(now)`` at the end (even for a missing/empty archive, recording
    that the one-time import was performed).

    Existing items are never overwritten or downgraded, tombstones are never
    resurrected, and every per-entry warning is collected in
    ``report.warnings``.  State writes go through the store's transition
    methods, so against a read-only store they only modify its in-memory
    working copy.
    """

    now = now or utc_now()
    root_path = Path(root)
    archive_path = root_path / ARCHIVE_FILENAME
    existing_meta = store.get_meta(LEGACY_IMPORTED_META_KEY)
    counts = _empty_counts()

    if existing_meta is not None and not force:
        return MigrationReport(
            root=root_path,
            archive_path=archive_path,
            archive_exists=archive_path.is_file(),
            imported_at=None,
            legacy_imported_at=existing_meta,
            duplicates=(),
            malformed=(),
            warnings=(),
            skipped_already_imported=True,
            counts=counts,
        )

    archive = parse_downloaded_txt(archive_path)
    ai = _resolve_audio_info(audio_info)

    # One local_files row per path: seed ownership from any pre-existing state
    # so a re-import/partial store cannot violate UNIQUE(library_id, path).
    claimed_paths: dict[str, str] = {}
    try:
        existing_files = store.list_local_files()
    except Exception:
        existing_files = []
    for local in existing_files:
        rel = normalize_relative_path(local.relative_path) or local.relative_path
        claimed_paths.setdefault(rel, local.video_id)

    entries: list[LegacyMigrationEntry] = []
    warnings: list[str] = list()

    for entry in archive.unique_entries:
        existing_item = store.get_item(entry.video_id)
        if existing_item is not None:
            counts[OUTCOME_SKIPPED_EXISTING] += 1
            entries.append(
                LegacyMigrationEntry(
                    video_id=entry.video_id,
                    line_no=entry.line_no,
                    raw_value=entry.raw_value,
                    outcome=OUTCOME_SKIPPED_EXISTING,
                    relative_path=entry.relative_path,
                    warning=f"already tracked with state {existing_item.state.value}; left unchanged",
                )
            )
            continue

        assessment = assess_legacy_entry(root_path, entry, now=now, audio_info=ai)
        outcome = assessment.outcome
        warning = assessment.warning
        relative_path = assessment.relative_path or entry.relative_path
        final_outcome = outcome

        if outcome == OUTCOME_UNAVAILABLE:
            store.record_unavailable(
                entry.video_id,
                reason=UNAVAILABLE_REASON,
                message=UNAVAILABLE_MESSAGE,
                now=now,
            )
        elif outcome == OUTCOME_LEGACY:
            store.record_legacy(entry.video_id, now=now)
        elif outcome == OUTCOME_INVALID_PATH:
            store.record_legacy(entry.video_id, now=now)
            if warning:
                warnings.append(warning)
        elif outcome in (OUTCOME_READY, OUTCOME_MISSING):
            rel = assessment.relative_path
            assert rel is not None  # ready/missing always carry a safe path
            owner = claimed_paths.get(rel)
            if owner is not None and owner != entry.video_id:
                # UNIQUE(local path) allows one owner; keep this id archived as
                # a no-path alias so it is neither re-downloaded nor playlisted.
                store.record_legacy(entry.video_id, now=now)
                final_outcome = OUTCOME_DUPLICATE_PATH
                warning = (
                    f"line {entry.line_no}: legacy path {rel!r} is already owned by "
                    f"video {owner!r}; kept {entry.video_id!r} as a legacy alias "
                    "(not playlisted, not re-downloaded)"
                )
                warnings.append(warning)
            elif outcome == OUTCOME_READY:
                assert assessment.local_file is not None
                store.record_ready(
                    entry.video_id,
                    assessment.local_file,
                    now=now,
                    delete_journal=False,
                )
                claimed_paths[rel] = entry.video_id
            else:
                assert assessment.local_file is not None
                _record_missing(store, entry.video_id, assessment.local_file, now=now)
                claimed_paths[rel] = entry.video_id
        else:  # pragma: no cover - defensive; assessment outcomes are closed
            raise LegacyArchiveError(
                f"unexpected legacy assessment outcome {outcome!r} for {entry.video_id}"
            )

        counts[final_outcome] += 1
        entries.append(
            LegacyMigrationEntry(
                video_id=entry.video_id,
                line_no=entry.line_no,
                raw_value=entry.raw_value,
                outcome=final_outcome,
                relative_path=relative_path,
                warning=warning if final_outcome in (OUTCOME_INVALID_PATH, OUTCOME_DUPLICATE_PATH) else "",
            )
        )

    imported_iso = to_iso(now)
    store.set_meta(LEGACY_IMPORTED_META_KEY, imported_iso)

    return MigrationReport(
        root=root_path,
        archive_path=archive_path,
        archive_exists=archive.exists,
        imported_at=now,
        legacy_imported_at=imported_iso,
        entries=tuple(entries),
        duplicates=archive.duplicates,
        malformed=archive.malformed,
        warnings=tuple(warnings),
        skipped_already_imported=False,
        counts=counts,
    )


__all__ = [
    "ARCHIVE_FILENAME",
    "ARTWORK_SOURCE_EMBEDDED_EXISTING",
    "ASSESSMENT_OUTCOMES",
    "LEGACY_IMPORTED_META_KEY",
    "LegacyArchiveEntry",
    "LegacyArchiveResult",
    "LegacyEntryAssessment",
    "LegacyMalformedLine",
    "LegacyMigrationEntry",
    "MIGRATION_OUTCOMES",
    "MigrationReport",
    "OUTCOME_DUPLICATE_PATH",
    "OUTCOME_INVALID_PATH",
    "OUTCOME_LEGACY",
    "OUTCOME_MISSING",
    "OUTCOME_READY",
    "OUTCOME_SKIPPED_EXISTING",
    "OUTCOME_UNAVAILABLE",
    "UNAVAILABLE_MESSAGE",
    "UNAVAILABLE_REASON",
    "VIDEO_ID_RE",
    "assess_legacy_entry",
    "is_regular_file",
    "is_valid_video_id",
    "migrate_legacy",
    "normalize_relative_path",
    "parse_downloaded_text",
    "parse_downloaded_txt",
    "resolve_under_root",
]
