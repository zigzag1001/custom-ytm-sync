# ytm-sync rewrite — architecture and working contract

This document is the working contract for the rewrite on branch `rewrite`.
`REWRITE_REQUIREMENTS.md` is the behavioural source of truth.  Read both
before changing code under `src/ytm_sync`.

## Layout

```text
src/ytm_sync/
  config.py            typed Settings from env/.env (Lead)
  models.py            shared dataclasses / enums (Lead)
  errors.py            ConfigError, StateError, ReadOnlyViolation, ...
  exit_codes.py        distinct exit codes
  timeutil.py          UTC clock helpers
  domain/
    naming.py          title cleaning, artist prefix stripping, sanitization, paths
    release_policy.py  MusicBrainz candidate scoring + deterministic release choice
    metadata.py        source metadata extraction, enrichment -> resolved metadata
    failures.py        permanent / transient / local failure classification
    state_machine.py   allowed transitions, planning decisions, retry backoff
  adapters/
    fs.py              WriteGate, atomic/no-clobber file helpers, ReadOnlyAuditGuard
    state.py           SQLite StateStore (per-root state.sqlite3; relocatable)
  state_paths.py       per-root DB/lock layout: default .ytm-sync/ or YTM_SYNC_STATE_DIR/<root-key>/
  state_copies.py      cold in-library DB mirror (local SQLite snapshot, plain copy to library, timeout), bootstrap from cold, existing-DB resolution
  console.py           CLI console logging: info/debug levels, -v/--quiet, YTM_SYNC_LOG_LEVEL, timestamped lines
    legacy.py          read-only downloaded.txt parser
    ytmusic.py         yt-dlp flat inspection + single-pass download (staging)
    audio.py           ffmpeg Opus encode, mutagen tag/read/validate
    essentia.py        CPU Essentia content tagging subprocess adapter for new tracks (optional)
    artwork.py         Cover Art Archive + cropped YouTube thumbnail
    musicbrainz.py     rate-limited MusicBrainz client (search + release-group tags)
    rsgain.py          full-root `rsgain easy ...` + explicit-file `rsgain custom ...` wrapper
    subsonic.py        Navidrome/Subsonic client: token auth, typed envelope/errors
    notifier.py        ntfy adapter (timeout, status checks, never raises)
  vendor/essentia_tagger/  verbatim fork tag_music.py from branch origin/copilot/create-wav-for-analysis (d1749f4),
                           download_models.sh, LICENSE, VENDOR.md (not imported)
  services/
    sync.py            per-root orchestration
    publish.py         staging -> metadata -> tag/artwork -> optional Essentia CPU -> atomic publish -> commit
    playlists.py       derive M3U8 from snapshots + committed local files
    maintenance.py     incremental ReplayGain ledger (new/changed/external files), full sweeps
    controls.py        spoticheck/del workflow + pending work
    inventory.py       read-only audit / old-vs-new planner comparison
    requeue.py         explicit clear of tombstone/unavailable/failure state
    reporting.py       human log lines + structured run records + summaries
  cli.py               `ytm-sync sync|control|inventory|requeue`
  __main__.py          `python -m ytm_sync`
tests/
  unit/...             pure domain + adapter tests (no live services)
  integration/...      fake external adapters, local HTTP servers, CLI subprocesses
```

The domain never reads env vars, does I/O, runs subprocesses or imports
yt-dlp/mutagen/sqlite3.  Services receive typed `Settings` and adapters.
Adapters are thin and testable.  Do not import one entry-point script from
another.

## Read-only mode (the safety switch)

- Config: `YTM_SYNC_READ_ONLY=1` (also `true/yes/on`), or global CLI flag
  `--read-only` (accepted before or after the subcommand).  `inventory` is
  always read-only regardless of the flag.
- Meaning: **zero filesystem creation, modification or deletion**, including
  the state database and its `-wal`/`-shm` sidecars, `.ytm-sync/` directory,
  lock files, backups, logs (`current.log`/`last.log`), playlists, artwork,
  thumbnails, info JSON, staging/work dirs, quarantine/trash, archive files
  and audio tagging/ReplayGain writes.  Reads are allowed.
- Also suppress state-changing external actions: no yt-dlp download, no
  ffmpeg, no rsgain, no ntfy POST, no Navidrome playlist mutation
  (`updatePlaylist`), no quarantine moves.  Read-only network reads that are
  needed for planning are allowed: flat yt-dlp inspection (with cookies loaded
  into memory and `cachedir=False`), MusicBrainz GETs if a caller needs them,
  Subsonic GETs for audit.  In practice read-only sync only lists sources.
- Read-only sync still performs the full local plan: legacy import, pending
  publish recovery, reconciliation/adoption, source snapshots, planned
  downloads and would-be playlist contents all run against an **in-memory
  SQLite working copy**.  An existing state DB is loaded read-only
  (`mode=ro&immutable=1`) and copied into memory with SQLite's backup API;
  the source connection is closed immediately, so every state mutation in
  read-only mode affects only the throwaway copy.  Maintenance reports what it
  would do.  No file is touched.
- If an existing state DB has a non-empty `-wal` sidecar, persistent read-only
  opening fails closed with a clear StateError (run a normal sync once to
  checkpoint, or do not run read-only against a live writer).
- Defence in depth:
  1. Services branch on `settings.read_only` and only plan.
  2. `WriteGate(read_only=True)` raises `ReadOnlyViolation` on every mutator.
  3. CLI installs `ReadOnlyAuditGuard` (Python audit hook) for read-only runs;
     any `open` for write, mkdir/remove/rename/link/symlink/chmod/utime/truncate
     or `subprocess.Popen` raises `ReadOnlyViolation`.  `ytm_sync` sets
     `sys.dont_write_bytecode`; the CLI bootstrap can be run as `python -B`.
  4. Tests snapshot the whole tree (paths, contents, mtime_ns, size) and assert
     equality after read-only sync/control/inventory, and fake adapters assert
     no mutating calls.

## Configuration

`config.parse_settings(env, root_overrides=..., read_only_override=...)` is
pure and testable.  `load_dotenv_file()` is called only by the CLI bootstrap.
Legacy names are preserved: `OUTPUT_DIRS`, `MUSICBRAINZ_CONTACT`,
`YTDL_NO_MUSICBRAINZ`, `YTDL_COOKIES`, `YTDL_PO_TOKEN`, `YTDL_BGUTIL_URL`,
`NTFY_URL`/`NTFY_url`, `NTFY_USER`, `NTFY_PASSWORD`, `NAVI_URL`, `NAVI_USER`,
`NAVI_PASS`, `SALT`, `SUB_VER`, `SUB_C`.

New: `YTM_SYNC_READ_ONLY`; `NAVI_PATH_MAP` entries `REMOTE_PREFIX=LOCAL_ROOT`
separated by `;` or newlines (e.g. `/music/org/=/music/`), local roots must be
configured `OUTPUT_DIRS`; retry/recheck/MB/tool knobs in `config.py`.
`--root DIR` may be repeated to override `OUTPUT_DIRS` for a run.

`NavidromeSettings.require_ready()` is called by control only.  Sync must work
without Navidrome, ntfy or (when `YTDL_NO_MUSICBRAINZ=1`) MusicBrainz settings.
Secrets live in `Settings._secrets`; `settings.redact(text)` is applied before
logging/error persistence.  `repr(settings)` never exposes secrets.

## Time

`timeutil.utc_now() -> datetime` (aware UTC), `to_iso(dt)`, `parse_iso(text)`.
Adapters/services that need deterministic tests accept an injected `clock`
callable and, where relevant, `sleep` / `random` callables.  SQLite stores ISO
UTC strings; compare only aware datetimes.

## Domain APIs

### naming.py

- `clean_title(text: str) -> str`: removes YouTube noise (bracketed or trailing
  credit/quality/edition labels) using the list in requirements §5.  May return
  `""`; callers apply the fallback.
- `strip_artist_prefix(title: str, artists: Sequence[str]) -> str`: strips one
  leading artist / comma-joined-artists prefix followed by `-`, `–` or `—`
  (case-insensitive, optional surrounding spaces).
- `sanitize_component(name: str, *, fallback: str = "Unknown", max_bytes: int = 180) -> str`:
  NFKC, replaces invalid/control characters and separators, collapses
  whitespace/underscores, strips leading/trailing spaces/dots, handles Windows
  reserved names and max UTF-8 byte length, returns fallback when empty.
- `build_relative_path(title: str, album: str, artists: Sequence[str]) -> str`:
  POSIX relative path `<primary>/<album>/<all artists> - <title>.opus`;
  fallbacks `Unknown Artist` / `Unknown` / `Unknown Title`; the filename is
  length-bounded so a collision suffix still fits.  Pure.
- `with_collision_suffix(relative_path: str, n: int) -> str`: n>=2 gives
  `... (n).opus` (or before the final extension), truncated safely.

### release_policy.py

```python
@dataclass(frozen=True)
class MatchQuery:
    title: str
    artists: tuple[str, ...] = ()
    album: str = ""

@dataclass(frozen=True)
class MatchResult:
    recording: Mapping[str, Any]       # raw MB recording dict
    release: Mapping[str, Any] | None  # selected preferred release
    release_aligned: bool              # safe to apply release-derived fields
    confidence: float                  # 0..100
    title_similarity: float
    artist_similarity: float | None
    album_similarity: float | None
    recording_genres: tuple[str, ...]
    release_group_id: str | None

def choose_match(recordings, query, *, threshold: float = 82.0,
                 preferred_countries: Sequence[str] = ("XW", "US")) -> MatchResult | None
def select_release(releases, *, preferred_album: str | None = None,
                   preferred_countries: Sequence[str] = ("XW", "US")) -> Mapping[str, Any] | None
```

Scoring/gating (document exact chosen constants in the module):
title and primary-artist similarity must pass gates (RapidFuzz), MB relevance
score is blended when present, candidates below `threshold` are rejected, ties
break deterministically by recording id.  No real artist (fallback
`Unknown Artist`) uses title-only scoring with a stricter gate.  Release
selection is pure and deterministic: album alignment first when a query album
is present, then official status, then preferred-country priority (`XW` before
`US`, considering top-level `country` and `release-event-list` ISO codes), then
earliest date, then release id.  `release_aligned` is true when no query album
is present or the selected release title aligns with it; release-derived
fields are only applied when aligned.  Fallback genre tags come from the
selected recording's chosen release group only.

### metadata.py

- `build_source_metadata(info: Mapping[str, Any], *, playlist_id: str = "", source_url: str = "") -> SourceMetadata`
  extracts artists (info.artists, else split info.artist, else uploader minus
  ` - Topic`, else Unknown Artist), cleans title + strips artist prefix, cleans
  album (may stay empty), date/year, track/disc, genres, description, source URL
  (info.webpage_url or canonical), youtube fields.  Fallbacks: Unknown Title,
  Unknown Artist.  `source_url`/`playlist_id` arguments override context when
  provided.
- `MatchQuery` for the adapter: title, artists, album only when nonempty.
- `enrichment_from_match(match: MatchResult, *, release_group_tags: Sequence[str] = ()) -> MusicBrainzEnrichment`
  recording id/ISRC/artist ids/genres always from the selected recording;
  release id/label/catalog/album/year only when `match.release` exists and
  `release_aligned`; genres = recording genres, else release-group tags, max 5
  deterministic.
- `resolve_metadata(source: SourceMetadata, enrichment: MusicBrainzEnrichment | None = None) -> ResolvedMetadata`
  precedence: title/artists always YouTube/fallback and never overwritten;
  source album/date preserved when nonempty (MB fills only missing);
  album_artist = source.album_artist or primary artist; genres = source genres
  else MB genres; description/source URL YouTube; MB ids/ISRC/label/catalog/
  release id from enrichment; provenance records `youtube`, `musicbrainz`,
  `fallback`, or `missing` per field.

### failures.py

```python
@dataclass(frozen=True)
class FailureInfo:
    category: FailureCategory       # permanent | transient | local
    code: str                       # stable machine code
    message: str
    permanent_reason: str | None = None

def classify_download_error(message: str, *, availability: str | None = None,
                            exception_type: str | None = None) -> FailureInfo
```

Local patterns first (disk full, read-only fs, permission denied, local OSError),
then permanent availability/error patterns (private, removed, terminated,
age-restricted, members-only, premium-only, unavailable, geo-blocked, ...),
then transient patterns (429/rate limit, 5xx, timeout, connection/DNS, bot
check/PO-token/provider outage, unknown errors -> transient).  Include
`is_permanent_availability(value)`.

### state_machine.py

```python
class ItemEvent(StrEnum): ADOPT_FILE, FILE_MISSING, DOWNLOAD_SUCCEEDED,
    TRANSIENT_FAILURE, LOCAL_FAILURE, VIDEO_UNAVAILABLE, DELETE_ACKNOWLEDGED,
    REQUEUE, RECHECK_UNAVAILABLE
class PlannedAction(StrEnum): DOWNLOAD_NEW, DOWNLOAD_REPAIR, DOWNLOAD_RETRY,
    DOWNLOAD_RECHECK, SKIP_PRESENT, SKIP_UNAVAILABLE, SKIP_TOMBSTONED,
    SKIP_LEGACY, SKIP_WAITING_RETRY, SKIP_LOCAL_FAILURE, SKIP_DUPLICATE
@dataclass(frozen=True)
class PlanDecision: action: PlannedAction; reason: str = ""
class InvalidTransition(ValueError): ...

def next_state(current: ItemState | None, event: ItemEvent) -> ItemState | None
def plan_track(current: ItemState | None, *, now: datetime,
               next_retry_at: datetime | None = None,
               unavailable_at: datetime | None = None,
               unavailable_checked_at: datetime | None = None,
               recheck_days: int = 0) -> PlanDecision
def compute_next_retry(now: datetime, attempt_count: int, *,
                       base_seconds: float, max_seconds: float,
                       jitter: float = 0.0,
                       random_value: float | None = None) -> datetime
```

Rules: tombstones can never transition back to ready/legacy via adoption or
download; only `REQUEUE` -> `None` clears one.  `FILE_MISSING` only from ready
(missing stays missing); missing is distinct from tombstoned.  `UNAVAILABLE`
plans `DOWNLOAD_RECHECK` only when `recheck_days > 0` and the check timestamp
is absent or older than the interval; else `SKIP_UNAVAILABLE`.  Retryable
failures wait until `next_retry_at`; local failures are skipped (explicit
requeue).  Backoff = `min(max_seconds, base_seconds * 2**(attempt_count-1))`,
with bounded jitter `(1 + jitter*(2*r-1))`, clamped to `max_seconds`; attempt
count starts at 1.

## Adapter APIs

### fs.py

- `WriteGate(read_only: bool, root: Path | None = None)`:
  `ensure_write(op, path=None)`, `mkdir`, `write_text`, `write_bytes`,
  `atomic_write_text(path, text, encoding="utf-8")` (same-dir temp + replace),
  `write_text_if_changed(path, text) -> bool`, `unlink`, `replace`, `rename`,
  `link_no_clobber(src, dst)` (hardlink + unlink src; FileExistsError on
  collision; never overwrites), `rmtree`, `quarantine(root, relative_path, *, now, token=None) -> Path`
  (atomic move into `<root>/.ytm-sync/trash/<timestamp>-<token>-<filename>`,
  rejects unsafe relative paths/symlinks, never overwrites).  All mutators call
  `ensure_write`.  `ReadOnlyViolation` when read-only.
- `ReadOnlyAuditGuard(active=True)`: `install()`, `activate()`, `deactivate()`,
  context-manager support.  One process-wide audit hook; blocks write `open`s
  and mutating os events + `subprocess.Popen` with `ReadOnlyViolation`.
  Internal flag allows deactivation for tests cleanup.
- `ensure_within_root(root, candidate)` / safe relative path validators usable
  by controls and state.

### state.py

`StateStore.open(root, *, read_only=False, clock=utc_now, state_dir=None) -> StateStore` (or
`StateStore(root, read_only=..., clock=..., state_dir=...)`); context manager; attributes
`root`, `read_only`, `in_memory`, `is_new`, `writable`, `library_id="default"`.
Read-write creates `<root>/.ytm-sync/state.sqlite3` with WAL, foreign keys,
busy_timeout, versioned schema migrations, and closes with a WAL checkpoint so
an idle DB can be opened read-only.  **All read-only stores are in-memory
working copies**: `in_memory=True`, `writable=True`, `read_only=True`; state
methods may mutate the copy for simulation and never touch disk.  With an
existing DB: fail closed if a non-empty `-wal` exists; open
`file:...?mode=ro&immutable=1`, copy via `src.backup(memory_conn)`, close the
source, verify schema version; if the copied DB is an older supported schema
(e.g. v1 without `replaygain_files`), missing migrations are applied **to the
in-memory copy only** before validation; `is_new=False` and `legacy_imported`
comes from the copied meta.  Newer-than-supported schemas are rejected.  With
no/empty DB: fresh `:memory:` + schema, `is_new=True`.  Schema version is 2.

**Active state on local host storage + cold copy in the library
(`YTM_SYNC_STATE_DIR` / `Settings.state_dir`).**  By default (state_dir unset)
the DB is `<root>/.ytm-sync/state.sqlite3` and advisory locks are
`<root>/.ytm-sync/locks/{job,control}.lock`.  When `state_dir` is set,
`state_paths.py` maps each root's **active** DB to
`<state_dir>/<root-key>/state.sqlite3` and locks to `.../locks/`, where
`<root-key>` is the first 16 hex chars of SHA-256 of the case-normalized
resolved root path.  The library root, logs, runs, playlists, staging and
trash stay in the library.  Only the active DB is a live SQLite database.

`state_copies.py` maintains a **cold copy** at the fixed in-library path
`<root>/.ytm-sync/state.sqlite3` (no root key).  `mirror_cold_state(root,
state_dir, library_timeout=...)` never lets SQLite open or write a database on
the library filesystem: SQLite's online backup API from a read-only connection
to the active DB builds a snapshot in the **local** active-state directory
(`<state_dir>/<root-key>/.state.sqlite3.mirror.<pid>.<token>.local.tmp`),
`PRAGMA quick_check` validates it there, and only then is the finished
standalone DB copied as **plain bytes** to a temp file in
`<root>/.ytm-sync/` (`.state.sqlite3.mirror.<pid>.<token>.tmp`), flushed and
`fsync`ed, atomically renamed over the cold file, with stale cold
`-wal`/`-shm`/`-journal` sidecars removed.  No directory fsync is attempted on
the library filesystem (a known stall point on SMB/NFS/FUSE mounts); the cold
copy is regenerable and the active DB is authoritative.  The active DB is
never modified.  Local and library temp files are removed after success or
ordinary failure; a hard timeout leaves only potentially orphaned temps.

The mirror runs in a daemon worker joined with
`settings.tools.cold_mirror_timeout_seconds` (`YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS`,
default 60s), covering local snapshot, library write, fsync and rename.  A
timeout cancels the worker, raises `StateError` naming the last stage reached,
and leaves the active DB intact/authoritative; an abandoned worker that later
unblocks notices cancellation before a rename, cleans its temps and exits.
INFO logs are emitted before each blocking stage (`taking local snapshot`,
`local snapshot ready ... copying`, `copy written ... fsyncing library temp`,
`library temp synced; replacing cold copy atomically`, `cold copy replaced`);
DEBUG adds temp paths, local SQLite steps and periodic copy progress.

After each mutating operation `run_sync` mirrors per root (unless the root was
skipped), `run_control` mirrors all configured roots after its inner work
(including unhandled-error capture), and `run_requeue` mirrors at the end;
mirror failures/timeouts are appended as errors and force a nonzero exit (root
failure for sync/control, partial for requeue) while the active DB stays
intact.  `StateStore.close()` does not mirror implicitly; the service/CLI
command boundary owns it.

When a writable `StateStore` opens and the active DB is missing/empty but the
cold copy exists, `bootstrap_active_from_cold` validates the cold header/WAL
state and copies cold bytes to the active path (temp + fsync + atomic replace,
clearing stale active sidecars) before opening.  A cold copy with a non-empty
`-wal` or a non-SQLite cold file fails closed with a clear `StateError`.
Read-only `StateStore` opens use the active DB when present, otherwise
snapshot the cold copy in memory without creating anything.  Inventory's
`state_path`/`state_existed_on_disk` and control's pending-cleanup root scan
use `existing_state_db_path`/`state_db_exists` (active else cold).  The active
DB is authoritative whenever it exists; restoring an older library/cold copy
over an existing active DB requires clearing the active key dir (documented).

WAL-init SQLite errors report the step (e.g. `while trying to enable WAL
journal mode`) plus an actionable `database is locked` hint covering
concurrent processes and filesystems without SQLite WAL/locking support.
Docker/Compose bind-mounts the host project's `./state` directory at
`/var/lib/ytm-sync` and sets `YTM_SYNC_STATE_DIR` there; the image pre-creates
that directory owned by UID 1000, and `forcron.sh` creates/chowns the host
`state/` directory.  Cold copies inside the library carry state for backup and
moving without rekeying; a fresh/moved active directory bootstraps from them.

Tables (all timestamps ISO UTC text, nullable fields explicit; FKs ON):

- `library_items(library_id, video_id, state CHECK in valid states,
  unavailable_reason, retry_category, last_error, attempt_count CHECK >=0,
  next_retry_at, unavailable_at, unavailable_checked_at, state_changed_at,
  created_at, updated_at, PK(library_id, video_id))`
- `local_files(library_id, video_id, relative_path CHECK nonempty and relative,
  format, size_bytes CHECK >=0, mtime_ns, tagged_at, artwork_embedded,
  artwork_source, published_at, PK(library_id, video_id),
  UNIQUE(library_id, relative_path), FK -> library_items ON DELETE CASCADE)`
- `tombstones(library_id, video_id, relative_path, tombstoned_at, reason,
  PK(library_id, video_id), FK -> library_items ON DELETE CASCADE)`
- `sources(id INTEGER PK AUTOINCREMENT, library_id, kind CHECK, youtube_id,
  url, title, origin, active, config_json, created_at, updated_at,
  last_refreshed_at, last_error, UNIQUE(library_id, kind, youtube_id))`
- `source_members(source_id FK CASCADE, position CHECK >=0, video_id,
  PK(source_id, position))`
- `pending_control_work(id INTEGER PK AUTOINCREMENT, library_id, kind CHECK
  ('sync_request','delete'), dedupe_key, payload_json, status CHECK
  ('pending','server_removed','done'), attempts, run_id, created_at,
  updated_at, last_error, UNIQUE(library_id, kind, dedupe_key))`
- `publish_journal(video_id PK, relative_path, run_id, created_at,
  FK -> library_items? no: may precede item creation; keep standalone)`
- `replaygain_files(library_id, relative_path CHECK nonempty/relative,
  size_bytes CHECK >=0, mtime_ns, status CHECK IN ('ok','failed'), scanned_at,
  last_error, PK(library_id, relative_path))` — per-root ReplayGain ledger,
  independent of `local_files` so external/untracked audio is covered too.
  Rows hold the file facts **after** the last rsgain pass; matching `ok` rows
  are skipped, changed/failed/new files are scanned, rows for missing files
  are pruned.

Required methods (state-dev may add helpers, but keep these names):

```python
# meta
get_meta(key) -> str | None
set_meta(key, value) -> None
# reads
get_item(video_id) -> LibraryItem | None
list_items() -> list[LibraryItem]
get_local_file(video_id) -> LocalFile | None
get_local_file_by_path(relative_path) -> LocalFile | None
list_local_files() -> list[LocalFile]
get_tombstone(video_id) -> Tombstone | None
list_tombstones() -> list[Tombstone]
# transitions (each atomic; clock default if now omitted)
record_ready(video_id, local_file: LocalFile, *, now, delete_journal=True) -> LibraryItem
record_missing(video_id, *, now) -> LibraryItem | None      # only READY -> MISSING; tombstone untouched
record_missing_file(video_id, local_file, *, now) -> LibraryItem  # atomic migration helper
record_unavailable(video_id, *, reason, message="", now) -> LibraryItem
record_retryable_failure(video_id, *, category: str, message, attempt_count: int, next_retry_at, now) -> LibraryItem
record_local_failure(video_id, *, message, now) -> LibraryItem
record_tombstone(video_id, *, relative_path: str | None, reason: str, now) -> LibraryItem
record_legacy(video_id, *, now) -> LibraryItem               # only creates LEGACY if absent; never overrides tombstone/ready/missing
requeue_item(video_id, *, now) -> bool                       # delete non-READY/MISSING + cascade; refuses READY/MISSING
delete_item(video_id) -> None                               # FK cascades local file + tombstone
# sources
upsert_source(*, kind, youtube_id, url, title, origin="urls_txt", active=True, config=None, now, refreshed=True) -> SourceRecord
replace_source_members(source_id, video_ids: Sequence[str], *, now) -> None  # atomic, sets refreshed time, clears error
set_source_error(source_id, message, *, now) -> None
set_source_active(source_id, active: bool, *, now) -> None
get_source(source_id) -> SourceRecord | None
find_source_by_url(url) -> SourceRecord | None
list_sources(active_only=False) -> list[SourceRecord]
get_source_members(source_id) -> list[SourceMember]          # ordered by position
# pending control work
request_sync(*, requested_by: str, now) -> PendingWork       # coalesce sync_request row, status pending
consume_pending_sync_requests(*, run_id: str, now) -> int    # pending -> done, returns count
count_pending_sync_requests() -> int
create_pending_work(kind, dedupe_key, payload, *, status=WorkStatus.PENDING, now) -> tuple[PendingWork, bool]  # (row, created)
get_pending_work(kind, dedupe_key) -> PendingWork | None
list_pending_work(kind=None) -> list[PendingWork]
update_pending_work(work_id, *, now, payload=..., status=..., last_error=..., bump_attempts=False, run_id=...) -> PendingWork
delete_pending_work(work_id) -> None
# publish journal
record_publish_journal(video_id, relative_path, run_id, *, now) -> None
list_publish_journal() -> list[PublishJournalEntry]
delete_publish_journal(video_id) -> None
# ReplayGain ledger (schema v2)
list_replaygain_files() -> list[ReplaygainRecord]
get_replaygain_file(relative_path) -> ReplaygainRecord | None
update_replaygain_files(upserts=(), *, delete_paths=(), now=None) -> None
integrity_check() -> list[str]                               # integrity_check + foreign_key_check
```

`record_ready`/`record_tombstone`/`record_*` keep `created_at`, update
`state_changed_at` only when state changes, and commit in one transaction.
`record_ready` clears failure fields (`attempt_count=0`, nulls) and sets state
`READY`; it refuses a TOMBSTONED item with `StateError`.  `record_tombstone`
sets state `TOMBSTONED`, writes the tombstone and removes the local_files row
atomically; it is idempotent and never resurrects.  State methods never raise
`ReadOnlyViolation`; read-only writes go to the in-memory copy only.

### legacy.py

`parse_downloaded_txt(path: Path) -> list[LegacyArchiveEntry]` (never writes)
with `video_id`, `raw_value` (`"UNAVAILABLE"`, `""` for bare, else relative
path), `line_no`.  Support tabs; strip; blank lines ignored; last duplicate
wins or first? Match legacy last-wins for lookups but report duplicates.
`migrate_legacy(store, root, *, now, clock?) -> MigrationReport` implements the
import rules: UNAVAILABLE -> unavailable; bare -> legacy; path -> validate safe
relative + exists regular audio -> ready + local file facts; missing ->
missing + local_files path retained; invalid/unsafe -> legacy + report.
Set `store.set_meta("legacy_archive_imported_at", iso)` only when this is a
new/migrated store (caller decides); DO NOT modify `downloaded.txt`.

### ytmusic.py

```python
class SourceInspectionError(RuntimeError):
    category: FailureCategory; message: str
class TrackDownloadError(RuntimeError):
    category: FailureCategory; code: str; message: str; permanent_reason: str | None
class YtMusicAdapter:
    def __init__(self, settings: YouTubeSettings, *, read_only: bool = False, logger=None)
    def inspect_source(self, url: str) -> SourceListing
    def download(self, video_id: str, url: str, staging_dir: Path) -> DownloadedTrack
```

`inspect_source`: flat (`extract_flat="in_playlist"`, `skip_download`, `cachedir=False`,
`ignoreerrors=True`).  Playlist result -> ordered `ListedEntry` IDs/URLs/titles;
single video result -> TRACK with one entry.  Album kind when URL has
`/album/`/`/browse/` or list ID starts `OLAK5uy_`.  For a clearly single-video
URL (`watch?v=` without list, `youtu.be/...`, `/shorts/...`) whose flat
inspection fails, return a TRACK listing for the parsed ID so planning/download
can classify failure (and record unavailable) instead of losing the source.
Playlist inspection failure raises SourceInspectionError.  Read-only loads
`YTDL_COOKIES` into `io.StringIO` (yt-dlp would otherwise rewrite the cookie
file at close) and never enables any write option.

`download`: staging_dir must already exist; creates no other dirs.  One
`extract_info(url, download=True)` pass with `ignoreerrors=False`,
`format="bestaudio/best"`, `writethumbnail=True`, `writeinfojson=True`,
`cachedir=False`, outtmpl under staging, no audio postprocessors (we transcode
ourselves).  Returns paths to raw audio/thumbnail/info JSON.  Errors ->
`TrackDownloadError` classified through `domain.failures.classify_download_error`;
OSError/disk issues -> LOCAL.  Do not retry inside the adapter (service owns
retries/backoff).  Cookies read-only as above.  Log/raise messages must not
expose cookies or PO tokens.

### audio.py

- `class AudioProcessingError(RuntimeError)` (local failure).
- `encode_opus(source: Path, destination: Path, *, ffmpeg_bin="ffmpeg", timeout=180.0) -> None`
  ffmpeg `libopus` high-quality VBR (e.g. `-b:a 256k -vbr on -application audio`),
  no video, no source metadata, `-nostdin -hide_banner -loglevel error -y`;
  nonzero/timeout/missing binary -> AudioProcessingError.  Destination in staging.
- `tag_opus(path: Path, metadata: ResolvedMetadata, artwork: Artwork | None) -> None`
  writes all fields from requirements §6 with the legacy-compatible tag names:
  title, artist (multi), album, albumartist, date, tracknumber, discnumber,
  genre (multi), comment (source URL), description; youtube_id,
  youtube_channel_id, youtube_playlist_id, youtube_view_count,
  youtube_like_count; mb_recording_id, mb_release_id, mb_artist_ids
  (comma-joined), isrc, label, catalog_number.  Artwork as FLAC Picture
  (`metadata_block_picture`, type 3 front cover, desc Cover, actual mime).
  Reopen and verify required fields (title, youtube_id == metadata.youtube_id,
  readable info) before returning; failure -> AudioProcessingError.  Never
  writes outside `path`.
- `read_audio_info(path: Path) -> AudioInfo` never raises: youtube_id from
  `youtube_id` tag or YouTube URL in comment; title/artists/duration (int
  seconds, -1 unknown)/has_artwork/readable.  Supports opus, ogg, flac, mp3,
  m4a at minimum; robust to odd filenames/Unicode.

### essentia.py (optional CPU content tagging of new tracks)

- `EssentiaTagger(settings: EssentiaSettings, *, runner=None, python=None,
  tag_reader=None)`; importing it never imports Essentia/TensorFlow.  It runs
  the vendored `src/ytm_sync/vendor/essentia_tagger/tag_music.py` as a
  subprocess with the current Python (`sys.executable`) in single-file CPU
  mode: `<staged.opus> --auto --single-file -w 1 -g <genres> -gt
  <genre_threshold> -mt <mood_threshold> -gf <format> --max-duration
  <seconds> --log-dir <root>/.ytm-sync/essentia-logs/<video_id>
  [--model-dir <dir>] [--overwrite]`.  Defaults match the manual tagger run
  (5 genres, genre threshold 10%, mood threshold 0.5%, parent_child,
  confidence tags on, 300s analysis, overwrite on); `YTM_SYNC_ESSENTIA_*`
  environment values are parsed into `Settings.essentia` (enabled default
  False in settings; Docker image ENV sets enabled=1, model dir
  `/app/essentia_models`; `YTM_SYNC_ESSENTIA_SCRIPT`/`_PYTHON` override the
  vendored script/interpreter).
- The vendored tagger is from the fork's actual temp-WAV conversion branch
  `origin/copilot/create-wav-for-analysis` (head `d1749f4`): its
  `_load_audio_for_analysis()` converts `.opus` to a temp 16 kHz mono
  `pcm_s16le` WAV with `ffmpeg` (`-vn -ac 1 -ar 16000 -c:a pcm_s16le`) for
  analysis, removes the temp file in `finally`, and writes tags back to Opus;
  not from `main` (`ff03317` reverts the earlier merged PR #1 `a49437f`;
  Essentia CPU `MonoLoader` fails on Opus with `Unsupported codec!`). Files
  are verbatim; no changes; provenance/license in `VENDOR.md`/`LICENSE`.
  `ffmpeg` is in the ytm-sync Docker image (the fork branch's own Dockerfile
  does not add it, so standalone tagger containers built from that branch
  need `ffmpeg` too).
- Failure mapping: disabled/missing staged file/missing script/launch
  OSError/nonzero exit/timeout (`subprocess.TimeoutExpired`, default 300s,
  configurable)/`Error writing tags`/unreadable readback/exit 0 with no
  `ESSENTIA_GENRE`/`ESSENTIA_MOOD` tags (unless overwrite disabled and the
  tagger logged `Skipping genres/moods`) all raise
  `ytm_sync.errors.EssentiaTaggingError`.  Success reads back `GENRE`, `MOOD`,
  `ESSENTIA_GENRE`, `ESSENTIA_MOOD` from the staged Opus with mutagen and logs
  the written tags; DEBUG logs the command and confidence dumps.  Tagger
  stdout/stderr is captured (not echoed raw except in failure details);
  TensorFlow/oneDNN chatter is suppressed with `TF_CPP_MIN_LOG_LEVEL=3`.
- Publish integration (`PublishService.publish`, optional
  `essentia_tagger`): after base `tag_opus` + initial read validation and
  destination choice, and only when not reusing an existing destination file,
  the staged Opus is tagged, then re-read with `audio_info` and must remain
  readable with the same embedded `youtube_id`; otherwise
  `EssentiaTaggingError`.  Only then is the publish journal written and the
  file atomically published.  Final size/mtime are recorded in `local_files`;
  playlists, the ReplayGain ledger and the cold mirror therefore see the
  final tagged bytes.  Existing READY files are never re-tagged; the
  existing-file reuse path never runs Essentia; read-only never publishes and
  never invokes the tagger.  Staging work is always cleaned by the caller.
- `_execute_planned` catches `EssentiaTaggingError` separately from other
  publish exceptions: records `record_retryable_failure(category=transient,
  attempt_count=previous_attempts+1, next_retry_at=compute_next_retry(...))`,
  returns `RETRYABLE_FAILURE` with reason `Essentia tagging failed: <safe>`,
  sets partial failure (exit 10), logs `Essentia tagging failed for ...; track
  was not published and will be retried after Ns: ...`.  No file is published
  and no untagged track can become READY.  Other publish/tag failures remain
  `LOCAL_FAILURE`; tagger outages do not require manual `requeue`.

### artwork.py

```python
class ArtworkError(RuntimeError)
class ArtworkResolver:
    def __init__(self, *, timeout=10.0, user_agent="ytm-sync/0.1.0", session=None)
    def resolve(self, *, thumbnail_path: Path | None = None,
                thumbnail_url: str | None = None,
                mb_release_id: str = "") -> Artwork | None
```
If `mb_release_id`: GET `https://coverartarchive.org/release/<id>/front-500`
(redirects allowed); validate HTTP 200, declared content type image/*, and
actual bytes via Pillow; return original bytes with detected real mime
(`image/jpeg`/`image/png`; convert other decodable image formats to JPEG).
If CAA fails/unavailable: YouTube thumbnail from staging file, else GET
`thumbnail_url`; decode with Pillow, center-crop square, convert RGB, save JPEG
quality 90; source `youtube_thumbnail`.  If nothing usable return None (track
still saves).  Never raises network errors to caller.  All GETs use timeout.

### musicbrainz.py

```python
class MusicBrainzClient:
    def __init__(self, settings: MusicBrainzSettings, *, session=None,
                 sleep=time.sleep, clock=time.monotonic, logger=None)
    def enrich(self, source: SourceMetadata) -> MusicBrainzEnrichment | None
    def search_recordings(self, query: str, *, limit=10) -> list[dict]  # may raise? internal
    def get_release_group_tags(self, release_group_id: str) -> tuple[str, ...]
```
Uses requests GET to `https://musicbrainz.org/ws/2/recording` (`query`, `fmt=json`,
`limit=10`) with User-Agent `ytm-sync/<version> ( <contact> )`, timeout from
settings.  Builds query from title, primary artist (`artist:"..."`), album
(`release:"..."`) only when present.  One shared rate limiter (>=1 req/sec,
`YTM_SYNC_MB_RATE_LIMIT`) for recording searches and release-group lookups;
first request may go immediately, subsequent wait.  `enrich`: disabled -> None;
search -> `release_policy.choose_match(..., threshold=settings.match_threshold,
preferred_countries=settings.preferred_countries)`; if no match -> None; if
selected recording has no recording genres and release_group_id and no source
genres -> fetch RG tags `GET /ws/2/release-group/<id>?inc=tags&fmt=json`;
`enrichment_from_match`.  Any network/HTTP/JSON/timeout error -> log and return
None; never prevents saving.  No writes, no cache files.

### subsonic.py

```python
class SubsonicError(RuntimeError): ...          # API or transport; never contains secrets
@dataclass(frozen=True) class SubsonicEntry: index; playlist_entry_id; song_id; path; title; artist; album; raw
@dataclass(frozen=True) class SubsonicPlaylist: id; name; song_count; entries: tuple[SubsonicEntry,...]
class SubsonicClient:
    def __init__(self, settings: NavidromeSettings, *, session=None)
    def get_playlists(self) -> list[SubsonicPlaylist]
    def get_playlist(self, playlist_id: str) -> SubsonicPlaylist
    def remove_entry(self, playlist_id: str, index: int) -> None
    def remove_indices(self, playlist_id: str, indices: Sequence[int]) -> None
```
Token `md5(password + salt)` hex, params `u,t,s,v,c,f=json` + endpoint args;
base `<NAVI_URL>/rest/<endpoint>`; GET timeout.  Validate HTTP 200, JSON,
`subsonic-response.status == "ok"`; API errors raise SubsonicError with code/
message; transport errors generic (don't include URL/query).  Entries: real
Navidrome has `id` (song id), `path`, and often NO `playlistEntryId`; parse
`playlistEntryId` if present, `songId`/`id` for song id, occurrence by index.
`remove_indices` sends `playlistId` plus repeated `songIndexToRemove` params;
validate nonnegative ints; `remove_entry` wraps single.  No mutating helper is
called in read-only mode (service's responsibility; add a `read_only` flag on
client optional so `remove_*` raise ReadOnlyViolation in read-only).

### notifier.py / rsgain.py

`NtfyNotifier(settings: NtfySettings, *, session=None, logger=None)`:
`enabled`, `send(title, message) -> bool`; POST url, header `t: title`, data
message, optional basic auth; timeout; 2xx required; logs and returns False on
any failure; NEVER raises into pipeline.  `read_only` runs must not call send.

`RsgainAdapter(executable="rsgain", *, timeout=1800.0, runner=subprocess.run)`:
`run(root: Path, *, skip_existing: bool = True, read_only: bool = False) -> None`
and `command(root, *, skip_existing=True)`; if read_only raise
ReadOnlyViolation (or caller skips).  `skip_existing=True` runs
`[exe, "easy", "-p", "no_album", "-S", str(root)]` (`full` mode);
`skip_existing=False` omits `-S` and runs `[exe, "easy", "-p", "no_album",
str(root)]` (`full-force` mode, rewriting already-present ReplayGain tags).
No shell, timeout, nonzero -> `ReplayGainError` with stderr tail.

`run_files(root, files, *, skip_existing=True, read_only=False)` and
`command_files(files, *, skip_existing=True)` implement explicit-file Custom
mode: `[exe, "custom", "-s", "i", "-c", "p", "-l", "-18", "-q", ("-S"),
"--", *files]`.  These flags reproduce the `no_album` Easy preset (write
standard RG tags, no album gain, target -18 LUFS, positive clipping
protection, default Opus/ID3v2/max-peak settings).  `skip_existing=True` maps
to `-S` and is used for first-seen/baseline files; changed/repaired/previously
failed files pass `skip_existing=False` so stale tags cannot cause a skip.
Empty `files` is a no-op; read-only raises before running; nonzero/timeout ->
`ReplayGainError` with stderr tail.  `maintenance.run_replaygain_maintenance`
calls this only for explicit ledger misses in batches, with per-file fallback
on batch failure.

## Services/orchestration (Lead)

The Lead owns `sync.py`, `publish.py`, `controls.py`, `cli.py`,
`reporting.py`, `requeue.py`; playlists/maintenance/inventory may be delegated
and are imported by sync/control through small, documented functions.

Accounting rules:

- `local_files` is authoritative for playlists; a ready item has a local file
  row whose path exists.  Missing items keep the frozen path row and are
  repaired on the next sync; tombstones never have a local file row and are
  never downloaded/adopted/playlisted.
- Publish sequence: stage & base tag -> choose destination (adopting same-video
  tagged files, suffixing collisions, never overwriting a different/unknown
  file) -> if reusing existing file skip content tagging, otherwise optional
  Essentia CPU tagging of the staged Opus + re-validation -> write
  `publish_journal` -> no-clobber hardlink into library -> `record_ready`
  (ready + local file + delete journal, atomic) -> log/notify.  Essentia
  failures raise `EssentiaTaggingError` before the journal; `_execute_planned`
  records a retryable failure (see `essentia.py` above).
  Startup recovery finalizes a journaled destination whose embedded
  `youtube_id` matches; otherwise removes the journal and lets planning repair.
- A track outcome is saved/recovered only after `record_ready` commits.
- `spoticheck`: durably coalesce a sync request per root (request_sync) before
  clearing its entries; clear by identity using fresh snapshots and validated
  API success; run the worker under per-root locks.  `--forcesync` coalesces
  with queued triggers to at most one execution; sync already running for a
  root is not duplicated (worker lock is non-blocking; requests arriving during
  a run are consumed at the end; otherwise remain pending for the next run).
- `del`: validate mapping/root/path/video id first; write a pending delete
  work intent; remove exactly the corresponding Navidrome entry by identity
  from a fresh snapshot (descending/fresh index; never `index 0` repeatedly);
  only after API acknowledgement mark the server-removed stage, quarantine the
  file atomically, record the tombstone; API failure leaves file/tombstone
  untouched; missing/unsafe local file is a failure and is not silently
  mis-deleted; local quarantine failure after API ack tombstones immediately
  and leaves pending cleanup for retry.  Never mutate in read-only.
- Playlists: regenerate every active playlist/album source from its stored
  snapshot after reconciliation/downloads (even when zero new tracks), and
  after control tombstones/moves.  Omit unavailable/missing/tombstoned/not yet
  downloaded; include ready local files in order; `#EXTM3U`,
  `#PLAYLIST:<title>`, blank, `#EXTINF:<int seconds>,<artists> - <title>`,
  `../<relative POSIX path>`, blank; duration/artist/title from tags else
  filename.  Read-only: compute & report would-write/diff, no mkdir/write.
- Logs: per-root sync pass rotates current.log -> last.log and creates a fresh
  `# Session started YYYY-MM-DD HH:MM:SS` current.log; saved lines
  `<artists> – <title> [<album>]  <video_id>  → <relative_path>`.  Read-only
  leaves both untouched.  Structured run JSON under `.ytm-sync/runs/` in
  read-write; stdout in read-only (`--json` optional).
- Console logging (`console.py`): the CLI configures one timestamped handler
  on the `ytm_sync` logger hierarchy (children propagate; `propagate=False` at
  the root so embedding/pytest handlers are not polluted). Default level is
  `info`: operational milestones from sync/controls/publish/maintenance/
  requeue/inventory/state (`logger.info`; cold-copy read fallback, bootstrap
  path, mirror path, etc.) and the existing `progress` callback
  (routed through `console_progress`); `-v/--verbose` selects `debug`
  (cold-mirror temp paths/local backup steps/copy progress, candidate lists,
  batch membership, encode sizes, lock/run-record paths,
  existing adapter debug logs: yt-dlp inspection/download, rsgain commands,
  MusicBrainz/artwork lookups, Navidrome endpoints/parameter names, ntfy
  accept status);
  `-q/--quiet` selects `warning`; `YTM_SYNC_LOG_LEVEL`
  (`debug|info|warning|error|off`, aliases quiet/verbose/silent) supplies the
  default and CLI flags override it. `--verbose`+`--quiet` is a config error.
  `sync`/`control`/`requeue` logs go to stdout alongside summaries so
  existing success output and stderr expectations are unchanged; `inventory`
  logs to stderr so its text/`--json` stdout is pure report. Console logging
  creates no files and is emitted in read-only mode too; error messages use
  `settings.redact`, and credentials/cookies are never logged. Requeue and
  inventory services use their own loggers (`ytm_sync.requeue`,
  `ytm_sync.inventory`); tests without the CLI are unaffected for info/debug.
- Maintenance: all rsgain-supported audio under the root is discovered
  (skipping `.ytm-sync`, `playlists`, hidden dirs and symlinks) and planned
  against the `replaygain_files` ledger.  `maintenance.py` owns:
  - `discover_audio_files(root)` — complete walk (legacy/full helper).
  - `discover_audio_files_indexed(root, previous, *, now, force_full=False,
    discovery="fast", force_dirs=(), extensions=...)` — directory-mtime index.
    `fast`: unchanged directories reuse cached file facts (zero per-file
    stats); `safe`: cached listings but every known audio file is statted;
    `full` uses `discover_audio_files` and no index.  Index entries hold the
    directory `mtime_ns`, child rel paths and immediate audio file
    `(rel, size, mtime)` tuples; `last_verified_at` drives the audit interval
    (`YTM_SYNC_REPLAYGAIN_AUDIT_HOURS`, default 24, 0 disables).  Invalid,
    corrupt, extension-mismatched or missing indexes fall back to a full
    scan.  Hint paths force their ancestor directories open regardless of
    mtime.  Serialized index lives in state `meta` key
    `replaygain_directory_index` (no schema bump).
  - `plan_replaygain(files, ledger)` — pure classification into new, changed
    (different size/mtime or previous failure), up-to-date and stale rows.
  - `run_replaygain_maintenance(...)` — incremental (default): new/baseline
    files via `rsgain custom ... -S` (`skip_existing=True`); changed/failed
    via custom without `-S`; batches follow `YTM_SYNC_REPLAYGAIN_BATCH_SIZE`;
    batch failure retries per file; ledger rows use post-scan facts (pruning
    missing files); failures stay `failed` for retry and mark maintenance
    failed (exit 11); no candidates => no rsgain call, status `ok`.  `full`:
    `rsgain.run(root)` (`-S`); `full-force`: `rsgain.run(root,
    skip_existing=False)` (no `-S`, rewrites all tags); both use full
    discovery, then record all discovered files `ok` with post-run facts,
    prune stale rows and refresh the index; failure leaves the ledger
    unchanged for retry.  `off` => `disabled`, full-walk totals, no calls, no
    ledger/index writes.  Write-mode index persistence: post-RG facts for
    candidates/all files are applied to the index; full scans refresh
    `last_verified_at`; `safe` refreshes it on every write pass; stale index
    is cleared when `discovery=full` runs.  Read-only never calls rsgain or
    writes ledger/index/meta: reports `would_run` with counts when candidates
    exist (or any audio in full/full-force), otherwise `ok`; planned write
    recorded for `would_run`.  `MaintenanceResult` carries
    `replaygain_discovery`, `replaygain_dirs_scanned`,
    `replaygain_dirs_cached`, `replaygain_files_statted` in addition to the
    ledger counts.  Per-root failures isolated; state integrity check;
    reconcile.  Exit codes in `exit_codes.py`.
- Sync passes relative paths of `saved`/`recovered` outcomes as
  `hint_paths` to ReplayGain maintenance, so downloads are scanned immediately
  even when directory mtimes lag on a network mount.
  Writable passes rotate/write `current.log`/`last.log` in the root, so the
  root directory mtime changes every pass and `fast` always rescans the root
  directory; unchanged audio subdirectories stay cached.

## Testing expectations

- No live YouTube/MusicBrainz/Navidrome/ntfy/rsgain in unit/integration tests.
  Real adapters are exercised with fake sessions/subprocess runners/local HTTP
  servers.  Optional `@pytest.mark.live` smoke tests are skipped unless
  `YTM_RUN_LIVE=1` (never commit credentials; use env vars).
- Every owner writes focused table-driven tests for their modules.  QA owns
  cross-cutting read-only acceptance, end-to-end fake sync/control and
  adversarial checks; owners fix issues found in their scope.
- Run tests with `.venv/Scripts/python.exe -m pytest` (Windows) or
  `.venv/bin/python -m pytest` (Linux/Docker).
