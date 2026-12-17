# ytm-sync

Reliable YouTube Music → self-hosted music library synchronizer (rewrite of
`custom-ytm-sync`).

`ytm-sync` downloads configured YouTube Music tracks/playlists/albums into one
or more library roots, writes tagged Opus files with artwork, exports M3U8
playlists in source order, applies ReplayGain incrementally to new/changed
files, validates state after each pass, and handles Navidrome `spoticheck` /
`del` control playlists. It is designed to run unattended from cron and to be
safely repeatable.

The behavioural contract is [`REWRITE_REQUIREMENTS.md`](REWRITE_REQUIREMENTS.md);
the working architecture and module contracts are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

> **Rewrite status:** this branch implements the full modular rewrite
> (state store, read-only mode, atomic publishing, playlists, MusicBrainz
> metadata policy, incremental ReplayGain, Navidrome controls, migration/audit,
> tests and deployment). The legacy `py/` scripts are removed. Live flat inspection,
> one-track yt-dlp download/encode/tag/artwork, MusicBrainz + Cover Art Archive
> enrichment, transient retry, and read-only control were exercised against
> the supplied test playlist and a real Navidrome (GET-only) in temporary
> roots. Real rsgain was exercised inside the built Docker image against a
> temporary root (not production data); live Navidrome mutations were not run.
> See [Verification and limits](#verification-and-limits).

## Read-only safety switch (test against a real library first)

Two equivalent switches disable **all** file creation, modification and
deletion:

```bash
# environment / .env
YTM_SYNC_READ_ONLY=1

# or per invocation (before or after the subcommand)
ytm-sync --read-only sync
ytm-sync sync --read-only
ytm-sync --read-only control
```

`ytm-sync inventory` is **always** read-only, even without the switch.

In read-only mode nothing is written anywhere: not the state database or its
`-wal`/`-shm` sidecars, not `.ytm-sync/`, lock files, staging/work directories,
downloaded audio, thumbnails, logs, playlists, backups, tags/artwork, ReplayGain
changes or quarantine/trash. External mutations are suppressed as well: no
yt-dlp download, no ffmpeg, no `rsgain`, no ntfy POST and no Navidrome
`updatePlaylist` call. Only reads are performed.

What read-only sync still does, so the run is a real test of the new planner:

- Opens an existing new-format state DB as an in-memory snapshot (fail-closed if
  a non-empty WAL is present; an older-schema snapshot is upgraded in memory
  only), or simulates legacy `downloaded.txt` migration in memory.
- Runs recovery checks, filesystem validation, adoption of untracked tagged
  audio and reconciliation against the read-only in-memory state.
- Reads `urls.txt`, refreshes sources with flat yt-dlp inspection, plans new /
  repair / retry / recheck downloads, and reports archived, missing,
  unavailable, tombstoned and waiting entries separately.
- Computes playlist M3U8 contents and diffs against what is on disk, without
  writing. Plans ReplayGain against the in-memory ledger: reports `would_run`
  with new/changed/up-to-date counts when files need scanning, or `ok` when
  everything is already tracked; never invokes rsgain or writes ledger rows.
- Leaves `current.log`/`last.log` untouched and prints would-be log lines.
- Validates read-only `del` targets and reports `would_delete` / failures;
  reports `would_clear` for a non-empty `spoticheck`. It never changes Navidrome.

Safety is layered:

1. Services branch on `read_only` and only plan; `WriteGate(read_only=True)`
   raises `ReadOnlyViolation` on any attempted mutation.
2. The CLI installs a Python audit hook (`ReadOnlyAuditGuard`) for read-only
   sync/control/requeue and always for inventory. It blocks write-mode
   `open`/`os.open`, mkdir/remove/rename/replace/link/symlink/chmod/utime/
   truncate calls, and `subprocess.Popen`. `ytm_sync` disables bytecode writing
   for its submodules (`sys.dont_write_bytecode`); CPython may still cache the
   package `__init__` bytecode on the very first import in a writable install
   location. Run with `python -B -m ytm_sync`, or set
   `PYTHONDONTWRITEBYTECODE=1` (the Docker image does), for zero `.pyc` files
   anywhere. None of this touches the music library.
3. yt-dlp receives cookies as an in-memory stream in read-only mode (yt-dlp
   otherwise rewrites the cookie file on close) and `cachedir=False`.
4. Tests snapshot the tree (paths, file hashes, sizes, mtime_ns, dirs) and the
   SQLite sidecar bytes before/after read-only runs.

The audit hook covers the Python process and subprocess launches. Reading a
file can still update filesystem `atime` at the OS level; no content, metadata
or directory entry is changed by ytm-sync.

### Recommended first run on the real library

Use a copy of `.env` pointing at the real mounts (and real `NAVI_PATH_MAP`):

```bash
# 1. Local-only audit: old planner vs new state, migration preview, no network.
ytm-sync inventory --json > inventory.json
ytm-sync inventory

# 2. Full dry run: flat-lists playlists, plans downloads/playlists, skips every write.
ytm-sync --read-only sync

# 3. Navidrome dry run: GET-only; validates del targets / spoticheck triggers,
#    runs the read-only sync plan when a trigger or --forcesync is present.
ytm-sync --read-only control
ytm-sync --read-only control --forcesync
```

Compare the inventory with previous `current.log`/`last.log` and the old
`downloaded.txt`. When satisfied, run one writable pass on the real library
(ideally with a backup): the legacy archive is imported into
the state database (`<root>/.ytm-sync/state.sqlite3`, or the relocated
`YTM_SYNC_STATE_DIR` location described below) automatically and
`downloaded.txt` is left untouched on disk.

## Install

Python 3.12 is required. Runtime tools: `ffmpeg`, `rsgain`, and (recommended for
yt-dlp EJS challenges) `deno`. The Docker image includes all of them.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ytm-sync --version
```

Copy [`.env.example`](.env.example) to `.env` and fill in real values. Real
environment variables override `.env`. Never commit `.env` or credentials.

Docker:

```bash
docker compose build ytm-sync
docker compose run --rm ytm-sync sync       # downloader / maintenance pass
docker compose run --rm ytm-sync control    # Navidrome spoticheck/del job
```

There is **one** [`docker-compose.yml`](docker-compose.yml) for both the
`bgutil-provider` and a single `ytm-sync` worker service. Both scheduled jobs
use the same image, env, volumes and network; only the command differs
(`sync` or `control`), so there are no per-job Compose overlays to keep in
sync. The long-running provider can be started once with
`docker compose up -d bgutil-provider` (or is started on demand as a
dependency of `run`). The worker runs as UID/GID `1000:1000`, mounts
`./src`/`.env` and the music libraries, and uses the shared external
`caddy_network`. See the Compose file for the host mount paths.

The worker also mounts the named volume **`ytm-sync-state`** at
`/var/lib/ytm-sync` and sets `YTM_SYNC_STATE_DIR=/var/lib/ytm-sync`: each
root's SQLite state and job locks live on that local Docker volume, **not** on
the music bind mounts. This avoids `database is locked` failures caused by
SQLite WAL on SMB/NFS/mergerfs/FUSE-backed storage. Logs, run records,
playlists, staging and trash remain under the library roots.

For host cron, [`forcron.sh`](forcron.sh) takes the job name as its argument:

```cron
# example crontab entries; adjust paths/schedules to taste
15 * * * * /home/debian/mele_config/containers/custom-ytm-sync/forcron.sh sync
*/5 * * * * /home/debian/mele_config/containers/custom-ytm-sync/forcron.sh control
```

### State database location and `database is locked`

By default (bare-metal runs) a root keeps its state at
`<root>/.ytm-sync/state.sqlite3` and advisory locks at
`<root>/.ytm-sync/locks/`. Set `YTM_SYNC_STATE_DIR` to a directory on a local
filesystem to relocate both:

```text
<state_dir>/<root-key>/state.sqlite3
<state_dir>/<root-key>/locks/{job,control}.lock
```

`<root-key>` is the first 16 hex characters of the SHA-256 of the root's
resolved, case-normalized absolute path. The Docker image defaults
`YTM_SYNC_STATE_DIR` to `/var/lib/ytm-sync`, the Compose file mounts the
`ytm-sync-state` named volume there, and the directory is pre-created owned by
the worker UID. `sync`, `control`, `inventory` and `requeue` all honour
`YTM_SYNC_STATE_DIR`; use the same value (or the same Compose stack) for every
command so they see the same database and locks. Library roots, logs, run
records, playlists, staging and trash stay in the library. Read-only commands
never create the state directory or database.

**If a writable run fails with** `StateError: cannot initialise state
database ... database is locked` (the message now names the step, e.g.
`while trying to enable WAL journal mode`, and includes this hint):

1. **Another process holds the database.** Make sure no other `ytm-sync sync`,
   `control` or `requeue` is running (`docker ps`, `ps aux | grep ytm-sync`).
   Overlapping runs are normally excluded by the root job lock, but a stale
   lock from a live process on an unreliable filesystem or an external SQLite
   client can still hold the DB.
2. **The filesystem does not support SQLite WAL/locking.** This is common when
   the state DB sits on SMB/NFS, mergerfs/FUSE, or some bind/overlay mounts.
   Move state and locks to a local disk:
   - **Docker/Compose:** pull this version, rebuild (`docker compose build
     ytm-sync`) and run via Compose. The new `ytm-sync-state` named volume and
     `YTM_SYNC_STATE_DIR=/var/lib/ytm-sync` are applied automatically.
   - **Bare metal:** `YTM_SYNC_STATE_DIR=/var/lib/ytm-sync` (a writable local
     directory owned by the run user).
   Then retry the writable run.
3. A failed first attempt may have left an empty/locked
   `<root>/.ytm-sync/state.sqlite3` and `locks/` on the library mount. Once no
   `ytm-sync` process is running and the relocated state is in use, those old
   root-local files are ignored and can be removed manually; they contain no
   history because initialisation failed.

The rewrite's first live attempt hit exactly this error on `/music` and
`/emma_music`; the Compose named-state-volume setup above is the fix. If you
already have a **working** root-local state database from an earlier run and
switch to a relocated state directory, stop all jobs and move/copy each
`<root>/.ytm-sync/state.sqlite3` (idle, no non-empty `-wal`) to
`<state_dir>/<root-key>/state.sqlite3` before the next run; otherwise the
relocated location starts as new state and re-imports legacy `downloaded.txt`
only (losing tombstones/failure history). Root keys can be printed with
`docker compose run --rm --entrypoint python ytm-sync -c "from ytm_sync.state_paths import root_key; print(root_key('/music'))"`.

### Backup, restore, and moving the library

The library files and the SQLite state are **two separate things** and both
matter:

- **Library roots** (`/mnt/omv/storage/music/audio/org/` → `/music`,
  `/mnt/omv/storage/users/emma/music/` → `/emma_music`): audio, cover images,
  `playlists/`, `current.log`/`last.log`, `urls.txt`, legacy `downloaded.txt`,
  `.ytm-sync/runs/` run records, staging (idle) and `.ytm-sync/trash/`
  quarantined deletion files.
- **State databases** (Docker: the project-scoped named volume
  `…_ytm-sync-state`, mounted at `/var/lib/ytm-sync`):
  `<root-key>/state.sqlite3` per root plus empty advisory `locks/`. For this
  deployment the container roots are `/music` and `/emma_music`, so the keys
  are `d47414a78375815e` and `693bfd5042f6c27f`:
  `/var/lib/ytm-sync/d47414a78375815e/state.sqlite3` and
  `/var/lib/ytm-sync/693bfd5042f6c27f/state.sqlite3`.

Why back up the DBs too: a fresh DB only re-imports legacy `downloaded.txt`
and reconciles/adopts tagged files. It loses `del` tombstones (deleted tracks
still in a subscribed playlist could be downloaded again), `requeue` intent,
unavailable/retry/local-failure history, pending control cleanup/triggers,
source snapshots, and the ReplayGain ledger/directory index (causing a fresh
baseline scan). The library backup restores the audio; the state volume
restores what ytm-sync knows about it. Back up `.env` (credentials) separately
and securely; it is not in the state volume.

#### Quiesce first

`StateStore.close()` checkpoints the WAL after every successful/clean command,
so an idle `state.sqlite3` is complete. Before copying, ensure **no**
`ytm-sync sync`, `control`, `requeue` or backup/restore helper is running:
temporarily disable cron (`forcron.sh`) or run between schedules; check
`docker ps` and `docker volume ls`. Do not tar the volume while a job is
writing. The empty `locks/*.lock` files may be included; they are advisory and
harmless after restore.

#### Back up (Docker/Compose)

Set `BACKUP_DIR` to a host directory you want the archive in (created below),
then run from the Compose directory:

```bash
export BACKUP_DIR=/mnt/omv/storage/backups
sudo mkdir -p "$BACKUP_DIR"

# 1) State databases + locks: tar the named volume via the worker image/Compose
#    (--no-deps skips bgutil; -u 0:0 lets root read the volume and write the
#    archive; the archive entries keep UID 1000 ownership).
docker compose run --rm --no-deps -u 0:0 --entrypoint sh \
  -v "$BACKUP_DIR:/backup" ytm-sync \
  -c 'tar -C /var/lib/ytm-sync -czf /backup/ytm-sync-state-$(date +%Y%m%d-%H%M%S).tar.gz .'

# 2) Library roots (includes hidden .ytm-sync/runs, trash, playlists, logs).
#    rsync -aH is fine on local ext4/XFS; avoid -A/-X on SMB/NFS/FUSE mounts.
sudo rsync -aH /mnt/omv/storage/music/audio/org/ \
  "$BACKUP_DIR/library-music/"
sudo rsync -aH /mnt/omv/storage/users/emma/music/ \
  "$BACKUP_DIR/library-emma_music/"

# 3) Configuration/secrets (store securely; not in the state archive)
cp docker-compose.yml "$BACKUP_DIR/"
sudo cp .env "$BACKUP_DIR/env.backup"   # contains Navidrome/ntfy credentials
```

The state archive is typically tiny (tens of KB to a few MB). To inspect it:
`tar -tzf "$BACKUP_DIR"/ytm-sync-state-*.tar.gz`.

For **bare-metal** runs:

- Without `YTM_SYNC_STATE_DIR`, each DB is `<root>/.ytm-sync/state.sqlite3`
  inside the library; copying the root tree with `rsync -a`/`tar` backs up both
  library and state together.
- With `YTM_SYNC_STATE_DIR`, also copy `<state_dir>/` (the per-root `<key>/`
  directories); the library roots alone will not contain the DBs.

#### Restore (Docker/Compose)

Restore **both** the library roots and the state volume from the same backup
point. Stop cron/no worker containers first.

```bash
export BACKUP_DIR=/mnt/omv/storage/backups
ARCHIVE="$BACKUP_DIR/ytm-sync-state-YYYYMMDD-HHMMSS.tar.gz"   # pick your file
ARCHIVE_NAME="$(basename "$ARCHIVE")"

# 1) Restore library files with rsync/tar to the host paths mounted into
#    /music and /emma_music (preserve relative layout; keep hidden .ytm-sync).

# 2) Restore the state volume. The worker volume is created/mounted
#    automatically by compose run; clear it first so no stale root DB survives.
docker compose run --rm --no-deps -u 0:0 --entrypoint sh \
  -v "$BACKUP_DIR:/backup:ro" ytm-sync \
  -c "find /var/lib/ytm-sync -mindepth 1 -maxdepth 1 -exec rm -rf {} + && tar -C /var/lib/ytm-sync -xzf /backup/$ARCHIVE_NAME"

# 3) Verify read-only before any writable run (inventory is always read-only;
#    sync --read-only plans against the restored DB and never writes).
docker compose run --rm ytm-sync inventory
docker compose run --rm ytm-sync --read-only sync
```

`inventory` should report `state: existing state database (in-memory
snapshot)` and the restored item counts; a read-only sync shows existing
tracks as already present/up to date. Then re-enable cron. If the volume had
never been created, `compose run` creates it (owned by UID 1000 from the image
directory) before the root restore step.

#### Moving the library

The database key is derived from the **container root path** (`/music`,
`/emma_music`), not from the host directory behind it.

- **Host storage moves, container targets stay `/music` and `/emma_music`:**
  back up as above, move the files on the host, update the host side of the
  bind mounts in `docker-compose.yml` (and any path mapping that changed), and
  restore the state volume. **No rekeying is needed** — DB paths are
  library-relative and match.
- **Container mount targets or `OUTPUT_DIRS` change** (e.g. `/music` →
  `/srv/music`): the key changes. Compute the new keys inside the image:
  ```bash
  docker compose run --rm --no-deps --entrypoint python ytm-sync -c \
    "from ytm_sync.state_paths import root_key; print(root_key('/srv/music'))"
  ```
  After restoring the state archive, rename each key directory inside the
  volume (or extract the archive under the new key):
  ```bash
  docker compose run --rm --no-deps -u 0:0 --entrypoint sh ytm-sync -c \
    'mv /var/lib/ytm-sync/<old-key> /var/lib/ytm-sync/<new-key>'
  ```
  Update `OUTPUT_DIRS`, the Compose bind targets, and `NAVI_PATH_MAP` (the
  remote paths Navidrome reports must still map to the new local roots). Also
  re-check `urls.txt`/playlists; playlists use library-relative `../` paths, so
  the internal layout should stay the same. Verify with `inventory` and
  `--read-only sync` as above.
- **Bare metal without `YTM_SYNC_STATE_DIR`:** the DB moves with the root; no
  rekey. With `YTM_SYNC_STATE_DIR`, move `<state_dir>/<old-key>` to
  `<state_dir>/<new-key>` if the absolute root path changes.
- If you only want to *test* a moved library without touching the original
  state, use a fresh `YTM_SYNC_STATE_DIR`/volume and run `inventory` or
  `--read-only sync` first; a fresh DB only reads/reports, no writes in
  read-only mode.

This backup/restore/rekey flow was exercised in the built image: volume tar →
restore into a fresh named volume → read-only sync found the restored ledger
at the same container path; mounting the copied root at a new container path
changed the key (state not found); renaming `<old-key>` → `<new-key>` in the
volume made the read-only run find it again (`ReplayGain up to date`).

## Commands

| Command | Purpose |
| --- | --- |
| `ytm-sync sync` | Downloader/maintenance pass for every configured root in order. |
| `ytm-sync control [--forcesync]` | Navidrome control job: `del` deletions and `spoticheck` sync triggers; `--forcesync` runs the downloader immediately (coalesces with a trigger into one pass). |
| `ytm-sync inventory [--json]` (alias `audit`) | Always read-only local inventory, migration preview and old-vs-new planner comparison. No network. |
| `ytm-sync requeue VIDEO_ID...` | Explicitly clear tombstone / unavailable / legacy / failure state (cancels pending delete cleanup) so a later sync downloads it again. Refuses ready/missing and read-only mode. |

Global options (before or after the subcommand): `--read-only`, `--root DIR`
(repeatable; replaces `OUTPUT_DIRS`), `--help`, `--version`.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `10` | Partial per-track/source failure (transient/local failure, source listing failure, outstanding retry/local failure, unreadable `urls.txt`, control deletion/clear failure unless another code applies). |
| `11` | Maintenance failure (ReplayGain or state integrity). |
| `12` | Fatal configuration / usage error. |
| `13` | Root failure (missing/non-directory/corrupt root) or inventory root error. |
| `14` | Navidrome control work failed (deletion validation/API/quarantine/playlist update, trigger not handled). |
| `15` | A write was refused because read-only mode was active (e.g. `requeue --read-only`, or the audit guard caught an attempted mutation). |

Permanent `UNAVAILABLE` tracks are recorded, reported and skipped without making
the run "partial"; retryable/local failures and outstanding failed states do
make it partial so cron monitoring can alert. A failed root does not prevent
later roots from being processed. A failed ntfy notification or failed
ReplayGain/notification never aborts downloads; notification failures are
reported without changing the track outcome.

## Configuration

Canonical names are listed in [`.env.example`](.env.example). Legacy names are
preserved: `OUTPUT_DIRS`, `MUSICBRAINZ_CONTACT`, `YTDL_NO_MUSICBRAINZ`,
`YTDL_COOKIES`, `YTDL_PO_TOKEN`, `YTDL_BGUTIL_URL`, `NTFY_url` (also
`NTFY_URL`), `NTFY_USER`, `NTFY_PASSWORD`, `NAVI_URL`, `NAVI_USER`, `NAVI_PASS`,
`SALT`, `SUB_VER`, `SUB_C`.

Key settings:

- `OUTPUT_DIRS`: ordered whitespace-separated library roots. Each root owns
  its state DB and locks (under `<root>/.ytm-sync/` by default, or relocated by
  `YTM_SYNC_STATE_DIR`), logs (`current.log`, `last.log`), playlists
  (`playlists/`), optional `urls.txt`, staging/work, trash and run records.
- `YTM_SYNC_STATE_DIR`: optional local directory to hold per-root
  `state.sqlite3` and advisory locks instead of `<root>/.ytm-sync/`; see
  [State database location and `database is locked`](#state-database-location-and-database-is-locked).
  Compose sets it to `/var/lib/ytm-sync` on the `ytm-sync-state` named volume.
- `urls.txt` per root: one URL per line; blank lines and lines starting with `#`
  are ignored. A root without `urls.txt` skips downloads but still runs
  reconciliation, playlist regeneration, ReplayGain and integrity checks.
  Removing a URL unsubscribes matching `urls.txt` sources (tombstones persist;
  re-adding a URL does not silently clear a tombstone — use `requeue`).
- `YTDL_NO_MUSICBRAINZ=1` disables optional MusicBrainz enrichment.
  `MUSICBRAINZ_CONTACT` is sent in the client User-Agent. Enrichment failures or
  no match never prevent saving.
- `YTDL_COOKIES`: optional Netscape cookie file. `YTDL_PO_TOKEN`: optional manual
  mweb GVS PO token. `YTDL_BGUTIL_URL`: bgutil provider URL (default
  `http://bgutil-provider:4416`; set empty to disable).
- `NAVI_PATH_MAP`: `REMOTE_PREFIX=LOCAL_ROOT` mappings separated by `;` or
  newlines, e.g. `/music/org/=/music/;/music/emma/=/emma_music/`. Local roots
  must be configured `OUTPUT_DIRS`. The longest remote prefix wins, so
  `/music/org` is not confused with an identity `/music` root. If no mapping
  matches and the reported path is already under a POSIX configured root, an
  identity mapping is used.
- Tuning: retry attempts/backoff/jitter, `YTM_SYNC_UNAVAILABLE_RECHECK_DAYS`
  (0 = never auto-retry unavailable; e.g. 30 rechecks monthly), MusicBrainz
  threshold/rate/timeout, yt-dlp socket timeout, HTTP timeout, ffmpeg/rsgain
  binaries and timeouts. Invalid values are fatal configuration errors.
- ReplayGain: `YTM_SYNC_REPLAYGAIN_MODE` is `incremental` (default), `full`,
  `full-force`, or `off`; `YTM_SYNC_REPLAYGAIN_BATCH_SIZE` (default 50) caps
  files per rsgain invocation. `YTM_SYNC_REPLAYGAIN_DISCOVERY` is `fast`
  (default), `safe`, or `full`; `YTM_SYNC_REPLAYGAIN_AUDIT_HOURS` (default 24,
  `0` = no periodic audit) controls how quickly `fast` notices in-place edits
  of existing files. `ytm-sync sync --full-replaygain` forces a one-off
  whole-root check with `-S`; `ytm-sync sync --force-replaygain` forces a
  one-off whole-root rewrite without `-S`. See
  [Incremental ReplayGain](#incremental-replaygain).

Secrets are never placed in `repr(settings)` or structured run records. Log and
error strings pass through redaction for password/salt/token values (at least 4
characters long; shorter values are never injected into messages but are not
substring-redacted to avoid mangling ordinary words).

## What a sync pass does

For each configured root, under an exclusive advisory root lock
(`<state-dir>/<root-key>/locks/job.lock`, or `.ytm-sync/locks/job.lock` in the
default self-contained layout; non-blocking so overlapping runs never duplicate
work):

1. **Open state** and import legacy `downloaded.txt` once if not yet imported.
2. **Start the session log**: `current.log` → `last.log`, fresh timestamped
   `current.log`.
3. **Recover journals**: a file published just before a crash is finalized only
   if it is a regular non-symlink file whose embedded `youtube_id` matches the
   journal. Foreign/unreadable files are never claimed or overwritten.
   Tombstoned videos are never resurrected. Interrupted staging is discarded.
4. **Reconcile/adopt**: tracked files are stat-validated; READY files that
   vanished become `missing` (local row and frozen path retained) and are
   repaired on the next download pass. Untracked audio carrying an embedded
   YouTube ID is adopted (or relocated if moved), except tombstoned IDs. Files
   with no discoverable YouTube ID are left alone and never matched by
   title/filename. Already-valid files are not retagged.
5. **Refresh sources**: `urls.txt` entries are inspected in flat mode first
   (title, ID, ordered video IDs). New snapshots replace old ones atomically on
   success; failures keep the previous snapshot and are reported. Removed URLs
   deactivate their sources.
6. **Plan**: already-archived, unavailable, tombstoned, legacy-bare and
   waiting-retry entries are skipped *before* full resolution/download. Missing
   files are repaired; due retryable failures are retried; due unavailable
   rechecks are rechecked; new entries are planned. Flat-reported permanent
   availability is recorded without a download. A video appearing in multiple
   sources is downloaded once per pass.
7. **Process tracks independently** (new/repair/retry/recheck): yt-dlp resolves
   and downloads `bestaudio/best` in a single pass into
   `.ytm-sync/work/<run>/<video>/` (thumbnail + info JSON live only there);
   optional MusicBrainz enrichment; ffmpeg encodes a high-quality Opus;
   artwork is fetched (Cover Art Archive for a confident release, else the
   YouTube thumbnail center-cropped square JPEG); all metadata/artwork are
   embedded and validated in staging; a write-ahead journal is recorded; the
   file is atomically published without overwriting another/unknown file; only
   then is `ready` + the authoritative path committed in one transaction.
   Transient errors get bounded per-run attempts with exponential backoff and
   jitter; persistent failure records `retryable_failure` + `next_retry_at` and
   attempt count. Local errors (disk/tag/encode/publish) record `local_failure`
   and are not sent through YouTube retry logic. Permanent errors record
   `unavailable` with a reason and are not retried every run.
8. **Regenerate playlists** for every active playlist/album source from its
   stored snapshot, including when zero new tracks were downloaded. Order is
   preserved; only ready files that physically exist are included; unavailable,
   missing, tombstoned, failed and not-yet-downloaded entries are omitted.
   M3U8 paths are relative to `playlists/` (`../Artist/Album/...`), with
   `#EXTINF` duration/display text read from tags where possible.
9. **Maintenance**: incremental ReplayGain for new/changed audio files (see
   below; a full-root `rsgain easy -p no_album -S <root>` sweep remains
   available); SQLite integrity and foreign-key checks; post-download existence
   validation. Failures are reported per root and do not stop later roots.
10. **Notify**: if new tracks were saved, POST an ntfy digest titled
    `Downloaded N song(s)` listing up to five numbered tracks followed by
    `and N more` when needed. No summary is sent when nothing new was saved.
    Notification failure is logged/reported and never aborts the pass.
11. **Structured run record** at `.ytm-sync/runs/<run-id>.json` with per-track
    outcomes, sources, maintenance, playlists, writes, notifications and counts
    (skipped / unavailable / tombstoned / failed are distinct). A failed root or
    unhandled exception attempts one ntfy error notification and continues with
    later roots.

### Incremental ReplayGain

ReplayGain is not re-applied to the whole library every pass. Each root keeps a
ledger (`replaygain_files` in its state DB) of every rsgain-supported audio file
under the root — not only files managed by ytm-sync — with the file's size,
mtime (ns) and scan status **after** the last ReplayGain pass. On every sync:

- Audio files under the root are discovered using the directory index (see
  below); unchanged files are neither opened nor decoded. Files in `.ytm-sync`,
  `playlists`, hidden directories and symlinks are ignored.
- A file whose ledger row is `ok` and whose `(size_bytes, mtime_ns)` still match
  is skipped without invoking rsgain.
- A file not in the ledger (new download from this pass, a newly adopted or
  moved file, or a file placed in the library by another tool) is scanned with
  `rsgain custom -s i -c p -l -18 -q -S -- <files...>`. The flags reproduce the
  legacy `easy -p no_album` preset (standard ReplayGain tags, no album tags,
  -18 LUFS, positive clipping protection). `-S` lets rsgain skip an externally
  added file that already carries compatible ReplayGain tags.
- A file whose fingerprint differs from its ledger row (modified/replaced
  externally, repaired, or re-tagged) is force-rescanned **without** `-S`, so
  stale ReplayGain tags from a previous version of the file cannot make rsgain
  skip it. Previously failed files are retried the same way.
- Ledger rows for files that no longer exist are pruned.
- Files are passed explicitly to rsgain in batches (`YTM_SYNC_REPLAYGAIN_BATCH_SIZE`,
  default 50), so rsgain never walks the whole tree. If a batch fails, ytm-sync
  retries its files individually to isolate a bad file; successful files are
  recorded `ok`, failures are recorded `failed` with the error and retried on
  the next sync (the run exits `11`). A missing/unexecutable rsgain fails fast.
- If every file is up to date, **rsgain is not invoked at all**. The second
  pass after a download only scans the newly downloaded track(s).

#### Discovery: directory-mtime index (`fast` / `safe` / `full`)

Steady-state syncs should not have to walk and stat every file in a large
library. `YTM_SYNC_REPLAYGAIN_DISCOVERY` selects how audio files are found:

| Value | Behaviour |
| --- | --- |
| `fast` (default) | A per-root directory index (`replaygain_directory_index` in state `meta`) caches each directory's `mtime_ns`, immediate child directories and audio file facts. Each sync stats directories; a directory whose mtime is unchanged reuses its cached file fingerprints **without listing or statting its files**. |
| `safe` | Uses the same directory cache to avoid re-reading unchanged directories, but still `stat`s every known audio file each sync. In-place edits of existing files are detected immediately, at the cost of one file stat per audio file. |
| `full` | No index is used or saved; every sync performs the complete directory walk and file stat (the pre-index behavior). Any older index is cleared, so switching back to `fast`/`safe` rebuilds it. |

With `fast`:

- **Adding, removing, moving or renaming** a file changes its directory's
  mtime, so new downloads, files dropped in by other tools, deletions and
  repairs at a new path are detected immediately without waiting for an audit.
  This also covers external tools that rewrite a file by writing a temporary
  file and renaming it over the original (the directory entry changes).
- **Editing an existing file in place** does not change the directory mtime, so
  its changed size/mtime is not noticed until the periodic audit, an explicit
  full / full-force run, or `safe` discovery. The audit runs when
  `now - last_verified_at >= YTM_SYNC_REPLAYGAIN_AUDIT_HOURS` (default **24**
  hours; `0` disables the periodic audit, leaving only explicit full /
  full-force runs to catch in-place edits). A full audit scans every directory
  and stats every audio file, then resets `last_verified_at`.
- **Files published or recovered by the current sync pass are always hinted.**
  The sync passes those relative paths to maintenance, which forces the
  containing directories to be rescanned and their files statted even if the
  directory mtime appears unchanged. A freshly downloaded track is therefore
  scanned in the same pass even on a network mount with lagging directory
  timestamps.
- After rsgain runs, index entries for affected files are rewritten with
  their **post-scan** size/mtime; non-candidates keep their cached facts. The
  next pass is a zero-stat, zero-rsgain steady state until something changes
  or the audit is due.
- A missing, corrupt, truncated or extension-mismatched index is ignored and
  rebuilt with a full scan (never trusted to skip files); the index lives in
  the existing `meta` table, so there is no schema bump beyond v2.

The maintenance summary shows the discovery work in a bracket after
`integrity=...`, e.g.
`[discovery=fast; dirs_scanned=0, dirs_cached=42, files_statted=0]`; the run
JSON carries `replaygain_discovery`, `replaygain_dirs_scanned`,
`replaygain_dirs_cached` and `replaygain_files_statted`. On a large album tree
with nothing changed, `fast` needs one directory stat per directory instead of
statting every track.

Note that a writable sync rotates/writes `current.log`/`last.log` in the
library root, which changes the root directory's mtime. The root directory is
therefore rescanned on every writable `fast` pass (so audio files placed
directly in the root are statted each pass and root-level in-place edits are
caught immediately); artist/album subdirectories remain cached. `discovery=full`
ignores the index entirely; `safe` trades the last per-file stat savings for
immediate in-place-edit detection.

#### ReplayGain modes

| `YTM_SYNC_REPLAYGAIN_MODE` / flag | rsgain invocation | Use |
| --- | --- | --- |
| `incremental` (default) | Explicit files: new/baseline `rsgain custom ... -S -- <files>`; changed/failed `rsgain custom ... -- <files>` (no `-S`) | Normal operation |
| `full` / `sync --full-replaygain` | `rsgain easy -p no_album -S <root>` | Whole-root repair sweep: checks every file; files already carrying ReplayGain are skipped by `-S` |
| `full-force` / `sync --force-replaygain` | `rsgain easy -p no_album <root>` (**no `-S`**) | Force recompute/rewrite ReplayGain tags for every audio file, including already-tagged files |
| `off` | none | Disable ReplayGain; no ledger or index writes |

`full` and `full-force` always perform a full directory discovery and refresh
the index/ledger afterwards. They differ only in `-S`: `full` is the legacy
whole-root check/repair; `full-force` is the explicit "I changed scanner
settings or want to normalize tags written by another tool, rewrite
everything" switch. `--full-replaygain` and `--force-replaygain` are mutually
exclusive and override the configured mode for that one pass.

The first incremental run on a pre-existing library (no ledger yet) treats all
existing audio as candidates and passes them with `-S`: files already carrying
ReplayGain from the old tool are skipped by rsgain (cheap tag check, no audio
re-analysis), while files missing ReplayGain get tagged. That establishes the
baseline once; no full root sweep is needed afterwards. In incremental mode a
changed file is force-rescanned without `-S` automatically when its new
size/mtime is seen.

Read-only runs never invoke rsgain and never update the ledger or directory
index (the in-memory snapshot may be used for planning). They report
`replaygain=would_run` with candidate/new/changed counts when files need
scanning (`full-force` reports `would_run` for any audio, with an
"existing tags rewritten" plan), or `ok` when up to date. If the audit is due,
a read-only `fast` pass performs the full discovery in memory only; it does not
persist a refreshed index or advance `last_verified_at`.

Maintenance summary fields (human summary and run JSON) include
`replaygain_mode`, `replaygain_total_files`, `replaygain_candidates`,
`replaygain_new_files`, `replaygain_changed_files`, `replaygain_processed`,
`replaygain_failed_files`, `replaygain_pruned`, `replaygain_discovery`,
`replaygain_dirs_scanned`, `replaygain_dirs_cached` and
`replaygain_files_statted`.

### Archive and identity model

- Identity is the YouTube video ID.
- State is per root in SQLite (WAL, foreign keys, short transactions, versioned
  schema migrations): `library_items`, `local_files`, `tombstones`, `sources`,
  `source_members`, `pending_control_work`, `publish_journal`, `replaygain_files`.
- `ready` = published + tagged + committed; `missing` = was published, file is
  gone, path is frozen and the next sync repairs it; `unavailable` = permanent
  video failure (with reason; optional periodic recheck); `retryable_failure` =
  transient/external failure with attempt count and `next_retry_at`;
  `local_failure` = needs explicit repair/`requeue`; `tombstoned` = explicit
  deletion intent; `legacy` = bare legacy IDs / invalid legacy paths preserved
  without a path.
- Legacy `downloaded.txt`: `UNAVAILABLE` → `unavailable`; bare IDs → `legacy`
  (valid archived entries, skipped and omitted from playlists); existing path →
  `ready`; missing path → `missing` (new planner repairs instead of silently
  pruning); invalid/unsafe path → `legacy` with a warning. Duplicate-path
  conflicts are reported. The text archive is never rewritten; backups are
  therefore no longer needed for pruning.
- Tombstones are not inferred for files that were already absent before the
  rewrite. They begin empty on migration. Removing and re-adding a source does
  not clear one; `ytm-sync requeue VIDEO_ID` is the explicit clear/resubscribe
  operation (it cancels pending delete cleanup). Ready/missing items are
  refused by requeue.
- Paths are frozen once published. New tracks whose normalized path collides
  with a reserved/occupied path get a deterministic ` (2)`, ` (3)`, … suffix;
  repeating the same video resolves to the same path. A different or untracked
  file is never overwritten.

### Names, tags and metadata

- Output: `<primary artist>/<album>/<all artists> - <title>.opus`, primary
  artist = first credited artist, all artists joined with `, `. Missing values
  use `Unknown Artist`, `Unknown`, `Unknown Title`. Titles remove YouTube-only
  noise (feat./prod./dir. credits, official video/audio/lyric/visualizer
  labels, quality labels, remaster/reissue/anniversary/deluxe/special/limited/
  bonus/explicit/clean/radio-edit/single-version labels), and a leading artist
  prefix matching a credited artist or their comma-joined combination is
  stripped. Components are NFKC-normalized, sanitized of invalid/control
  characters, whitespace/underscore-collapsed, stripped of leading/trailing
  spaces/dots, Windows-reserved names escaped, and UTF-8 byte-bounded with
  suffix room reserved; non-noise parentheses are preserved.
- Tag fields: `title`, `artist` (multi), `album`, `albumartist`, `date`,
  `tracknumber`, `discnumber`, `genre` (multi), `comment` (source URL),
  `description`; `youtube_id`, `youtube_channel_id`, `youtube_playlist_id`,
  `youtube_view_count`, `youtube_like_count`; `mb_recording_id`,
  `mb_release_id`, `mb_artist_ids` (comma-joined), `isrc`, `label`,
  `catalog_number`; artwork as FLAC `metadata_block_picture` (front cover,
  verified real MIME type).
- Metadata precedence is one pure policy: YouTube title/artists are
  authoritative and never overwritten; source album/date are preserved when
  present; MusicBrainz fills missing album/date only from a release selected by
  the deterministic release policy (album alignment, official status, `XW`
  before `US`, release-event ISO countries, earliest date, release id).
  Recording id, ISRC, artist IDs and recording genres come from a confident
  selected recording (title/artist/album similarity + MB relevance, threshold
  default 82, stricter title-only gate when no real artist); release id/label/
  catalog/album/year are applied only when the release is aligned. Genres fall
  back to the selected recording's chosen release group's popular tags only
  when recording genres are absent. Provenance (`youtube`/`musicbrainz`/
  `fallback`/`missing`) is recorded per field.
- Artwork: Cover Art Archive `front-500` when a release id was applied; network
  errors, invalid content type or non-image bytes fall back to the YouTube
  thumbnail. YouTube thumbnails are center-cropped square JPEGs. Artwork
  source is recorded in `local_files.artwork_source`.

## Navidrome control job

`ytm-sync control` authenticates with Subsonic token auth
(`md5(password + salt)` plus `u/t/s/v/c/f=json`), using HTTP timeouts and strict
envelope validation: HTTP 200 with `status != "ok"` is an error, not success.

### `spoticheck`

When `spoticheck` has entries, ytm-sync validates roots, durably records one
coalesced sync request per root, and runs one triggered sync pass. Entries are
only cleared **after** the sync pass completes successfully — removal uses each
entry's actual server identity from a fresh snapshot (song id, with
occurrence-ordinal disambiguation; `playlistEntryId` when a server supplies it),
never "remove index 0" repeatedly. A failed or root-failed sync leaves the
entries in place for the next control run. `--forcesync` with a non-empty
`spoticheck` still produces exactly one sync execution; `--forcesync` alone
queues a request and runs immediately. If another sync/control job holds the
root lock, the worker does not start a duplicate pass; queued requests are
consumed at the end of a completed pass (including requests arriving during
the pass). A control job that is already running is skipped via a separate
`control.lock`.

### `del`

For each entry, in this order:

1. Map the reported path with `NAVI_PATH_MAP`; reject unmapped, traversal,
   symlinked, non-regular or non-audio targets. The local file must exist; a
   missing target is reported as a failure and its playlist entry is left
   untouched.
2. Resolve the YouTube video ID from the embedded tag (preferred) or the state
   path mapping (legacy migration runs first if needed). Unknown IDs fail safe
   without mutating anything.
3. Durably record a pending-delete intent in the root's state.
4. Fetch a fresh `del` snapshot, locate the target by identity/occurrence, and
   call `updatePlaylist` with only that index. Validate HTTP + Subsonic
   envelope. A failed API removal leaves the file and tombstone untouched and
   is retried on the next control run.
5. Only after the API acknowledges removal: durably tombstone the video, then
   atomically move the local file to `<root>/.ytm-sync/trash/` (never
   overwriting; symlinks rejected). If quarantine fails, the tombstone remains
   and the pending cleanup is retried by later control runs; the track is never
   resurrected. A cleanup-stage file that is already gone is reported as
   already missing.
6. Regenerate that root's playlists from stored snapshots so tombstoned tracks
   disappear. Send an ntfy `Deleted Songs` report with the count and deleted
   library-relative paths, noting failures. Notification failure does not
   affect deletion.

Duplicate identical playlist entries are each removed by occurrence; the
physical file is quarantined once. Missing-file and API-failure entries never
shift removals onto the wrong entry. Pending intents are resumed on the next
control run even if they are no longer in `del`.

## Verification and limits

Run the offline suite (no YouTube/MusicBrainz/Navidrome/ntfy/rsgain calls;
local ffmpeg is used for real Opus fixtures where available):

```bash
.venv/Scripts/python.exe -m pytest          # Windows
.venv/bin/python -m pytest                  # Linux/macOS
```

The suite covers pure naming/metadata/release policy/failure/state-machine
behaviour, the SQLite state store and constraints, filesystem guard/audit hook,
atomic publish/collision/recovery, yt-dlp option/parse/error/cookie-read-only
handling, Subsonic envelope/auth/identity removal, ntfy/rsgain, legacy
migration, playlist output/diffs, inventory, read-only tree immutability, and
fake end-to-end sync/control scenarios, incremental ReplayGain planning/ledger
behavior, and the single-Compose-file deployment layout.

Verified live on the development host against the supplied unlisted test
playlist, real YouTube/yt-dlp, real MusicBrainz/Cover Art Archive and a real
Navidrome (guest, GET-only):

- read-only flat inspection of the supplied playlist (8 entries, Unicode
  titles) → planned `would_download` entries, header-only playlist would-write,
  tree byte/mtime-identical before/after;
- read-only `control` against real Navidrome → exit 0, no file changes, no
  playlist mutation;
- inventory on a legacy-shaped library → old-vs-new plan, no writes;
- writable one-track sync (in a temporary root, not the real library):
  yt-dlp resolved/downloaded `bestaudio` in one pass, ffmpeg encoded Opus
  (96 s, ~3.4 MB), the YouTube thumbnail was center-cropped and embedded as
  JPEG, tags read back through mutagen included all available core/provenance
  fields, the destination and state were committed, staging was cleaned, the
  session log was written and the ntfy attempt was reported (not configured);
  a second pass skipped the ready track with no download and no notification,
  and rotated `current.log` → `last.log`;
- transient retry on a live HTTP 403: first download attempt failed as
  transient, backoff was applied, the second attempt succeeded and the run
  exited 0;
- MusicBrainz-enabled live sync: recording/release/ISRC/artist ids were matched,
  tags were written, and the Cover Art Archive front cover (JPEG) was embedded
  and recorded as `artwork_source=cover_art_archive`;
- deletion flow with a real tagged Opus in a temporary root and a stateful fake
  Subsonic: the Navidrome entry was removed by identity, the file moved to
  `.ytm-sync/trash`, the item tombstoned, the playlist regenerated without the
  track, and the `Deleted Songs` notification formatted.
- real Docker build (`docker compose build ytm-sync`) on the development host:
  the image installs ffmpeg 7.1.6, rsgain 3.6 and Deno and starts `ytm-sync`;
- real rsgain 3.6 inside the built image against a temporary mounted library
  containing a generated Opus: the first incremental baseline invoked
  `rsgain custom -s i -c p -l -18 -q -S -- <file>` and wrote
  `REPLAYGAIN_TRACK_GAIN=3.75 dB` / `REPLAYGAIN_TRACK_PEAK=0.125854` (no album
  tags); a second pass made **zero** rsgain invocations; a new external file
  was the only file passed in the next pass (with `-S`); touching an existing
  file caused only that file to be passed **without** `-S` (forced rescan);
  read-only sync with a pending external file reported `would_run`, made zero
  rsgain calls and left all 19 tree entries identical (SHA-256, size,
  mtime_ns, including directories); `sync --full-replaygain` ran the real
  `rsgain easy -p no_album -S <root>`, refreshed the ledger, and the following
  incremental pass made zero rsgain calls.
- real rsgain 3.6 full-force vs full: with the Opus file's ReplayGain tags
  deliberately tampered to `REPLAYGAIN_TRACK_GAIN=-9.99 dB` plus an album-gain
  tag, `sync --force-replaygain` invoked `rsgain easy -p no_album /verify/lib`
  (no `-S`) and rewrote them to the real `3.75 dB` / `0.125854` peak with no
  album gain; after re-tampering, `sync --full-replaygain` invoked
  `rsgain easy -p no_album -S /verify/lib` and skipped the already-tagged
  file, leaving `-9.99 dB` intact (as `-S` is designed to do). A following
  incremental `fast` pass reported `discovery=fast; dirs_scanned=1,
  dirs_cached=2, files_statted=0` and made zero rsgain calls.
- real directory-index behaviour in the container: adding a new external file
  to an existing album directory was detected on the next `fast` incremental
  pass with only that file passed to `custom ... -S`; touching an existing
  file in place (mtime change, no directory-entry change) was deferred by
  `fast` (zero calls) and then detected immediately with
  `YTM_SYNC_REPLAYGAIN_DISCOVERY=safe`, which force-rescanned only that file
  without `-S` and rewrote its ReplayGain tags.
- relocated state on the Docker named volume (the fix for the live
  `database is locked` first run): a fresh container using the worker image's
  default `YTM_SYNC_STATE_DIR=/var/lib/ytm-sync` with a named volume there
  completed a writable run on a real Opus in a bind-mounted library. The
  relocated volume contained `<key>/state.sqlite3` and `<key>/locks/job.lock`
  owned by `ytm:ytm`, while `<library>/.ytm-sync/` contained only `runs/` and
  no state DB or locks. A second, fresh container running read-only `sync`
  read the relocated ledger (`ReplayGain up to date`), reported planned
  log/run writes, made zero rsgain calls, and left all 7 tree entries
  identical (SHA-256/size/mtime). A fresh container running `inventory`
  reported `state: existing state database (in-memory snapshot)` from the
  relocated volume. The actual SMB/NFS/mergerfs `database is locked` condition
  from the live host was not reproduced in this environment; the lock
  diagnostic hint and relocation mechanism were exercised as above.

Not verified live here: a real Navidrome `del`/`spoticheck` mutation
(deliberately not exercised against the host's production playlists;
unit/integration tests use real HTTP/JSON shapes and stateful fakes), and the
actual local filesystem of the production library (not mounted in this
environment; Docker/rsgain checks used a temporary mounted root).

### Migration notes / intentional differences from the legacy scripts

- **Deployment (2026-12):** the two cron Compose overlays were replaced by the
  single [`docker-compose.yml`](docker-compose.yml) with one `ytm-sync` worker.
  Update host crontab commands to `forcron.sh sync` and `forcron.sh control`
  (or call `docker compose -f .../docker-compose.yml run --rm ytm-sync sync|control`
  directly). A `docker compose up -d` that previously used only the provider
  file remains valid; start `bgutil-provider` as before. If an old deployment
  still names `ytmusic-dl`, rename it to `ytm-sync`.
- **State schema v2:** existing v1 `state.sqlite3` files upgrade automatically
  on the next writable run (the `replaygain_files` ledger is added; all prior
  data is preserved). Read-only runs of a v1 DB upgrade only their in-memory
  snapshot and leave the on-disk v1 file untouched until a writable run.
- **State location / Docker volume:** the Compose worker now keeps SQLite
  state and locks on the `ytm-sync-state` named volume at
  `/var/lib/ytm-sync` (and the image defaults `YTM_SYNC_STATE_DIR` there), not
  on the library mounts. On a fresh deployment, or after the first failed
  initialisation described above, the first writable run creates state there
  and imports legacy `downloaded.txt`; root-local `.ytm-sync/state.sqlite3`
  files from failed attempts are ignored. `docker compose down` keeps the
  volume; `docker compose down -v` deletes it (including tombstones/failure
  history), so back it up or avoid `-v`. Bare-metal runs keep the old
  `<root>/.ytm-sync/` location unless `YTM_SYNC_STATE_DIR` is set. If an
  earlier run already has a working root-local DB and you switch locations,
  copy it into `<state_dir>/<root-key>/` first (see the state-location
  section above).
- **ReplayGain:** the default is now incremental. The first pass after upgrading
  establishes the ledger by passing existing audio to rsgain with `-S` (files
  already carrying ReplayGain are skipped by rsgain; untagged files are tagged);
  later passes touch only new/changed/external files. Use
  `YTM_SYNC_REPLAYGAIN_MODE=full` / `sync --full-replaygain` for the legacy
  whole-root `-S` check, `full-force` / `sync --force-replaygain` to rewrite
  existing ReplayGain tags for the whole root, or `off` to disable ReplayGain.
  Directory discovery is indexed (`YTM_SYNC_REPLAYGAIN_DISCOVERY=fast` by
  default); new/removed files are seen immediately, while in-place edits of
  existing files wait for the 24h audit unless `safe` discovery is selected.
- `downloaded.txt` is imported once into SQLite and never modified again.
  Backups of the pruned text archive are obsolete; missing entries become a
  repair state instead of being silently forgotten.
- Bare legacy IDs remain valid skips (no path, never downloaded again); use an
  explicit `requeue` only if you intentionally want to resubscribe one.
- A missing local file is repaired rather than forgotten; a `del` tombstone is
  permanent until explicit `requeue`, even while the video remains in a
  subscribed source or is re-added later.
- Deletion is quarantined under `.ytm-sync/trash/` (not immediately unlinked),
  removed only after Navidrome acknowledges the entry removal. Missing files
  are conservative failures and are never removed from Navidrome nor deleted.
- Legacy unused scripts (`fuzzy_dupes`, `get_dupes`, Spotify placeholder) were
  dropped; `eyed3` and duplicate scanning are no longer dependencies.
