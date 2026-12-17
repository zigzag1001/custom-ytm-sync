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
yt-dlp EJS challenges) `deno`. The Docker image includes all of them plus the
CPU Essentia tagger and its models (see
[Essentia CPU genre and mood tagging](#essentia-cpu-genre-and-mood-tagging-new-tracks)).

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

The first `docker compose build ytm-sync` also installs the CPU-only
`essentia-tensorflow` wheel (~292 MB) and downloads the Essentia genre/mood
models (~87 MB from `essentia.upf.edu`), so it needs network access and takes
longer than before. No GPU, CUDA driver or NVIDIA toolkit is required. The
image enables Essentia tagging of new tracks by default (`YTM_SYNC_ESSENTIA_ENABLED=1`);
set `YTM_SYNC_ESSENTIA_ENABLED = 0` in `.env` to turn it off. The models are
cached in their own image layer, so normal source rebuilds do not re-download
them.

There is **one** [`docker-compose.yml`](docker-compose.yml) for both the
`bgutil-provider` and a single `ytm-sync` worker service. Both scheduled jobs
use the same image, env, volumes and network; only the command differs
(`sync` or `control`), so there are no per-job Compose overlays to keep in
sync. The long-running provider can be started once with
`docker compose up -d bgutil-provider` (or is started on demand as a
dependency of `run`). The worker runs as UID/GID `1000:1000`, mounts
`./src`/`.env` and the music libraries, and uses the shared external
`caddy_network`. See the Compose file for the host mount paths.

The worker also bind-mounts the host project's **`./state`** directory at
`/var/lib/ytm-sync` (`YTM_SYNC_STATE_DIR=/var/lib/ytm-sync`): each root's
active SQLite DB and job locks live there, on local host storage, **not** on
the music bind mounts. This avoids `database is locked` failures caused by
SQLite WAL on SMB/NFS/mergerfs/FUSE-backed storage. A **cold copy** of each
root's DB is maintained inside the library at `<root>/.ytm-sync/state.sqlite3`
and updated whenever a mutating command finishes, so library backups carry
state and a moved/restored library bootstraps the active DB automatically.
Logs, run records, playlists, staging and trash remain under the library
roots. `forcron.sh` creates/chowns `./state` before each run.

For host cron, [`forcron.sh`](forcron.sh) takes the job name as its argument:

```cron
# example crontab entries; adjust paths/schedules to taste
15 * * * * /home/debian/mele_config/containers/custom-ytm-sync/forcron.sh sync
*/5 * * * * /home/debian/mele_config/containers/custom-ytm-sync/forcron.sh control
```

### State: working copy on the host, cold copy in the library

Each root has **two copies** of its state:

| Copy | Location | Role |
| --- | --- | --- |
| **Active / working** | Host local bind directory: `./state` next to the Compose file → `/var/lib/ytm-sync` (per-root `<root-key>/state.sqlite3` + `locks/`) | The only live SQLite DB. WAL, transactions and advisory locks all operate here, on a normal local host filesystem. |
| **Cold** | Inside the library: `<root>/.ytm-sync/state.sqlite3` (fixed path, no key) | A standalone, consistent SQLite snapshot with no `-wal`/`-shm`/locks. It travels with the library and is used automatically to restore the active DB when the active copy is missing. |

Why this split: SQLite WAL needs reliable shared-memory/locking, which
SMB/NFS/mergerfs/FUSE-backed music storage may not provide (the cause of the
first live run's `database is locked`). The active DB therefore stays on local
host storage, while the durable cold copy is just an ordinary file inside the
library. Writing the cold copy never lets SQLite touch the library filesystem:

1. SQLite's online backup API builds a snapshot **locally** in the active-state
   directory (`<state_dir>/<root-key>/.state.sqlite3.mirror.<pid>.<token>.local.tmp`);
   `PRAGMA quick_check` validates it there.
2. The finished snapshot is copied as **plain bytes** to a temp file in
   `<root>/.ytm-sync/` (no SQLite database/journal/locks on the library
   filesystem), flushed and `fsync`ed.
3. The library temp file is atomically renamed over `<root>/.ytm-sync/state.sqlite3`
   and stale cold `-wal`/`-shm`/`-journal` sidecars are removed. No directory
   `fsync` is attempted on the library filesystem (a common stall point on
   network/FUSE mounts); the cold copy is regenerable and the active DB stays
   authoritative.

The local snapshot contains commits still in the active WAL, so no checkpoint
is needed. Local and library temp files are removed after success or ordinary
failure.

**Lifecycle**

- **After every mutating command**, once its operations for a root are done,
  ytm-sync mirrors the active DB into the cold copy:
  - `sync`: after each root's pass finishes (including passes that report
    track/maintenance failures), unless the root was skipped (job lock busy,
    no pending trigger, missing root);
  - `control`: after all deletion/cleanup/queue/worker work completes (and
    after an unhandled error, to capture what was committed);
  - `requeue`: after processing all roots.
  The online backup includes data still in the active WAL, so the cold copy is
  complete even if the active connection has not been closed/checkpointed.
- **Mirror progress, timeout, and failure:** each blocking mirror stage emits a
  timestamped `INFO` line before it starts (`Cold mirror for ...: taking local
  snapshot ...`, `copy written ... fsyncing library temp ...`, `library temp
  synced; replacing cold copy atomically ...`), and a final `cold copy
  replaced ...` line is logged after the atomic rename succeeds; `-v` adds
  temp paths, local SQLite steps and periodic copy-progress lines.
  The mirror runs under a hard budget (`YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS`,
  default **60s**). If the library filesystem stalls on a plain write, `fsync`
  or rename, the worker is abandoned at the timeout: the command logs
  `ERROR ... cold state mirror failed: cold state copy ... timed out after 60s
  while <step>`, adds the root error `cold state backup failed: ...`, exits
  nonzero for that root/command, and moves on to the next root instead of
  hanging. The active DB is intact and authoritative; the previous cold copy
  is unchanged unless the atomic rename had already completed. A stale
  `.state.sqlite3.mirror.<pid>.<token>.tmp` in `<root>/.ytm-sync/` or
  `.local.tmp` in the active key directory is harmless and can be deleted once
  no job is running. Raise the timeout if large libraries are merely slow;
  investigate the library mount/FS if it times out.
  For ordinary mirror errors (library read-only/full, permission, etc.) the
  same `cold state backup failed` error/nonzero exit applies; the next
  successful mutating command retries the mirror, so the cold copy may be one
  command behind until then.
- **Active DB missing/empty** (fresh host, lost `./state`, moved library,
  changed container root path): the next **writable** open bootstraps the
  active DB from the cold copy, creating `<state_dir>/<root-key>/state.sqlite3`
  automatically. No manual rekeying is needed. A cold copy with a non-empty
  `-wal` sidecar or a non-SQLite file fails closed with a clear error rather
  than being silently misused.
- **Read-only commands** (`inventory`, `--read-only sync/control`) use the
  active DB when it exists, otherwise snapshot the cold copy in memory. They
  never create the host state directory, never bootstrap the active DB, and
  never modify the cold copy.
- **Active is authoritative whenever it exists.** The cold copy can be behind
  only by operations after the last completed mirror (e.g. if the process is
  killed mid-command). A crash leaves the active WAL recoverable by SQLite on
  the next run; if the host state directory is *also* lost, the cold copy
  restores the state as of the last completed root/command. For the freshest
  possible backup, stop jobs and copy both the library (which includes the
  cold copies) and the host `./state` directory.
- `inventory` reports `state_path`/`state_existed_on_disk` for the active DB
  when present, otherwise for the cold copy. `control`'s pending-cleanup scan
  treats a root as having state when either the active or cold DB exists, so
  cleanup retries also work after a cold-only restore.

**Docker / Compose setup**

- `docker-compose.yml` bind-mounts `./state:/var/lib/ytm-sync` and sets
  `YTM_SYNC_STATE_DIR=/var/lib/ytm-sync`. The image pre-creates
  `/var/lib/ytm-sync` owned by UID/GID `1000:1000` and defaults the env there.
- `forcron.sh` runs `sudo mkdir -p` and `sudo chown 1000:1000` on the project
  `state/` directory before invoking Compose. The checkout ships
  `state/.gitkeep` so `./state` already exists; if the checkout is owned by
  the deploy user (UID 1000, matching the worker), manual `docker compose run`
  works immediately. Otherwise fix ownership once (or run `./forcron.sh sync`
  once):
  ```bash
  sudo chown 1000:1000 state   # next to docker-compose.yml
  ```
  If `state/` was removed and Docker auto-created a root-owned directory, the
  same `chown` fixes it.
- Working copies for `/music` and `/emma_music` are
  `state/d47414a78375815e/state.sqlite3` and
  `state/693bfd5042f6c27f/state.sqlite3`; locks are in the matching `locks/`
  directories. The cold copies are
  `/mnt/omv/storage/music/audio/org/.ytm-sync/state.sqlite3` and
  `/mnt/omv/storage/users/emma/music/.ytm-sync/state.sqlite3`.
- `YTM_SYNC_STATE_DIR` is also honoured for bare-metal runs. With it unset,
  the active DB is the in-library `<root>/.ytm-sync/state.sqlite3`; there is no
  separate cold copy because the single DB already travels with the library.

**Troubleshooting `database is locked` / cold-copy errors**

The active DB should now always be on the host's local `./state` bind
directory. If a writable run still fails during initialisation, the error
names the step and includes a hint:

1. **Another process holds the active DB.** Check `docker ps -a` /
   `ps aux | grep ytm-sync`; overlapping ytm-sync commands are normally
   excluded by the root job lock, but an external SQLite client or an old
   process could still hold it. Stop it and retry.
2. **The state directory is not writable by the container.** Check
   `ls -ld state` (owner must be UID 1000); `sudo chown 1000:1000 state`, or
   let `forcron.sh` do it. The hint also mentions `YTM_SYNC_STATE_DIR`.
3. **A failed first attempt left a stale active DB.** Stop jobs and remove the
   root's active key directory under `state/` (or the whole `state/` if you
   have no working state); the next writable run starts fresh or bootstraps
   from a valid cold copy.
4. **Cold-copy errors** (`cold state backup failed`, `cold state copy ... is
   not a SQLite database`, `non-empty WAL sidecar`): a failed/older attempt
   may have left a bad `<root>/.ytm-sync/state.sqlite3` (or sidecars). With no
   process running, remove that stale cold file/sidecars; the active DB is
   authoritative and the next successful command rewrites the cold copy. A
   read-only command with no active DB and no valid cold copy treats state as
   new/in-memory (it never writes).

The first live attempt failed before any state existed; its partial
`<root>/.ytm-sync/state.sqlite3` (if any) is at the cold-copy path now. Empty
files are ignored; if a non-empty invalid/old file makes the new run complain,
remove `<root>/.ytm-sync/state.sqlite3*` after confirming no process is
running.

**If a run appears stuck right after `Root <root>: finished exit=...`**

The next step is mirroring the active DB into the in-library cold copy, and
the next expected line is `Cold mirror for <root>: taking local snapshot ...`
followed by the stage lines documented above. If you are running a build
without those mirror lines, the old implementation built the SQLite backup
directly in `<root>/.ytm-sync/`, so a stall there was silent even with `-v`.

Diagnose from another terminal on the host (the job's container is still
running; do not start a second job):

```bash
# 1. Confirm which job/container is still running and for how long.
docker ps --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Image}}'
ps -eo pid,ppid,stat,wchan:32,etime,cmd | grep -E 'ytm-sync|docker compose' | grep -v grep

# 2. Look for mirror temp files and their size/mtime in BOTH places.
ls -lah --time-style=full-iso /mnt/omv/storage/music/audio/org/.ytm-sync/
ls -lah --time-style=full-iso /home/debian/mele_config/containers/custom-ytm-sync/state/d47414a78375815e/

# 3. See exactly where the worker is blocked (if strace is installed).
sudo strace -f -p <python-pid> -tt -T -o /tmp/ytm-mirror.strace
# wait ~10s, then tail /tmp/ytm-mirror.strace; look at the last repeated syscall.

# 4. Test a plain write + fsync on the library mount (inside the same bind).
#    Use a timeout; remove the probe file afterwards.
timeout 15 sudo dd if=/dev/zero of=/mnt/omv/storage/music/audio/org/.ytm-sync/.diag.tmp \
  bs=1M count=4 conv=fsync status=progress; rm -f /mnt/omv/storage/music/audio/org/.ytm-sync/.diag.tmp

# 5. Check the mount and kernel for storage/FUSE errors.
mount | grep -E 'omv|music|mergerfs|fuse|cifs|nfs'
df -h /mnt/omv/storage/music/audio/org /home/debian/mele_config/containers/custom-ytm-sync/state
df -i /mnt/omv/storage/music/audio/org
sudo dmesg -T | tail -40
```

How to read it:

- **Old build (no `Cold mirror ...` lines):** a
  `.state.sqlite3.<pid>.<token>.tmp` in `<root>/.ytm-sync/` is the SQLite
  backup destination on the library filesystem. Growing slowly/stuck means
  library writes or SQLite locking/fsync on that mount are the problem; if
  `strace` shows `fsync`/`fdatasync` on that temp file, the library filesystem
  is not completing the flush. This is why current builds stage SQLite
  locally and copy plain bytes.
- **Current build:** the last `Cold mirror ...` line tells you the stage:
  `taking local snapshot` = SQLite backup/quick_check on host storage (check
  active DB locks/host disk); `copying to library temp` = plain `write` on the
  library; `copy written ... fsyncing library temp` = waiting in `fsync` on
  the library; `replacing cold copy atomically` = waiting in `rename` on the
  library. A `.state.sqlite3.mirror.<pid>.<token>.tmp` in `<root>/.ytm-sync/`
  is the library temp (local temp is
  `.state.sqlite3.mirror.<pid>.<token>.local.tmp` in the active key dir).
- If `ps` shows `D` state or last syscalls are `fsync`/`pwrite`/`rename` on
  the library mount while `dd ... conv=fsync` also stalls, the storage mount
  is the blocker; check OMV/SMB/NFS/mergerfs health, load and free space. If
  the host write test succeeds quickly but ytm-sync still stalls, capture the
  strace tail and stop/restart the container.
- **Stopping a stuck run is safe for state:** `docker stop <container>` (or
  Ctrl-C for a bare-metal run). The active DB is authoritative and intact;
  the old cold copy remains unless the atomic rename already completed. After
  no ytm-sync process is running, delete stale
  `<root>/.ytm-sync/.state.sqlite3*.tmp` and active-key
  `.state.sqlite3*.local.tmp` files. Rerun `sync`; it will retry the mirror
  (and with the new code, a stall is cut off at
  `YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS`, default 60s, reported as a root
  failure instead of hanging).

### Backup, restore, and moving the library

Because the cold DB copy lives **inside each library root**, a normal library
backup now includes the state needed to restore it — no volume archive or
rekeying.

What a complete backup contains:

- Library roots: audio, cover images, `playlists/`, `current.log`/`last.log`,
  `urls.txt`, legacy `downloaded.txt`, `.ytm-sync/runs/` run records,
  `.ytm-sync/trash/` quarantined deletions, and the cold copy
  **`.ytm-sync/state.sqlite3`**.
- Optional: the host working directory `./state` (latest active DBs + locks).
  The cold copies are current for every completed root/command; copying
  `./state` as well preserves the very latest committed state if you back up
  between/after crashes and want zero gap. Stop jobs first so both are
  consistent.
- Configuration/secrets: `docker-compose.yml`, `.env` (never commit it).
- The cold DBs hold tombstones (`del`), `requeue` intent, unavailable/failure
  history, source snapshots, pending control work, and the ReplayGain
  ledger/index. Without them a fresh DB only re-imports legacy
  `downloaded.txt`, so deleted tracks still in a playlist could reappear and
  ReplayGain would start a new baseline. Back up the whole root including
  hidden `.ytm-sync/`.

#### Backup (quiesce first)

Each command mirrors its cold copies at the end. Before copying, ensure no
`ytm-sync` `sync`, `control`, `requeue` or helper container is running
(disable cron temporarily or run between schedules); check `docker ps`.

```bash
export BACKUP_DIR=/mnt/omv/storage/backups
sudo mkdir -p "$BACKUP_DIR"

# Library roots, including hidden .ytm-sync/ (cold DBs, runs, trash).
# rsync -aH is fine on local ext4/XFS; omit -A/-X on SMB/NFS/FUSE mounts.
sudo rsync -aH /mnt/omv/storage/music/audio/org/ "$BACKUP_DIR/library-music/"
sudo rsync -aH /mnt/omv/storage/users/emma/music/ "$BACKUP_DIR/library-emma_music/"

# Optional: latest working DBs/locks (not required for restore; see above).
sudo rsync -aH /home/debian/mele_config/containers/custom-ytm-sync/state/   "$BACKUP_DIR/host-state/"

# Config/secrets separately and securely.
cp docker-compose.yml "$BACKUP_DIR/"
sudo cp .env "$BACKUP_DIR/env.backup"
```

`rsync -a` includes `.ytm-sync/state.sqlite3`; if you use `tar`, archive the
entire root including dotfiles. Restoring just the cold DB is sufficient to
recover state on a fresh host or after clearing `./state`; it contains the
state as of the last completed command. The cold copy is a single file (no
`-wal`/`-shm`), so ordinary file backup is safe.

#### Restore

Stop cron/containers first. Restore the library roots to the host paths
mounted as `/music` and `/emma_music` with `rsync`/`tar`, preserving hidden
`.ytm-sync/`.

- **Fresh host, new deployment, or cleared `./state`:** nothing else is needed
  for state. `./state` is bootstrapped from each root's cold copy on the first
  writable run. You can verify immediately in read-only mode (it reads the
  cold copies without creating `./state`):
  ```bash
  docker compose run --rm ytm-sync inventory
  docker compose run --rm ytm-sync --read-only sync
  docker compose run --rm ytm-sync sync     # writable: bootstraps active DBs, writes cold copies
  ```
  `inventory` should show `state: existing state database (in-memory snapshot)`
  with the restored counts. If you also backed up `host-state/`, you may copy
  it into the project `state/` directory before starting (ownership UID 1000)
  to restore the active copies directly; ensure it matches the library backup
  point.
- **Existing host with an active `./state` directory:** the active DB is
  authoritative, so an older restored cold copy will *not* override it. To
  restore state from the library backup, stop jobs and remove the root's
  active key directory (or the whole `./state`), then run a writable command so
  it bootstraps from the restored cold copy. For example, for `/music`:
  `sudo rm -rf state/d47414a78375815e` (and `state/693bfd5042f6c27f` for
  `/emma_music`). Remove `./state` entirely if restoring all roots. Never do
  this while a job is running.
- Locks under `./state/<key>/locks/` are empty advisory files; stale ones are
  harmless, and clearing `./state` recreates them.

#### Moving the library

- **Host storage moves; container roots stay `/music` and `/emma_music`:**
  move the host directories, update the host-side bind sources in
  `docker-compose.yml`, and keep/copy the project `state/` (or let a fresh
  one bootstrap from the cold copies). Since the cold DBs are inside the moved
  roots, the library backup alone is sufficient. No rekeying is needed.
- **Container mount targets or `OUTPUT_DIRS` change** (e.g. `/music` →
  `/srv/music`): move/restore the library with its `.ytm-sync/state.sqlite3`
  cold copies. With an empty/new `./state` (or removed old key dir), the first
  writable run performs the new root-key lookup, finds no active DB, and
  bootstraps from the cold copy automatically — no manual hash rename. If the
  host `./state` from the old paths is still present, its old key directories
  are simply unused and can be deleted; or remove the whole `./state` to force
  bootstrap for all roots. Update `OUTPUT_DIRS`, Compose bind targets and
  `NAVI_PATH_MAP` (Navidrome-reported remote paths must map to the new local
  roots). Cold DB paths are library-relative, and playlists use `../` relative
  paths, so keep the internal root layout intact.
  ```bash
  docker compose run --rm ytm-sync inventory          # reads active or cold
  docker compose run --rm ytm-sync --read-only sync   # verify plan
  docker compose run --rm ytm-sync sync               # bootstrap active, mirror cold
  ```
- **Bare metal:** without `YTM_SYNC_STATE_DIR` the single DB lives in
  `<root>/.ytm-sync/` and moves with the root automatically. With
  `YTM_SYNC_STATE_DIR`, the same active/cold scheme applies: back up the
  library (cold copies included); a fresh/empty state directory bootstraps
  from cold automatically; if reusing an old state directory after changing
  root paths, the new key bootstraps from cold and old keys are ignored.

This cold-copy flow was exercised in the built image: a writable run created
the active DB under host `state/` and a standalone cold copy under the root's
`.ytm-sync/`; deleting the host state and running read-only `inventory` /
`sync` read the cold copy without creating active state; a writable run
bootstrapped active state from the cold copy and refreshed it; mounting the
root at a new container path with fresh state bootstrapped from the cold copy
without any rekey.

## Commands

| Command | Purpose |
| --- | --- |
| `ytm-sync sync` | Downloader/maintenance pass for every configured root in order. |
| `ytm-sync control [--forcesync]` | Navidrome control job: `del` deletions and `spoticheck` sync triggers; `--forcesync` runs the downloader immediately (coalesces with a trigger into one pass). |
| `ytm-sync inventory [--json]` (alias `audit`) | Always read-only local inventory, migration preview and old-vs-new planner comparison. No network. |
| `ytm-sync requeue VIDEO_ID...` | Explicitly clear tombstone / unavailable / legacy / failure state (cancels pending delete cleanup) so a later sync downloads it again. Refuses ready/missing and read-only mode. |

Global options (before or after the subcommand): `--read-only`, `--root DIR`
(repeatable; replaces `OUTPUT_DIRS`), `-v`/`--verbose`, `-q`/`--quiet`,
`--help`, `--version`.

### Console logging and verbosity

Commands log operational progress to the console **while they run**, then print
the final per-root summaries and `Done. exit=...` line. Log lines are
single-line, timestamped and level-tagged:

```text
2026-12-17 02:25:55 INFO    Sync run 20261217T072555Z-5b1045ff: writable; 1 root(s): /music
2026-12-17 02:25:55 INFO    Inspecting source https://www.youtube.com/playlist?list=...
2026-12-17 02:25:55 INFO    Source ready: playlist 'Relocated Mix' [PL...] entries=2
2026-12-17 02:25:55 INFO    Plan /music: 2 download(s) queued (download_new=2); 0 other outcome(s)
2026-12-17 02:25:56 INFO    Downloaded audio for First Track [R1]: R1.wav (14444 bytes, 0.0s)
2026-12-17 02:25:56 INFO    MusicBrainz match for First Track [R1]: recording=... release=... confidence=0.95 aligned=True
2026-12-17 02:25:56 INFO    Published First Track [R1] -> Artist/Album/Artist - First Track.opus (3123456 bytes, artwork=embedded)
2026-12-17 02:25:56 INFO    Playlist written: playlists/Mix.m3u8 (included=2, omitted=0, diff=...)
2026-12-17 02:25:56 INFO    ReplayGain plan /music: mode=incremental discovery=fast files=2 new=2 changed=0 up_to_date=0 stale=0 [...]
2026-12-17 02:25:57 INFO    ReplayGain scanning 2 new file(s) with rsgain custom (-S: skip files already carrying ReplayGain) ...
2026-12-17 02:25:58 INFO    ReplayGain incremental complete for /music: scanned 2 file(s) (2 new, 0 changed); 0 already up to date
2026-12-17 02:25:58 INFO    Sending ntfy notification: Downloaded 2 songs
2026-12-17 02:25:58 INFO    Root /music: finished exit=0 (3.42s)
2026-12-17 02:25:58 INFO    Cold mirror for /music: taking local snapshot of active DB ... for cold copy /music/.ytm-sync/state.sqlite3 ...
2026-12-17 02:25:58 INFO    Cold mirror for /music: local snapshot ready (N bytes, quick_check ok); copying to library temp ...
2026-12-17 02:25:58 INFO    Cold mirror for /music: copy written (N bytes); fsyncing library temp ...
2026-12-17 02:25:58 INFO    Cold mirror for /music: library temp synced; replacing cold copy atomically ...
2026-12-17 02:25:58 INFO    Cold mirror for /music: cold copy replaced (N bytes)
2026-12-17 02:25:58 INFO    Root /music: cold state copy updated -> /music/.ytm-sync/state.sqlite3
2026-12-17 02:25:58 INFO    Sync run 20261217T072555Z-5b1045ff finished: exit=0 (root exits: 0)
```

**Levels and flags**

| Setting | Console output |
| --- | --- |
| default (`info`) | Timestamped operational milestones plus warnings/errors and all final summaries. **Sync:** run start, root start/state load, cold-copy read fallback (`State read-only: active DB missing ... reading cold copy ...`), bootstrap from cold, legacy import, reconcile counts, source inspection, plan and each planned download, download/encode/tag/publish/save stages, playlists, ReplayGain plan/batches/completion, integrity, notifications, cold mirror stages (`taking local snapshot`, `local snapshot ready ... copying`, `copy written ... fsyncing`, `library temp synced; replacing`, `cold copy replaced`), root/run finish. **Control:** job start/mode, playlist header fetch, total/del/spoticheck counts, snapshot entry counts, deletion candidate mapping, per-root deletion processing and pending-cleanup counts, each deletion step (entry removed by identity, tombstoned, quarantined), regenerated playlists, sync trigger check, queued roots, spoticheck clear results, cold mirror stages, job finish counters. **Requeue:** job ids/roots, state path, each requeued/refused/not-found/failed outcome, cold mirror stages. |
| `-v` / `--verbose` (`debug`) | Everything above plus debug details: cold-mirror local/library temp paths, local SQLite backup steps and periodic copy-progress bytes, job-lock paths, source membership IDs, full ReplayGain candidate and batch file lists, single-file retries, Opus sizes, artwork/Cover Art Archive lookups, MusicBrainz matching/skipping, tag-validation pass, Navidrome request endpoints and parameter names (never credentials), rsgain command lines, ntfy HTTP accept status, run-record path, state-integrity pass. |
| `-q` / `--quiet` (`warning`) | Only warnings/errors and the final per-root summaries + `Done. exit=...`; progress and info lines are suppressed. |
| env `YTM_SYNC_LOG_LEVEL=off` | No console log lines (final summaries still print). `error` limits logs to errors. |

`-v`/`-q` may be given before or after the subcommand; they override
`YTM_SYNC_LOG_LEVEL` for that run and cannot be combined. Set
`YTM_SYNC_LOG_LEVEL` in the environment or `.env` (values `debug`, `info`
default, `warning`/`quiet`, `error`, `off`) for cron/Docker. With Compose, add
`YTM_SYNC_LOG_LEVEL=debug` (or `warning`) to `.env`. `forcron.sh` forwards
arguments after the job name to ytm-sync unchanged, so flags work for cron
too (the job name must come first):

```bash
./forcron.sh sync -v                 # verbose/debug sync
./forcron.sh sync --verbose
./forcron.sh control --quiet         # warnings/errors + summaries only
./forcron.sh sync --read-only        # dry-run plan
./forcron.sh sync --root /music      # override OUTPUT_DIRS
```

An unrecognised `YTM_SYNC_LOG_LEVEL` value or combining
`--verbose` with `--quiet` is a configuration error (exit 12, message on
stderr); a bad env value is still reported even when a valid flag overrides
the level. For a one-off verbose Docker run:

```bash
docker compose run --rm ytm-sync sync --verbose
docker compose run --rm ytm-sync inventory --json        # pure JSON on stdout; logs on stderr
```

**Where the lines go**

- `sync`, `control` and `requeue` write logs to **stdout** alongside their
  summaries (fatal configuration/usage errors still go to stderr). `-q`
  leaves only summaries and warnings/errors, which is convenient when cron
  output is noisy.
- `inventory`/`audit` logs to **stderr**; stdout is exactly the text report or,
  with `--json`, a single JSON document. Progress is never injected into the
  JSON.
- Configured secrets (Navidrome password, salt/token, ntfy credentials,
  cookies/PO tokens) are not logged, and adapter error text uses the same
  redaction as the run summaries. URLs you place in `urls.txt` are shown when
  inspecting sources, so do not put signed/secret URLs there. Structured run
  records under `<root>/.ytm-sync/runs/` and `current.log` are unchanged.
- Logging is console-only; it creates no extra files. In read-only mode the
  logs are still emitted, and nothing is written to disk.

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
  its state (active DB + locks under `YTM_SYNC_STATE_DIR`, cold copy at
  `<root>/.ytm-sync/state.sqlite3`), logs (`current.log`, `last.log`),
  playlists (`playlists/`), optional `urls.txt`, staging/work, trash and run
  records.
- `YTM_SYNC_STATE_DIR`: optional local directory for the **active** working
  `state.sqlite3` and advisory locks; a cold copy is mirrored into the library
  after each mutating command and is used to bootstrap a missing active DB.
  See [State: working copy on the host, cold copy in the library](#state-working-copy-on-the-host-cold-copy-in-the-library).
  Compose sets it to `/var/lib/ytm-sync` and bind-mounts the host project's
  `./state` there; unset for bare metal keeps the single DB at
  `<root>/.ytm-sync/state.sqlite3`.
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
- Essentia CPU content tagging: `YTM_SYNC_ESSENTIA_ENABLED` (default `0` in
  bare-metal settings; the Docker image sets `1`), `YTM_SYNC_ESSENTIA_GENRES`
  (default 5), `YTM_SYNC_ESSENTIA_GENRE_THRESHOLD` (default 10 percent),
  `YTM_SYNC_ESSENTIA_MOOD_THRESHOLD` (default 0.5 percent),
  `YTM_SYNC_ESSENTIA_GENRE_FORMAT` (default `parent_child`),
  `YTM_SYNC_ESSENTIA_OVERWRITE` (default `1`), `YTM_SYNC_ESSENTIA_TIMEOUT`
  (default 300s per track), `YTM_SYNC_ESSENTIA_MAX_DURATION` (default 300s;
  0 = full track), `YTM_SYNC_ESSENTIA_MODEL_DIR`, `YTM_SYNC_ESSENTIA_SCRIPT`,
  `YTM_SYNC_ESSENTIA_PYTHON`. See
  [Essentia CPU genre and mood tagging](#essentia-cpu-genre-and-mood-tagging-new-tracks).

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
   embedded and validated in staging; when Essentia tagging is enabled, the
   staged Opus is then content-tagged in CPU mode (`GENRE`, `MOOD`,
   `ESSENTIA_GENRE`, `ESSENTIA_MOOD`) and validated again; a write-ahead
   journal is recorded; the file is atomically published without overwriting
   another/unknown file; only then is `ready` + the authoritative path
   committed in one transaction. Transient **download** errors get bounded
   per-run attempts with exponential backoff and jitter; an Essentia tagging
   failure is one attempt per pass (no in-run redownload) and is recorded as
   `retryable_failure` with `next_retry_at` from the same backoff, so the next
   due pass downloads and tags it again. Persistent failure records
   `retryable_failure` + `next_retry_at` and attempt count. Local errors
   (disk/tag/encode/publish) record `local_failure` and are not sent through
   YouTube retry logic. Permanent errors record `unavailable` with a reason
   and are not retried every run.
8. **Regenerate playlists** for every active playlist/album source from its
   stored snapshot, including when zero new tracks were downloaded. Order is
   preserved; only ready files that physically exist are included; unavailable,
   missing, tombstoned, failed and not-yet-downloaded entries are omitted.
   M3U8 paths are relative to `playlists/` (`../Artist/Album/...`), with
   `#EXTINF` duration/display text read from tags where possible.
9. **Maintenance**: incremental ReplayGain for new/changed audio files (which
   already include the final Essentia tags; see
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

### Essentia CPU genre and mood tagging (new tracks)

Newly downloaded tracks are content-tagged with Essentia **before** they enter
the visible library, using your Opus-supporting tagger fork
[`zigzag1001/opus_Essentia-to-Metadata`](https://github.com/zigzag1001/opus_Essentia-to-Metadata)
in **CPU mode**. Your existing library is not rescanned: files already tracked
as READY are never re-tagged, so the manual GPU tagging run you already did is
left as-is. New downloads, repairs, re-downloads and `requeue`d tracks are
tagged when they are published.

**Tags written** (Ogg Opus Vorbis comments, alongside the existing
title/artist/album/MusicBrainz/artwork tags):

| Tag | Content |
| --- | --- |
| `GENRE` | Formatted Essentia genres, semicolon-separated: up to the configured number that pass the genre threshold (e.g. `Electronic - Experimental; Electronic - Minimal; ...`). The tagger keeps at least its top genre even below threshold. |
| `MOOD` | Formatted moods (top 3 above the mood threshold, semicolon-separated, e.g. `Relaxing; Meditative; Soundscape`). Omitted if no mood passes the threshold. |
| `ESSENTIA_GENRE` | Raw confidence dump, e.g. `Essentia: Electronic---Experimental: 35.10%, ...`. |
| `ESSENTIA_MOOD` | Raw mood confidence dump (written when moods pass). |

**CPU mode and Opus support.** The Docker image installs the CPU-only
`essentia-tensorflow==2.1b6.dev1389` wheel (Python 3.12, Linux x86_64) and
downloads the ~87 MB Discogs-400 genre / MTG-Jamendo mood / Discogs-Effnet
models; no GPU, CUDA driver or NVIDIA toolkit is used. For each new track the
tagger runs as a separate subprocess in single-file CPU mode:

```text
python tag_music.py <staged.opus> --auto --single-file -w 1 -g 5 -gt 10 \
  -mt 0.5 -gf parent_child --max-duration 300 \
  --log-dir <root>/.ytm-sync/essentia-logs/<video_id> [--model-dir /app/essentia_models] --overwrite
```

`--auto -gt 10 -w 1 -g 5` matches your manual run (`-g` is “number of genres”;
`-w 1` is one sequential worker); the mood threshold defaults to 0.5%, format
to `parent_child`, confidence tags to on, and analysis to the first 300s.
Effectively the tagger is invoked sequentially per new track and exits after
one file, so memory stays bounded to one model load (~2–3 GB); expect the
tagger's documented ~5–15s per track on CPU plus a few seconds of model load
for each new track (a short 3s test Opus took ~4s wall including model load in
the built image). Existing READY/skipped tracks cost nothing.

> **Vendored tagger note.** The actual temporary-WAV conversion lives on the
> fork's `origin/copilot/create-wav-for-analysis` branch, head
> `d1749f4f7b979e216bbd51be08bd8e03e53b4384` (“Add temporary WAV conversion
> for Opus analysis”). This repository vendors that branch's `tag_music.py`
> verbatim. Essentia's CPU `MonoLoader` cannot decode Ogg Opus directly — a
> live run against the built image failed every `.opus` with
> `AudioLoader: Unsupported codec!`; the fork's `main` (`ff03317`) reverts the
> earlier merged PR #1 attempt (`a49437f`), which is why the conversion branch
> is used. Its `_load_audio_for_analysis()` converts an `.opus` input to a
> temporary 16 kHz mono `pcm_s16le` WAV with `ffmpeg` (`-vn -ac 1 -ar 16000
> -c:a pcm_s16le`), deletes the temp file in a `finally`, and the existing tag
> writer writes the tags back to the Opus file. No changes were made to the
> vendored source; see
> [`src/ytm_sync/vendor/essentia_tagger/VENDOR.md`](src/ytm_sync/vendor/essentia_tagger/VENDOR.md).
> `ffmpeg` must be on `PATH` (it is in the ytm-sync Docker image). Note that
> the fork branch's own `Dockerfile` does not add an `ffmpeg` package, so if
> you build the standalone tagger CPU/GPU containers from that branch, add
> `ffmpeg` to their apt dependencies too. Set `YTM_SYNC_ESSENTIA_SCRIPT` to
> use your own tagger checkout instead.

**Where in the pipeline.** Essentia runs on the **staged** Opus after base
metadata and artwork tagging/validation and before the write-ahead journal and
atomic publish. Therefore:

- the published file already contains the final Essentia tags; there is no
  post-publish in-place rewrite of library audio;
- `local_files.size_bytes`/`mtime_ns`, playlists, the ReplayGain ledger,
  session log and cold DB mirror all describe the final tagged file;
- a crash before publish leaves only staging (discarded/recovered normally);
- the existing-file reuse path (`reuse_existing`) skips Essentia and never
  touches the existing file.

**Failure semantics (no untagged new audio).** If the tagger cannot start,
times out, exits nonzero, reports a tag-write error, writes no Essentia tags
when overwrite is enabled, or leaves the staged file unreadable / without the
expected `youtube_id`, the track is **not published**. It is recorded as a
`retryable_failure` (not `local_failure`, so no manual `requeue` is needed),
with `next_retry_at` from the normal retry backoff; the run exits partial
(10), logs `Essentia tagging failed for <title> [<id>]; track was not published
and will be retried after Ns: ...`, and a later sync downloads/tags it again.
If the tagger stays broken, tracks stay retryable and no untagged file appears
in the library. A timeout is configurable:
`YTM_SYNC_ESSENTIA_TIMEOUT` (default 300s per track).

**Defaults and overrides** (all optional; listed in [`.env.example`](.env.example)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `YTM_SYNC_ESSENTIA_ENABLED` | `0` in settings; **`1` in the Docker image** | Tag new tracks. Set `0` in `.env` to disable in Compose or bare metal. |
| `YTM_SYNC_ESSENTIA_GENRES` | `5` | Number of genre tags (1–10), `-g`. |
| `YTM_SYNC_ESSENTIA_GENRE_THRESHOLD` | `10` | Genre confidence percent (0–100), `-gt`. |
| `YTM_SYNC_ESSENTIA_MOOD_THRESHOLD` | `0.5` | Mood confidence percent (0–100), `-mt`. |
| `YTM_SYNC_ESSENTIA_GENRE_FORMAT` | `parent_child` | `parent_child`, `child_parent`, `child_only` or `raw`, `-gf`. |
| `YTM_SYNC_ESSENTIA_OVERWRITE` | `1` | Pass `--overwrite` so Essentia's `GENRE`/`MOOD` replace tags already on the staged file. Set `0` to preserve an existing `GENRE`/`MOOD` (and skip its confidence tag), matching the manual command without `--overwrite`. |
| `YTM_SYNC_ESSENTIA_TIMEOUT` | `300` | Seconds per track before the subprocess is killed and the track retried (10–7200). |
| `YTM_SYNC_ESSENTIA_MAX_DURATION` | `300` | Seconds of audio analysed; `0` = whole track (0–3600). |
| `YTM_SYNC_ESSENTIA_MODEL_DIR` | image `/app/essentia_models`; bare metal `~/essentia_models` | Model directory. |
| `YTM_SYNC_ESSENTIA_SCRIPT` / `YTM_SYNC_ESSENTIA_PYTHON` | bundled tagger / current Python | Advanced overrides for the tagger script or interpreter. |

Because the tagger replaces the `GENRE` written earlier by base metadata
tagging in the same staged file, `YTM_SYNC_ESSENTIA_OVERWRITE=1` is the default
so new tracks actually receive Essentia genres even when MusicBrainz/YouTube
supplied genres. If Essentia predicts no moods above the threshold, any
existing `MOOD` is left untouched; the genre top-1 fallback means `GENRE` and
`ESSENTIA_GENRE` are normally always present on success.

**Logging.** Console (`sync`, stdout) shows:

```text
INFO    Essentia tagging (CPU): Song Title [VIDEO_ID] (genres<=5, genre_threshold=10%, mood_threshold=0.5%, format=parent_child, overwrite=True, timeout=300s) ...
INFO    Essentia tags written for Song Title [VIDEO_ID] in 4.2s: GENRE=Electronic - Experimental; ...; MOOD=Relaxing; Meditative; Soundscape
```

`-v` adds the full tagger command, confidence-tag dumps, and
`Running Essentia CPU tagging on staged Opus for ... before publish` /
`Post-Essentia validation passed for ...`. The tagger's own per-track log is
kept at `<root>/.ytm-sync/essentia-logs/<video_id>/essentia_tagger_*.log`
(excluded from audio discovery); its stdout/stderr is captured and only
summarized in the failure message, so TensorFlow chatter does not flood the
console. `-q` still shows the failure `WARNING` and summary. Read-only runs
never invoke Essentia (nothing is published).

**Docker vs bare metal.** Compose/Docker needs no extra flags: rebuild the image
and new downloads are tagged; existing `.env` files keep working. The image
build downloads the models, so it needs network access. For bare metal,
install the CPU wheel and models and enable it explicitly:

```bash
pip install 'essentia-tensorflow==2.1b6.dev1389' mutagen numpy
# models land in ~/essentia_models (or use YTM_SYNC_ESSENTIA_MODEL_DIR):
HOME="$HOME" bash src/ytm_sync/vendor/essentia_tagger/download_models.sh
export YTM_SYNC_ESSENTIA_ENABLED=1      # or add to .env
```

`ffmpeg` must be on `PATH`. On unsupported platforms (non-x86_64 Linux or no
CPU wheel for the interpreter), leave tagging disabled or point
`YTM_SYNC_ESSENTIA_SCRIPT`/`YTM_SYNC_ESSENTIA_PYTHON` at an environment that
has Essentia installed. This feature only tags **new** audio published by
ytm-sync; to bulk-tag or retag the existing library, run your tagger manually
as before.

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
  verified real MIME type). When Essentia tagging is enabled, new tracks
  additionally carry `GENRE`, `MOOD`, `ESSENTIA_GENRE` and `ESSENTIA_MOOD`
  (see [Essentia CPU genre and mood tagging](#essentia-cpu-genre-and-mood-tagging-new-tracks));
  those tags are written in staging and are part of the final published file.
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
- active-on-host-bind + cold-in-library state (the simplification of the
  `database is locked` fix): a fresh container with a host bind at
  `/var/lib/ytm-sync` completed a writable run on a real Opus in a mounted
  library. The host bind held `<key>/state.sqlite3` + `<key>/locks/job.lock`;
  the library's `.ytm-sync/` held `runs/` **and the cold copy
  `state.sqlite3`** with no `-wal`/`-shm`/`-journal` and no locks. Both active
  and cold passed `PRAGMA quick_check` and carried the same legacy-import
  meta. A read-only fresh container with active state present left the library
  tree byte/mtime-identical and reported `ReplayGain up to date` with zero
  rsgain calls. The active host directory was then removed and the library
  (including its cold copy) mounted at a **new** container path `/verify/moved/lib`
  with a fresh empty host bind: read-only `sync` reported the restored ledger
  up to date and `inventory` reported `state: existing state database
  (in-memory snapshot)` while the new host directory remained empty (0
  entries) and the cold copy hash was unchanged; a writable run then
  bootstrapped active state under the new root key, logged
  `ReplayGain up to date`, and refreshed the cold copy — no rekey or named
  volume involved. The actual SMB/NFS/mergerfs `database is locked` condition
  from the live host was not reproduced in this environment; the working copy
  is now always a host-local bind directory, and the lock diagnostic hint is
  in place.
- console logging/verbosity: unit tests cover level resolution/defaults,
  env aliases, invalid env rejection (also with override flags), handler
  replacement and logger snapshot/restore, and flag parsing before/after the
  subcommand. Integration tests drive the real CLI through the full pipeline
  and check default INFO lines, `-v`/`--verbose` DEBUG details, `-q`/`--quiet`
  warning-only output, env overrides (valid and invalid), inventory text/JSON
  stdout purity with logs only on stderr, requeue and control flows, mirror
  failure ERROR lines/exits, read-only no-write logging, and absence of
  configured secrets in output. In the rebuilt Docker image with a temporary
  library, default `sync` printed timestamped INFO lines (`state created`
  under `/var/lib/ytm-sync`, ReplayGain plan/scan/complete, root finished,
  cold copy updated, run finished) to stdout with empty stderr; `-v`
  added DEBUG lines (job lock, active DB path, integrity, run record);
  `--quiet` (even with `YTM_SYNC_LOG_LEVEL=debug`) printed only the summary and
  `Done. exit=0`; `inventory --json` produced pure parseable JSON on stdout
  with the two audit INFO lines on stderr, and `--quiet` left stderr empty.
- post-root mirror stall fix/timeout and `forcron.sh` argument forwarding:
  unit tests record SQLite connections during a mirror and assert only the
  local active DB (read-only) and the local snapshot temp are opened — never a
  file under the library root — and block the final `os.replace` to prove the
  timeout raises at the `atomically replacing cold copy` stage with the active
  DB intact, then release the worker and check temp cleanup/eventual cold
  consistency. Integration tests run the real CLI with two roots and a 1s
  mirror budget (`YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS=1`), block only root A's
  cold rename, and verify root A exits as a mirror error
  (`cold state backup failed: ... timed out after 1s while atomically
  replacing cold copy`), the old cold A is unchanged while blocked, root B
  still processes/mirrors successfully, the run returns in about the timeout
  (no hang), and after release the worker cleans both temps without a late
  success log and cold A becomes consistent. Sync/control/requeue wiring of
  the configured timeout is asserted with a recording wrapper. `forcron.sh`
  forwarding is verified statically and at runtime with a temp script and fake
  `sudo`: `sync -v` reaches Docker as `... ytm-sync sync -v`, option ordering
  is preserved, default/no-arg still runs `sync`, and an invalid first argument
  (`-v sync`) is usage exit 2 without invoking sudo. The rebuilt Docker image
  with a temporary library logged the five `Cold mirror for /verify/lib: ...`
  stage lines in order, then the cold-updated line, with no temp/sidecar
  leftovers in either the library `.ytm-sync/` or active state directory.
  The actual OMV/SMB/mergerfs stall from the live host was not reproducible in
  this environment; the timeout/cancellation path was exercised by blocking
  the rename, and the new stage logs are intended to identify the exact
  stuck syscall/stage using the procedure above.
- Essentia CPU tagging of new tracks: unit tests cover config defaults/
  validation, command construction (manual-flag parity, overrides, no
  `--model-dir` when unset), runner kwargs/environment, readback/error/
  timeout/no-tag/write-error/preserve-existing paths. Integration tests (13
  new) inject a fake Essentia adapter and verify real sync/CLI behavior: one
  call per newly published track on the staged file and none on skipped READY
  or reused existing files; published bytes/`local_files` size+mtime (active
  and cold), ReplayGain ledger, playlist, log, run record and notification all
  reflect the post-Essentia file; disabled default changes nothing; an
  `EssentiaTaggingError` publishes nothing, records `RETRYABLE_FAILURE` with
  backoff and no in-run download retry, and after the delay a later pass
  redownloads/tags and publishes; corrupt/wrong-id post-tag validation and
  repeated failures stay retryable with no untagged audio; non-Essentia
  publish errors remain `LOCAL_FAILURE`; read-only never invokes Essentia;
  `-v` shows staging/publish debug lines and `-q` preserves the tagging
  warning. Dockerfile/vendor/.env/README/ARCHITECTURE are cross-checked.
  Live in the built CPU-only Docker image: the vendored tagger
  (`origin/copilot/create-wav-for-analysis` @ `d1749f4` script) converted a
  generated Opus to a temporary WAV via
  `ffmpeg`, analyzed it (model load + 3s clip ≈ 4s wall total) and wrote
  `GENRE=Electronic - Experimental; ...`, `MOOD=Relaxing; Meditative;
  Soundscape`, `ESSENTIA_GENRE=...`, `ESSENTIA_MOOD=...`, preserving
  TITLE/ARTIST/ALBUM. With the fork's upstream `main` (`ff03317`) the same
  Opus failed with `AudioLoader: Unsupported codec!`, which is why the
  conversion branch is vendored. A real `PublishService.publish` run inside the
  image (real ffmpeg encode, base mutagen tags, real Essentia CPU subprocess,
  real audio validation and atomic publish) produced a final file whose
  `local_files.size_bytes` and `mtime_ns` exactly matched the published
  inode, with base `GENRE=Pop` replaced by Essentia genres and all Essentia
  tags present alongside `youtube_id`. Not exercised live: a full YouTube
  download + tag run against the production library, real rsgain after
  Essentia tags (fake-rsgain integration tests cover ledger/playlist order;
  rsgain normally preserves non-ReplayGain Vorbis comments), and actual
  per-track CPU timing on full-length music (the tagger repo documents
  ~5–15s/track plus model load).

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
- **State location (active host bind + cold library copy):** the Compose
  worker keeps the active SQLite DB and locks on the host project's `./state`
  directory (bind-mounted at `/var/lib/ytm-sync`; image defaults
  `YTM_SYNC_STATE_DIR` there), not on the music mounts. After each mutating
  command it writes a standalone cold copy into the library at
  `<root>/.ytm-sync/state.sqlite3`. On a fresh deployment, or after the first
  failed initialisation, the first writable run creates active state (or
  bootstraps from a valid cold copy) and imports legacy `downloaded.txt`;
  empty/stale files from failed attempts are ignored or reported clearly and
  can be removed. Bare-metal runs without `YTM_SYNC_STATE_DIR` keep the single
  in-library DB. **Migrating from the earlier named-volume layout:** that
  volume's active DBs were not mirrored to cold copies. Before switching,
  either copy each `<volume>/<root-key>/state.sqlite3` into the new host
  `./state/<same-key>/` directory (same root-key for `/music` and
  `/emma_music`), or let the new layout start fresh and import
  `downloaded.txt`. If an earlier run already wrote a clean root-local
  `<root>/.ytm-sync/state.sqlite3` (no non-empty `-wal`), it is already at the
  cold path and will be bootstrapped automatically. The old
  `ytm-sync-state` named volume can be removed once you no longer need it
  (`docker volume rm <project>_ytm-sync-state`); nothing in the new layout
  uses it.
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
