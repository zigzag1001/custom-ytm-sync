# YouTube Music Library Sync — Rewrite Requirements and Architecture Recommendations

This document has two parts:

1. **Requirements** — the behavioural contract of the active project, excluding unused and unfinished features. `MUST` is required; `SHOULD` is a reliability expectation the current code only partially satisfies.
2. **Architecture recommendations** — how a rewrite should be structured to meet that contract more reliably. These may replace internal mechanisms such as the text archive and are not additional user-facing features.

---

# Part 1 — Requirements

## 1. Purpose

- Synchronize audio from configured YouTube Music sources into one or more self-hosted music library directories.
- Run unattended on a schedule and safely repeat without duplicating downloads.
- Organize output by artist and album with embedded metadata and cover art.
- Export subscribed playlists as portable M3U8 files in source order.
- Apply ReplayGain and validate archive state after each download pass.
- Support deleting tracks and triggering synchronization through Navidrome playlists.

## 2. Configuration

- Configuration is supplied through environment variables or `.env`; secrets are not committed.
- `OUTPUT_DIRS` is an ordered whitespace-separated list of library roots. Each root has its own archive, playlists, logs, and temporary files.
- Each root may contain `urls.txt` with one YouTube Music URL per line. Blank lines and lines beginning with `#` are ignored.
- A root without `urls.txt` skips downloading but still runs ReplayGain and archive validation.
- MusicBrainz enrichment is enabled unless `YTDL_NO_MUSICBRAINZ=1`. `MUSICBRAINZ_CONTACT` identifies the client in MusicBrainz requests.
- YouTube access supports optional cookies via `YTDL_COOKIES`, an optional manual token via `YTDL_PO_TOKEN`, and an optional provider URL via `YTDL_BGUTIL_URL` (default `http://bgutil-provider:4416`).
- ntfy configuration includes the topic URL and optional HTTP basic-auth username/password.
- Navidrome configuration includes API URL, user, password, salt, API version, and client name.

## 3. Source processing and downloads

- Accept individual tracks and playlists/albums.
- Inspect playlists in flat mode first to obtain title, ID, and ordered video IDs without fully resolving every entry.
- Skip entries whose video IDs are already archived, including unavailable entries, before fully resolving them.
- Fully resolve and download only new playlist entries.
- Download using `yt-dlp` at the best available audio quality and convert to Opus.
- Save thumbnails and info JSON temporarily as needed and remove them after processing.
- Keep all intermediate files under the root's temporary download directory.
- Prefer metadata from the downloaded entry; optionally enrich it through MusicBrainz.

## 4. Track identity and incremental state

- Each root maintains `downloaded.txt`, mapping YouTube video IDs to relative file paths.
- A nonempty path means the track exists locally. `UNAVAILABLE` marks a permanently unavailable video. Bare legacy IDs must remain valid.
- Tracks are skipped when their video ID is archived. Identity is the YouTube video ID, not merely artist/title.
- Existing library files not added by the tool can be backfilled into the archive when an embedded YouTube ID is discoverable.
- Before download, existing files under the same primary artist folder may be reused to avoid duplicates across album-name changes. Matching must not equate distinct recordings that merely share a title or filename.
- Permanently unavailable errors — private, removed, terminated, age-restricted, members-only, premium-only, unavailable, etc. — are recorded as `UNAVAILABLE` so they are not retried every run.
- Transient failures are not archived as completed and may be retried.
- Archive paths and existence must be reconciled consistently before downloads and playlist generation so deleted or moved files do not produce incorrect skips or broken playlists.
- A track is only recorded as fully synchronized once its destination file has been moved and tagged successfully.

## 5. Library layout and naming

Generated tracks use:

```text
<primary artist>/<album>/<all artists> - <title>.opus
```

- Primary artist is the first credited artist; multiple artists are joined with `", "`.
- Missing artist, album, or title values produce safe nonempty fallbacks.
- Track title cleaning removes YouTube-only noise: featuring/production credits, official video/audio/lyric/visualizer labels, quality labels, remaster/reissue/anniversary/deluxe/special/limited edition labels, bonus-track, explicit, clean-version, radio-edit, and single-version labels.
- A leading artist prefix followed by `-`, `–`, or `—` is stripped when it matches a credited artist or their comma-joined combination.
- Filesystem components are Unicode-normalized, sanitized of invalid/control characters, and stripped/collapsed to safe path names.

## 6. Metadata and artwork

Each generated Opus file is tagged with all available fields:

- **Core:** title, artist(s), album, album artist, date/year, track number, disc number, genres, source URL as comment, and description.
- **YouTube provenance:** video ID, channel ID, playlist ID, view count, and like count.
- **Enrichment:** MusicBrainz recording ID, release ID and artist IDs, ISRC, label, catalog number, and genres.

MusicBrainz behaviour:

- Query using title, primary artist, and album when already present.
- Prefer official releases and select release metadata deterministically.
- Use the preferred release's album title, date, label, catalog number, release ID, and artist IDs where applicable.
- Fill missing metadata and genres without attaching information from unrelated recordings or silently overwriting valid source fields.
- Recording-level genres may be supplemented from the release group's popular tags when absent.
- Throttle requests between queries.
- Failure or no match must not prevent saving the track with YouTube metadata.

Artwork:

- Fetch front cover art from the Cover Art Archive when a MusicBrainz release ID is available.
- Otherwise use the YouTube thumbnail, center-cropped to a square JPEG.
- Embed the artwork in the Opus file.

## 7. Playlist export

- Every processed playlist/album produces an extended M3U8 under `<root>/playlists/`.
- Preserve the source's track order.
- Include only tracks with a known local file; omit unavailable, missing, or not-yet-downloaded tracks.
- Reference tracks by paths relative to the playlist directory so the library tree can be moved intact.
- Include `#EXTINF` with duration and artist/title display text read from tags where possible.
- Regenerate the playlist even when no new tracks were downloaded, reflecting the complete archived state of that playlist.

## 8. Post-download maintenance

For each configured existing root:

- Apply ReplayGain using `rsgain easy -p no_album -S <root>`.
- Validate `downloaded.txt` against the filesystem and remove entries whose recorded files are missing.
- Preserve `UNAVAILABLE` entries and legacy entries without paths.
- Before rewriting a pruned archive, write a timestamped backup and retain at most five backups.
- ReplayGain or archive failure in one root should not prevent processing later roots.

## 9. Logs and notifications

- Each download pass rotates the root's `current.log` to `last.log` and starts a fresh timestamped `current.log`, retaining two session logs.
- Each newly saved track is appended with artists, title, album, video ID, and destination path.
- After a pass with new songs, send an ntfy notification stating the count and listing up to five numbered tracks, followed by “and N more” when needed.
- Send no summary when nothing new was downloaded.
- On an unhandled exception, attempt to notify via ntfy with error details.
- Notification failure should not abort downloads, ReplayGain, or archive maintenance.

## 10. Navidrome/Subsonic control job

A separate scheduled entry point polls Navidrome through its Subsonic REST API using token authentication: `md5(password + salt)`, sent with username, salt, token, API version, client name, and JSON format.

Control playlists:

- **`spoticheck`:** when it contains entries, clear them and run the downloader. Clearing should happen only when handling succeeds, and a sync should not be duplicated by a simultaneous forced run.
- **`del`:** delete each listed local audio file and remove its corresponding entry from the Navidrome playlist. Send an ntfy “Deleted Songs” report with count and deleted paths, noting failures.
- Deletion must operate by playlist entry identity, not by repeatedly removing index zero. Missing files or failed API removals must not remove or delete the wrong track.
- Delete the local file only after its playlist entry is successfully removed.
- Map Navidrome-reported paths to local container paths. The deployed setup maps the reported `/music/org/...` tree to `/music/...` inside the worker; this should be configurable.
- Handle deletion persistently: deleted tracks should not be resurrected by stale archive state or a later sync while still present in a subscribed source.
- An optional `--forcesync` flag runs the downloader immediately.

## 11. Deployment

- Run on Python 3.12 in Docker with `ffmpeg`, `rsgain`, and Deno available.
- Python dependencies: `yt-dlp[default]`, `bgutil-ytdlp-pot-provider`, `mutagen`, `musicbrainzngs`, `requests`, `python-dotenv`, Pillow, and RapidFuzz.
- Run a bgutil token-provider container on the shared external Docker network; the downloader depends on it.
- Run the worker as UID/GID `1000:1000`, mounting application code, `.env`, the original music library, and the additional user library into the container.
- Two scheduled commands: one runs the downloader directly; the other runs the Navidrome control script.
- Both use `docker compose run --rm` with the shared provider configuration.

---

# Part 2 — Architectural Recommendations

The current project is a small set of scripts sharing mutable text files and calling each other through `import dl` / `dl.main()`. The rewrite does not need microservices. A **modular monolith with one deployable image, explicit commands, a real state store, and isolated adapters** is enough. The priorities below are ordered by how much trouble they prevent.

## 1. Replace the text archive with transactional per-library state

`downloaded.txt` currently serves as dedupe index, path index, unavailable marker, playlist lookup, and backup subject. `subsonic_reqs.py` changes files behind its back, and two cron jobs can run concurrently. This is the root of several synchronization bugs.

Use a small database per library root, preferably SQLite with WAL mode, foreign keys, and short explicit transactions. It can live in a hidden control directory such as `<root>/.ytm-sync/state.sqlite3`. The database is internal; the requirements for archive maintenance become requirements for keeping this state consistent.

It should represent distinct concepts rather than overloading one row mapping:

- **Library item:** `(library_id, video_id)` identity and the latest state, such as `ready`, `unavailable`, `retryable_failure`, or `tombstoned`.
- **Local file:** the relative path, format, size, tagging/artwork completion time, and optionally a hash or mtime. A published item must have exactly one authoritative path.
- **Source subscription:** a subscribed track URL or YouTube playlist/album, its stable YouTube ID, title, URL, and configuration.
- **Source snapshot membership:** `(source_id, position, video_id)` for the last successful listing. This preserves order independently of which tracks are downloaded and lets any playlist be regenerated without re-fetching when only local state changed.
- **Deletion/tombstone:** explicit user intent to keep a video out of a library, separate from a file that is merely missing.
- **Pending control work:** sync requests and pending playlist removals/cleanup.

Use constraints: one file path per published item and per `(library_id, video_id)`, valid state values, nonempty paths, and explicit nullable fields. Migrations should be simple versioned SQL scripts or equivalent.

A database is preferable to an atomically rewritten JSON index here because it provides cross-process locking, indexes, transactions, and room for retry/bookkeeping without inventing custom file-locking protocols. The sync job and control job may both touch the same root, so they should use the same store and a per-root job lock.

## 2. Separate durable deletion intent from missing files

The current flow treats a missing file as stale metadata, prunes it, and consequently makes the video eligible for download again. That conflicts with the goal of Navidrome `del` deletions sticking while a subscribed playlist still contains the track.

Model these separately:

- A **missing but not deleted** file is an integrity problem: it may be a transient mount problem or an accidental local loss. Mark it missing, do not silently claim it is available, omit it from playlists, and let a recovery/repair step restore it.
- A **tombstoned** item is intentional. Automatic sync must not download it again, playlist export must omit it, and archive reconciliation must not erase the tombstone merely because the file is gone.

Tombstones should be scoped to a library and video ID. Provide an explicit way for the user to clear one or intentionally resubscribe it. Decide this policy before coding: whether removing and re-adding a source clears a tombstone should be explicit, not an accident of whether a stale ID happened to survive one run.

## 3. Make publishing atomic and commit state in the right order

The current downloader moves a file into the library, records it as complete, and only then attempts tagging. A crash or tagging failure leaves a file that looks synchronized but is incomplete.

Use a per-track state machine and stage all work outside the visible library tree, for example under `.ytm-sync/work/<run-id>/<video-id>/`:

1. Download and extract audio into the staging directory.
2. Obtain and validate all metadata and artwork there.
3. Encode/tag the final Opus file in staging, including embedded artwork.
4. Move it into its final path with an atomic same-filesystem rename. Never overwrite a different video's file.
5. Commit the `ready` state and path in the database.
6. Generate/update affected M3U8 files.
7. Run maintenance and reporting.

Only step 5 marks the track complete. Interrupted staging is harmless and can be discarded. If the process crashes after step 4 but before step 5, startup recovery should either find the unpublished file from an operation journal or read its embedded YouTube ID and finalize the record. Avoid scanning every audio file on every run merely to reconstruct state; keep a lightweight reconciliation/repair path.

Choose a collision policy for two distinct videos that normalize to the same destination filename. They must both be retained, using a deterministic suffix or disambiguator, while repeating the same video must resolve to the same path. Freeze the published path once chosen; later metadata edits should not silently move an existing file unless an explicit reorganize operation is requested.

## 4. Model the synchronization pipeline explicitly

A sync run should be an orchestrated sequence of small stages with persisted or returned results, not one large function containing downloads, retries, tagging, playlists, notifications, and maintenance.

Suggested flow per root under a lock:

1. Validate configuration and open state.
2. Register/refresh source snapshots from `urls.txt` and the Navidrome trigger queue.
3. Reconcile existing state with the filesystem and adopt eligible legacy files.
4. Plan tracks to download, tracks to skip, retryable failures, and unavailable/tombstoned entries.
5. Process each planned track independently through staging and publishing.
6. Regenerate M3U8 files from the updated snapshots and committed local files.
7. Run ReplayGain and database integrity checks as independent maintenance tasks.
8. Produce a run summary and send notifications.

Each track result should be a typed outcome rather than parsed console text: saved, already present, unavailable with reason, retryable failure with category, or skipped due to policy. A per-track failure must not abort unrelated tracks. A root-level failure must not abort later roots. Maintenance should run best-effort even when some downloads failed, with its own status recorded in the run summary.

Avoid calling yt-dlp's download method a second time on a URL that was already resolved if a single-pass flow can supply the resolved info; reconcile duplicate requests deliberately.

## 5. Classify failures instead of relying on error strings from one library

With `ignoreerrors=True`, yt-dlp can swallow failures without raising, so the current "permanent error" detection is unreliable. The download adapter should own yt-dlp's options and report structured outcomes, using explicit hooks, return codes, extractor error types/availability fields where dependable, and controlled error-message classification only as a fallback.

Distinguish at least:

- **Permanently unavailable:** record the unavailable state and avoid frequent retries. Allow an explicit recheck or periodic recheck because availability can change.
- **Transient/external:** rate limits, network loss, token/provider outages, timeouts, temporary server errors. Retry with bounded attempts, exponential backoff with jitter, and persisted `next_retry_at` / attempt count.
- **Local failure:** disk full, permissions, rename/tag failure. Do not mark the track complete; surface it for repair rather than sending it through YouTube retry logic.

Use explicit timeouts for every external operation. Do not let one stalled HTTP request hang a cron run indefinitely.

## 6. Define metadata precedence and keep provenance

The current MusicBrainz post-processing mixes source metadata and enrichment in one mutable dictionary, which makes accidental overwrites easy. Use immutable/raw source metadata plus a resolved metadata object with an explicit field-level precedence policy.

For example: YouTube-sourced title and credited artists are authoritative; existing album and date are preserved unless policy says otherwise; MusicBrainz fills missing fields and supplies identifiers, labels, genres, and canonical artwork. Whatever precedence is chosen, encode it in one policy function and test it. Record where important fields came from (YouTube, MusicBrainz, fallback) so changes are explainable.

Improve MusicBrainz matching while keeping it an optional enrichment step:

- Score candidates rather than taking the first result with any official release. Require a confidence threshold before applying album/release-derived fields.
- Select releases through one pure, deterministic policy that respects official status, worldwide/US priority, and release-event countries. Do not let API ordering decide.
- Keep the selected recording's releases associated with that recording; never use a loop's leftover list for genre fallback.
- Only overwrite a field when the match is sufficiently strong and the policy permits it; otherwise leave the raw source value and omit uncertain enrichment.
- Rate limiting belongs in a MusicBrainz adapter shared by recording and release-group queries. Passing the contact identity is part of the client contract.

Treat artwork the same way: record its source, verify the actual content type, and embed artwork in staging before publishing.

## 7. Keep domain rules pure and adapters thin

A practical layout for the current size is:

```text
src/ytm_sync/
  cli.py                 # command entry points
  config.py              # typed configuration and validation
  domain/
    models.py            # Track, Source, LibraryItem, outcomes, metadata
    naming.py            # title cleaning, artist extraction, sanitization
    metadata.py          # precedence and merge policy
    release_policy.py    # deterministic MusicBrainz release selection
    state_machine.py     # allowed transitions, tombstone/retry rules
  services/
    sync.py              # orchestration/planning
    publish.py           # staging -> tagged file -> atomic publish
    playlists.py         # derive M3U8 from snapshot + local files
    maintenance.py       # ReplayGain and integrity reconciliation
    controls.py          # Navidrome trigger/delete semantics
  adapters/
    state.py             # SQLite implementation
    ytmusic.py           # yt-dlp and provider/cookies
    musicbrainz.py       # MB API, rate limit and contact UA
    coverart.py
    rsgain.py
    subsonic.py
    notifier.py
```

This is a boundary map, not a demand for dozens of files or abstract base classes. Use small functions plus a few `Protocol`-style interfaces only where they enable fakes for tests. Pure naming, merge, release-selection, and state-transition rules are especially valuable to isolate: they are deterministic and currently contain bugs that are hard to test inside the monolith.

The application core should not read environment variables, invoke subprocesses, make HTTP requests, or import one entry-point script from another. Inject a typed config and adapters. Both cron jobs should invoke explicit service commands through the same installed package/image.

## 8. Make Navidrome controls a reliable command workflow

Split the control job into clear steps:

1. Fetch playlists and parse entries into typed objects.
2. For a sync trigger, validate and durably record one requested sync, consume the queue entry atomically, and let the sync worker deduplicate requests. Under the per-root lock, a queued trigger plus `--forcesync` produces at most one sync execution.
3. For deletions, validate each entry against configured root/path mappings before changing anything. Resolve the final absolute path, reject it if it escapes the library root, and only delete regular audio files inside that root; do not follow arbitrary server-provided paths or unsafe symlinks.
4. Remove playlist entries using their actual server identity. If the Subsonic API only supports removal by index, use a freshly fetched snapshot and remove the correct indices in descending order (or re-fetch after each mutation). Validate both HTTP success and Subsonic's JSON `status`; never continue with `index 0` against a stale snapshot.
5. Only after the server acknowledges removal, move the local file atomically to quarantine/trash and mark the tombstone. Quarantine is safer than immediate unlink and gives cleanup/retry options if the local step fails.
6. Send the deletion digest as best effort.

Use an HTTP session with timeouts. Model the Subsonic response envelope explicitly so API-level errors cannot look like success. Path mapping such as Navidrome `/music/org` to worker `/music` must be configuration, not a constant in code.

## 9. Decouple notifications and make observability structured

Notifications are reporting, not part of synchronization correctness. Wrap the ntfy adapter so it has a timeout, checks HTTP status, logs failures, and never raises into the core pipeline. A failed first notification must not trigger a second failing notification from the top-level exception handler. If reliable delivery matters, write notification intents to an outbox in state and retry them separately; the summary content can be regenerated from the run record.

Keep the existing human-readable `current.log` / `last.log` compatibility if desired, but emit structured per-run records alongside it: run ID, root, source, video ID, stage, outcome, duration, retry classification, and counts. Redact cookies, tokens, passwords, and salts. Exit codes should distinguish success, partial per-track failure, maintenance failure, and fatal configuration errors; cron monitoring can then act on them. A summary should make skipped, unavailable, failed, and tombstoned states visibly different.

## 10. Use typed validated configuration and isolate roots

Parse environment variables into a typed config at startup. Validate required values, URL shapes, timeout ranges, and directories before work starts. Do not silently fall through after logging that a root is missing and then invoke a checked subprocess on it.

Preserve `.env` and environment compatibility for deployment, but keep secrets as a separate injected concern from library/source configuration. Each root should have independent settings for path mapping, source list, state, logging, and notification destination where needed. An invalid/missing root should be reported as that root's failure and must not prevent valid roots from running. Prefer structured configuration for non-secret per-root options rather than ever-growing environment variables.

## 11. Define a migration and test strategy before rewriting

### Migration

- Import `downloaded.txt` into the state store. Preserve `UNAVAILABLE`, bare legacy IDs, and relative paths; validate paths against disk.
- Adopt existing Opus files via embedded YouTube IDs. Do not re-download or unnecessarily retag already valid files.
- Keep the current destination paths and M3U8 output contract stable during migration. If tombstone semantics require a one-time decision for already-deleted tracks, there is no historical intent to infer; start with an empty tombstone set and document that.
- Provide a dry-run/inventory comparison mode so old and new planners can be compared on a copy of a real library before switching cron jobs.

### Tests

- Unit-test naming/title cleaning, path sanitization, metadata precedence, release selection, retry classification, tombstone rules, and state transitions with table-driven cases. Include the failure cases identified in the audit: same-titled tracks on different albums, incomplete MusicBrainz matches, suffix noise, unusual filenames, and long names.
- Build services against in-memory/fake adapters and temporary library directories. Do not call YouTube, MusicBrainz, Navidrome, ntfy, or rsgain in unit tests.
- Add integration tests with fake external commands/HTTP servers for crash recovery, staging cleanup, atomic publish collisions, multiple roots, one root failing, playlist regeneration after deletion/move, and deletion queues containing missing files or API failures.
- Test migration from representative legacy archives and tagged files. Keep a few opt-in live smoke tests for yt-dlp/provider compatibility; pin compatible versions of the downloader plugin and provider container.

## Recommended priority

1. **State and deletion model** — per-library transactional state, separate tombstones/missing state, atomic publishing, commit-after-success.
2. **Concurrency and controls** — per-root locks, durable trigger handling, identity-correct deletion with path confinement and API validation.
3. **Domain boundaries and metadata policy** — pure naming/metadata/release-selection functions, typed track outcomes, reliable failure classification.
4. **Config, notifications, tests, and migration** — isolate roots and external integrations, structured observability, comprehensive fake-driven tests, then cut over from the old cron commands.

This order addresses the correctness problems that lose tracks, resurrect deleted tracks, or leave inconsistent libraries before polishing structure.
