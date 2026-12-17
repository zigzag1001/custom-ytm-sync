"""Staging -> tagging -> atomic publish -> durable commit.

This is the only module that puts a downloaded track into the visible library.
It stages everything under ``<root>/.ytm-sync/work`` and never overwrites a
file belonging to another video or an untracked file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Any

from ..adapters.fs import WriteGate
from ..adapters.state import StateStore
from ..domain import naming
from ..errors import EssentiaTaggingError, ReadOnlyViolation
from ..models import (
    ARTWORK_SOURCE_NONE,
    AudioInfo,
    LocalFile,
    ResolvedMetadata,
)
from ..timeutil import utc_now

logger = logging.getLogger("ytm_sync.publish")

MAX_COLLISION_ATTEMPTS = 1000


class PublishError(RuntimeError):
    """A local publish failure.  Never marks the track ready."""


class DestinationCollision(PublishError):
    """The chosen destination was occupied by a different or unknown file."""


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    video_id: str
    relative_path: str
    status: str  # finalized | would_finalize | discarded | would_discard | collision | invalid_journal
    local_file: LocalFile | None = None


@dataclass(frozen=True, slots=True)
class PublishResult:
    local_file: LocalFile
    relative_path: str
    existing_file_reused: bool = False


def is_safe_relative_path(relative_path: str) -> bool:
    """True for a nonempty POSIX relative path with no traversal/absolute parts."""

    if not relative_path or "\x00" in relative_path:
        return False
    if relative_path.startswith("/") or "\\" in relative_path:
        return False
    if len(relative_path) >= 2 and relative_path[1] == ":":
        return False
    parts = relative_path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return False
    return True


def _absolute_under(root: Path, relative_path: str) -> Path:
    if not is_safe_relative_path(relative_path):
        raise PublishError(f"unsafe relative destination path: {relative_path!r}")
    return root.joinpath(*relative_path.split("/"))


class PublishService:
    """Owns the publish journal and the tag-before-publish pipeline for one root."""

    def __init__(
        self,
        root: Path,
        store: StateStore,
        gate: WriteGate,
        *,
        run_id: str,
        clock: Callable[[], datetime] = utc_now,
        encoder: Callable[..., None] | None = None,
        tagger: Callable[..., None] | None = None,
        artwork_resolver: Any | None = None,
        audio_info: Callable[[Path], AudioInfo] | None = None,
        essentia_tagger: Any | None = None,
        ffmpeg_bin: str = "ffmpeg",
        ffmpeg_timeout: float = 180.0,
        http_timeout: float = 15.0,
        user_agent: str = "ytm-sync/0.1.0",
    ) -> None:
        if encoder is None:
            from ..adapters.audio import encode_opus as encoder  # type: ignore[no-redef]
        if tagger is None:
            from ..adapters.audio import tag_opus as tagger  # type: ignore[no-redef]
        if audio_info is None:
            from ..adapters.audio import read_audio_info as audio_info  # type: ignore[no-redef]
        if artwork_resolver is None:
            from ..adapters.artwork import ArtworkResolver as _ArtworkResolver

            artwork_resolver = _ArtworkResolver(timeout=http_timeout, user_agent=user_agent)
        self.root = root
        self.store = store
        self.gate = gate
        self.run_id = run_id
        self.clock = clock
        self.encoder = encoder
        self.tagger = tagger
        self.artwork_resolver = artwork_resolver
        self.audio_info = audio_info
        # Optional content classifier (Essentia CPU) run on the staged Opus
        # after base tags and before the atomic publish.  None disables it.
        self.essentia_tagger = essentia_tagger
        self.ffmpeg_bin = ffmpeg_bin
        self.ffmpeg_timeout = ffmpeg_timeout

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------
    def recover(self) -> list[RecoveryResult]:
        """Finalize or discard journaled publishes left by a crash.

        A destination file is only finalized when it is a regular non-symlink
        file whose embedded ``youtube_id`` matches the journal.  Anything else
        is never claimed or overwritten.  In persistent read-only mode this
        only reports; in in-memory read-only simulation it may update memory.
        """

        results: list[RecoveryResult] = []
        now = self.clock()
        for entry in self.store.list_publish_journal():
            video_id = entry.video_id
            rel = entry.relative_path
            item = self.store.get_item(video_id)
            if self.store.get_tombstone(video_id) is not None or (
                item is not None and item.state.value == "tombstoned"
            ):
                # Explicit deletion intent always wins; never resurrect a
                # tombstoned item from a crash journal.  Leave any physical file
                # for pending deletion cleanup / quarantine.
                if self.store.writable:
                    self.store.delete_publish_journal(video_id)
                results.append(RecoveryResult(video_id, rel, "tombstoned"))
                continue
            if not is_safe_relative_path(rel):
                if self.store.writable:
                    self.store.delete_publish_journal(video_id)
                results.append(RecoveryResult(video_id, rel, "invalid_journal"))
                continue
            dest = self.root.joinpath(*rel.split("/"))
            if dest.exists() or dest.is_symlink():
                if dest.is_symlink() or not dest.is_file():
                    if self.store.writable:
                        self.store.delete_publish_journal(video_id)
                    results.append(RecoveryResult(video_id, rel, "collision"))
                    continue
                info = self.audio_info(dest)
                if info.readable and info.youtube_id == video_id:
                    local_file = self._local_file_from_existing(video_id, rel, dest, info)
                    if self.store.writable:
                        self.store.record_ready(video_id, local_file, now=now, delete_journal=True)
                        results.append(RecoveryResult(video_id, rel, "finalized", local_file))
                    else:
                        results.append(RecoveryResult(video_id, rel, "would_finalize", local_file))
                else:
                    # A foreign or unreadable file sits at the journaled path.
                    # Never overwrite or claim it.
                    if self.store.writable:
                        self.store.delete_publish_journal(video_id)
                        item = self.store.get_item(video_id)
                        if item is not None and item.state.value == "ready":
                            self.store.record_missing(video_id, now=now)
                    results.append(RecoveryResult(video_id, rel, "collision"))
            else:
                if self.store.writable:
                    self.store.delete_publish_journal(video_id)
                    item = self.store.get_item(video_id)
                    if item is not None and item.state.value == "ready":
                        self.store.record_missing(video_id, now=now)
                    results.append(RecoveryResult(video_id, rel, "discarded"))
                else:
                    results.append(RecoveryResult(video_id, rel, "would_discard"))
        return results

    # ------------------------------------------------------------------
    # Destination resolution
    # ------------------------------------------------------------------
    def _local_file_from_existing(
        self,
        video_id: str,
        relative_path: str,
        dest: Path,
        info: AudioInfo,
    ) -> LocalFile:
        stat = dest.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
        existing = self.store.get_local_file(video_id)
        artwork_embedded = bool(info.has_artwork)
        if existing is not None and existing.artwork_source:
            artwork_source = existing.artwork_source
        elif artwork_embedded:
            artwork_source = "embedded_existing"
        else:
            artwork_source = ARTWORK_SOURCE_NONE
        return LocalFile(
            video_id=video_id,
            relative_path=relative_path,
            format=dest.suffix.lower().lstrip(".") or "opus",
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            tagged_at=mtime,
            artwork_embedded=artwork_embedded,
            artwork_source=artwork_source,
            published_at=mtime,
        )

    def _choose_destination(
        self, video_id: str, metadata: ResolvedMetadata
    ) -> tuple[str, bool]:
        """Return (relative_path, existing_file_reused).

        Frozen paths are kept for existing local_files rows.  New tracks get
        the preferred path or a deterministic `` (n)`` suffix if the preferred
        path is reserved or occupied.  A file whose embedded youtube_id already
        matches is reused instead of overwritten; every other existing file is
        an occupant that must not be touched.
        """

        reserved = {lf.relative_path: lf.video_id for lf in self.store.list_local_files()}
        existing_local = self.store.get_local_file(video_id)

        if existing_local is not None:
            rel = existing_local.relative_path
            if not is_safe_relative_path(rel):
                raise PublishError(f"frozen destination path is unsafe: {rel!r}")
            dest = self.root.joinpath(*rel.split("/"))
            if not dest.exists() and not dest.is_symlink():
                return rel, False
            if dest.is_symlink() or not dest.is_file():
                raise DestinationCollision(
                    f"frozen destination is occupied by a non-regular file: {rel}"
                )
            info = self.audio_info(dest)
            if info.readable and info.youtube_id == video_id:
                return rel, True
            raise DestinationCollision(
                f"frozen destination is occupied by another or unknown file: {rel}"
            )

        base = naming.build_relative_path(metadata.title, metadata.album, metadata.artists)
        for attempt in range(1, MAX_COLLISION_ATTEMPTS + 1):
            rel = base if attempt == 1 else naming.with_collision_suffix(base, attempt)
            if not is_safe_relative_path(rel):
                raise PublishError(f"generated destination path is unsafe: {rel!r}")
            owner = reserved.get(rel)
            if owner is not None and owner != video_id:
                continue
            dest = self.root.joinpath(*rel.split("/"))
            if not dest.exists() and not dest.is_symlink():
                return rel, False
            if dest.is_symlink() or not dest.is_file():
                continue
            info = self.audio_info(dest)
            if info.readable and info.youtube_id == video_id:
                return rel, True
            # Occupied by a different or unknown file: never overwrite it.
        raise PublishError(
            f"could not find a free destination for {video_id} after {MAX_COLLISION_ATTEMPTS} attempts"
        )

    # ------------------------------------------------------------------
    # Publish
    # ------------------------------------------------------------------
    def publish(
        self,
        *,
        video_id: str,
        staging_dir: Path,
        raw_audio_path: Path,
        metadata: ResolvedMetadata,
        thumbnail_path: Path | None = None,
        thumbnail_url: str | None = None,
    ) -> PublishResult:
        """Encode, tag, artwork, atomically publish and commit one staged track."""

        if self.store.read_only or not self.store.writable:
            raise ReadOnlyViolation("publish is not available in read-only mode")
        if not video_id:
            raise PublishError("cannot publish a track without a video id")
        if not raw_audio_path.is_file():
            raise PublishError(f"downloaded audio is missing: {raw_audio_path}")
        if not staging_dir.is_dir():
            raise PublishError(f"staging directory is missing: {staging_dir}")

        self.gate.ensure_write("publish track", staging_dir)
        encoded = staging_dir / "ytm-sync-staged.opus"

        # 1-2. Transcode and obtain artwork while everything is still staged.
        logger.info("Encoding Opus: %s (%s)", video_id, raw_audio_path.name)
        try:
            self.encoder(
                raw_audio_path,
                encoded,
                ffmpeg_bin=self.ffmpeg_bin,
                timeout=self.ffmpeg_timeout,
            )
        except Exception as exc:
            raise PublishError(f"Opus encode failed: {exc}") from exc
        if not encoded.is_file():
            raise PublishError("Opus encode produced no output file")
        logger.debug(
            "Opus encode complete: %s (%d bytes)",
            video_id,
            encoded.stat().st_size,
        )

        artwork = None
        logger.debug(
            "Resolving artwork: %s (MB release=%s, thumbnail=%s)",
            video_id,
            metadata.mb_release_id or "none",
            "yes" if thumbnail_path is not None else ("url" if thumbnail_url else "none"),
        )
        try:
            artwork = self.artwork_resolver.resolve(
                thumbnail_path=thumbnail_path,
                thumbnail_url=thumbnail_url,
                mb_release_id=metadata.mb_release_id,
            )
        except Exception as exc:  # resolver should not raise; never fail a save on art
            logger.warning("artwork resolution failed for %s: %s", video_id, exc)
            artwork = None

        # 3. Tag and validate in staging.
        logger.info("Tagging and validating staged Opus: %s", video_id)
        try:
            self.tagger(encoded, metadata, artwork)
        except Exception as exc:
            raise PublishError(f"tagging staged Opus failed: {exc}") from exc
        staged_info = self.audio_info(encoded)
        if not staged_info.readable or staged_info.youtube_id != video_id:
            raise PublishError(
                f"staged Opus failed validation (readable={staged_info.readable}, "
                f"embedded id={staged_info.youtube_id!r})"
            )
        logger.debug("Tag validation passed for %s", video_id)

        now = self.clock()

        # 4. Pick a destination without touching existing files yet.
        try:
            relative_path, reuse_existing = self._choose_destination(video_id, metadata)
        except PublishError:
            raise
        except Exception as exc:
            raise PublishError(f"destination resolution failed: {exc}") from exc
        dest = _absolute_under(self.root, relative_path)

        if reuse_existing:
            info = self.audio_info(dest)
            local_file = self._local_file_from_existing(video_id, relative_path, dest, info)
            self.store.record_ready(video_id, local_file, now=now, delete_journal=False)
            logger.info(
                "Reusing existing complete file for %s: %s", video_id, relative_path
            )
            return PublishResult(local_file, relative_path, existing_file_reused=True)

        # 4b. Optional Essentia CPU content tagging of the *staged* Opus.
        #     It runs after base metadata/artwork tagging and before the
        #     write-ahead journal / atomic publish, so the published inode
        #     already contains the final GENRE/MOOD/ESSENTIA_* tags.  The
        #     recorded size/mtime, playlists and ReplayGain ledger therefore
        #     all see the final file, and no post-publish in-place rewrite is
        #     needed.  Staged-only: existing reused files are never touched.
        if self.essentia_tagger is not None:
            logger.debug(
                "Running Essentia CPU tagging on staged Opus for %s before publish",
                video_id,
            )
            self.essentia_tagger.tag(
                encoded,
                root=self.root,
                video_id=video_id,
                title=metadata.title,
            )
            tagged_info = self.audio_info(encoded)
            if not tagged_info.readable or tagged_info.youtube_id != video_id:
                raise EssentiaTaggingError(
                    "staged Opus failed validation after Essentia tagging for "
                    f"{video_id} (readable={tagged_info.readable}, "
                    f"embedded id={tagged_info.youtube_id!r})"
                )
            logger.debug("Post-Essentia validation passed for %s", video_id)

        logger.info(
            "Publishing %s -> %s (journaled, no-clobber)%s",
            video_id,
            relative_path,
            f" artwork={artwork.source}" if artwork is not None else " artwork=none",
        )

        # 5. Write-ahead journal, then atomic no-clobber publish.
        try:
            self.store.record_publish_journal(video_id, relative_path, self.run_id, now=now)
        except Exception as exc:
            raise PublishError(f"could not record publish journal: {exc}") from exc

        try:
            self.gate.mkdir(dest.parent)
            self.gate.link_no_clobber(encoded, dest)
        except FileExistsError as exc:
            # Do not leave a journal pointing at a file we did not publish.
            try:
                self.store.delete_publish_journal(video_id)
            except Exception:
                pass
            raise DestinationCollision(
                f"destination appeared during publish (not overwritten): {relative_path}"
            ) from exc
        except Exception as exc:
            try:
                self.store.delete_publish_journal(video_id)
            except Exception:
                pass
            raise PublishError(f"publish move failed for {relative_path}: {exc}") from exc

        # 6. Commit ready + authoritative path.  Only now is the track complete.
        try:
            stat = dest.stat()
            local_file = LocalFile(
                video_id=video_id,
                relative_path=relative_path,
                format="opus",
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                tagged_at=now,
                artwork_embedded=artwork is not None,
                artwork_source=artwork.source if artwork is not None else ARTWORK_SOURCE_NONE,
                published_at=now,
            )
            self.store.record_ready(video_id, local_file, now=now, delete_journal=True)
        except Exception as exc:
            # The file is published and the journal remains; startup recovery
            # will finalize the record from the embedded YouTube id next time.
            raise PublishError(
                f"state commit failed after publish (recovery journal retained): {exc}"
            ) from exc
        return PublishResult(local_file, relative_path)


__all__ = [
    "DestinationCollision",
    "PublishError",
    "PublishResult",
    "PublishService",
    "RecoveryResult",
    "is_safe_relative_path",
]
