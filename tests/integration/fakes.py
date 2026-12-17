"""Shared fakes and helpers for the offline integration suite.

Everything here is deterministic and touches only pytest ``tmp_path``
directories.  External systems are replaced by explicit fakes:

* :class:`FakeYtMusic` -- flat source listings + staged "downloads" (WAV or
  fake-tagged bytes) and injectable failures.
* :class:`FakeMusicBrainz`, :class:`FakeArtworkResolver`, :class:`FakeEncoder`,
  :class:`FakeTagger`, :class:`FakeRsgain`, :class:`FakeNotifier`.
* :class:`FakeAudioInfo` -- reads the small fake tag header written by
  :class:`FakeTagger` / :func:`write_fake_audio`, so the real publish,
  reconciliation and playlist code can run against fast fake media.  One test
  exercises the real ffmpeg/mutagen pipeline with :class:`FakeYtMusic`'s WAV.
* :class:`FakeSubsonic` -- stateful Navidrome playlist fake using real
  Navidrome-shaped entries (``id`` + ``path``, no ``playlistEntryId``), with
  injectable removal failures and full call recording.
* :class:`FakeClock`, :func:`snapshot_tree`, :func:`make_settings`, etc.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ytm_sync.adapters.subsonic import SubsonicError, SubsonicPlaylist
from ytm_sync.adapters.ytmusic import SourceInspectionError, TrackDownloadError
from ytm_sync.config import Settings, parse_settings
from ytm_sync.domain import naming
from ytm_sync.models import (
    Artwork,
    AudioInfo,
    DownloadedTrack,
    FailureCategory,
    ListedEntry,
    SourceKind,
    SourceListing,
)

# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


DEFAULT_NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)


@dataclass
class FakeClock:
    """Callable UTC clock with explicit advancement."""

    current: datetime = field(default_factory=lambda: DEFAULT_NOW)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current

    def set(self, value: datetime) -> datetime:
        self.current = value
        return value


# ---------------------------------------------------------------------------
# Fake media: a tiny header understood by FakeAudioInfo
# ---------------------------------------------------------------------------

FAKE_TAG_MAGIC = b"YTM-SYNC-FAKE-AUDIO/1\n"
#: Marker appended by the fake rsgain when ``mutate_files=True`` simulates
#: rsgain rewriting a file in place.  It is only appended after the JSON line,
#: so :func:`fake_audio_info` keeps reading the fake tag correctly.
FAKE_REPLAYGAIN_MARKER = b"\nFAKE-REPLAYGAIN:ok\n"


def make_wav_bytes(*, duration_seconds: float = 0.15, sample_rate: int = 48000) -> bytes:
    """Return a valid silent mono PCM WAV accepted by ffmpeg/libopus."""

    frames = int(duration_seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def fake_audio_bytes(
    video_id: str = "",
    *,
    title: str = "",
    artists: Sequence[str] = (),
    album: str = "",
    duration_seconds: int = 120,
    has_artwork: bool = False,
) -> bytes:
    payload = {
        "video_id": video_id,
        "title": title,
        "artists": list(artists),
        "album": album,
        "duration_seconds": duration_seconds,
        "has_artwork": bool(has_artwork),
    }
    return FAKE_TAG_MAGIC + json.dumps(payload, sort_keys=True).encode("utf-8")


def write_fake_audio(
    path: str | os.PathLike[str],
    video_id: str,
    *,
    title: str = "",
    artists: Sequence[str] = (),
    album: str = "",
    duration_seconds: int = 120,
    has_artwork: bool = False,
) -> Path:
    """Create a fast fake-tagged media file at *path*."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(
        fake_audio_bytes(
            video_id,
            title=title,
            artists=artists,
            album=album,
            duration_seconds=duration_seconds,
            has_artwork=has_artwork,
        )
    )
    return target


def fake_audio_info(path: str | os.PathLike[str]) -> AudioInfo:
    """Read the fake tag header; unreadable/foreign files -> readable=False."""

    try:
        data = Path(path).read_bytes()
    except OSError:
        return AudioInfo(readable=False)
    if not data.startswith(FAKE_TAG_MAGIC):
        return AudioInfo(readable=False)
    try:
        # Only the first line after the magic is the JSON tag payload; trailing
        # bytes may be a simulated rsgain rewrite marker.
        raw_payload = data[len(FAKE_TAG_MAGIC) :].split(b"\n", 1)[0]
        payload = json.loads(raw_payload.decode("utf-8"))
        if not isinstance(payload, dict):
            return AudioInfo(readable=False)
        return AudioInfo(
            youtube_id=str(payload.get("video_id") or ""),
            title=str(payload.get("title") or ""),
            artists=tuple(str(a) for a in payload.get("artists") or ()),
            duration_seconds=int(payload.get("duration_seconds", 120)),
            has_artwork=bool(payload.get("has_artwork", False)),
            readable=True,
        )
    except Exception:
        return AudioInfo(readable=False)


# ---------------------------------------------------------------------------
# Fake adapters
# ---------------------------------------------------------------------------


class FakeEncoder:
    """Fast stand-in for ffmpeg: copies source bytes plus a staging marker."""

    def __init__(self, failures: Sequence[BaseException | None] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.failures: list[BaseException | None] = list(failures or [])

    def __call__(
        self,
        source: Path,
        destination: Path,
        *,
        ffmpeg_bin: str = "ffmpeg",
        timeout: float = 180.0,
    ) -> None:
        source = Path(source)
        destination = Path(destination)
        self.calls.append(
            {"source": source, "destination": destination, "ffmpeg_bin": ffmpeg_bin, "timeout": timeout}
        )
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"FAKE-STAGED-OPUS\n" + source.read_bytes())


class FakeTagger:
    """Stand-in for ``tag_opus``: writes a fake tag header read by FakeAudioInfo."""

    def __init__(self, failures: Sequence[BaseException | None] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.failures: list[BaseException | None] = list(failures or [])

    def __call__(self, path: Path, metadata: Any, artwork: Artwork | None = None) -> None:
        target = Path(path)
        self.calls.append({"path": target, "metadata": metadata, "artwork": artwork})
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        payload = {
            "video_id": getattr(metadata, "youtube_id", "") or "",
            "title": getattr(metadata, "title", "") or "",
            "artists": list(getattr(metadata, "artists", ()) or ()),
            "album": getattr(metadata, "album", "") or "",
            "duration_seconds": 120,
            "has_artwork": artwork is not None,
        }
        target.write_bytes(FAKE_TAG_MAGIC + json.dumps(payload, sort_keys=True).encode("utf-8"))


class FakeArtworkResolver:
    def __init__(self, artwork: Artwork | None = None, *, error: BaseException | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.artwork = artwork
        self.error = error

    def resolve(
        self,
        *,
        thumbnail_path: Path | None = None,
        thumbnail_url: str | None = None,
        mb_release_id: str = "",
    ) -> Artwork | None:
        self.calls.append(
            {
                "thumbnail_path": thumbnail_path,
                "thumbnail_url": thumbnail_url,
                "mb_release_id": mb_release_id,
            }
        )
        if self.error is not None:
            raise self.error
        return self.artwork


class FakeMusicBrainz:
    def __init__(self, enrichment: Any = None, *, error: BaseException | None = None) -> None:
        self.calls: list[Any] = []
        self.enrichment = enrichment
        self.error = error

    def enrich(self, source: Any) -> Any:
        self.calls.append(source)
        if self.error is not None:
            raise self.error
        return self.enrichment


@dataclass(frozen=True)
class FileScanCall:
    """One ``RsgainAdapter.run_files`` invocation recorded by :class:`FakeRsgain`."""

    root: Path
    files: tuple[Path, ...]
    relative_paths: tuple[str, ...]
    skip_existing: bool

    def __repr__(self) -> str:
        return (
            f"FileScanCall(root={self.root.name!r}, relative_paths={self.relative_paths!r}, "
            f"skip_existing={self.skip_existing!r})"
        )


@dataclass(frozen=True)
class FullScanCall:
    """One ``RsgainAdapter.run`` invocation (whole-root ``rsgain easy``)."""

    root: Path
    skip_existing: bool = True

    def __repr__(self) -> str:
        return f"FullScanCall(root={self.root.name!r}, skip_existing={self.skip_existing!r})"


class FakeRsgain:
    """Fake ReplayGain adapter implementing both full-root and explicit-file modes.

    Records invocations separately and clearly:

    * :attr:`full_calls` -- :class:`FullScanCall` entries for every
      ``run(root, skip_existing=...)`` invocation (whole-root ``rsgain easy``
      mode).  ``skip_existing=True`` is legacy ``full`` (``-S``);
      ``skip_existing=False`` is ``full-force`` (no ``-S``, tags recomputed).
    * :attr:`file_calls` -- :class:`FileScanCall` entries for every
      ``run_files(root, files, skip_existing=...)`` invocation, with both the
      original ``files`` and root-relative POSIX ``relative_paths``.

    ``mutate_files=True`` simulates rsgain rewriting scanned files in place so
    post-scan fingerprints differ from pre-scan ones: fake-tag files get
    ``FAKE_REPLAYGAIN_MARKER`` appended (unless ``skip_existing`` and the
    marker is already present); other files only get their ``mtime_ns`` bumped
    so real Opus fixtures stay decodable.  With ``mutate_files=False`` (the
    default) files are never touched, which keeps fingerprint assertions in
    tests that only care about sync/control semantics meaningful.

    Failure injection:

    * ``failures`` -- queue consumed by full-root ``run`` calls (raise the
      exception; ``None`` means succeed).
    * ``fail_roots`` -- any invocation for these roots raises
      ``RuntimeError('simulated rsgain failure ...')``.
    * ``fail_files`` -- a ``run_files`` call whose files intersect these
      root-relative paths (or basenames) raises before modifying anything;
      a batch therefore fails as a whole and per-file fallback calls for the
      good files still succeed.
    * ``transient_failures`` -- queue consumed by ``run_files`` calls before
      file checks (``None`` means proceed); used to simulate a transient batch
      error where every per-file retry succeeds.
    """

    def __init__(
        self,
        failures: Sequence[BaseException | None] | None = None,
        *,
        fail_files: Iterable[str] | None = None,
        fail_roots: Iterable[str | os.PathLike[str]] | None = None,
        transient_failures: Sequence[BaseException | None] | None = None,
        mutate_files: bool = False,
    ) -> None:
        self.full_calls: list[FullScanCall] = []
        self.file_calls: list[FileScanCall] = []
        self.full_failures: list[BaseException | None] = list(failures or [])
        self.fail_files: set[str] = set(fail_files or ())
        self.fail_roots: set[str] = {os.path.normcase(str(Path(r).resolve())) for r in (fail_roots or ())}
        self.transient_failures: list[BaseException | None] = list(transient_failures or ())
        self.mutate_files = bool(mutate_files)
        self._tagged_real: set[str] = set()

    # -- bookkeeping ---------------------------------------------------------
    def reset(self) -> None:
        """Forget recorded calls (failure injection and tagging state stay)."""

        self.full_calls.clear()
        self.file_calls.clear()

    @property
    def invocation_count(self) -> int:
        return len(self.full_calls) + len(self.file_calls)

    @property
    def scanned_paths(self) -> list[Path]:
        """All explicit file arguments from every ``run_files`` call, in order."""

        return [path for call in self.file_calls for path in call.files]

    @property
    def full_roots(self) -> list[Path]:
        """Roots passed to full-root ``run`` calls, in order."""

        return [call.root for call in self.full_calls]

    @property
    def all_calls(self) -> list[dict[str, Any]]:
        """Chronological-ish summary: full calls first, then file calls."""

        entries: list[dict[str, Any]] = [
            {"kind": "full", "root": call.root, "skip_existing": call.skip_existing}
            for call in self.full_calls
        ]
        entries.extend(
            {
                "kind": "files",
                "root": call.root,
                "files": call.files,
                "relative_paths": call.relative_paths,
                "skip_existing": call.skip_existing,
            }
            for call in self.file_calls
        )
        return entries

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _relative(root: Path, file: Path) -> str:
        raw = Path(file)
        root_resolved = Path(root).resolve()
        candidate = raw if raw.is_absolute() else Path(root) / raw
        try:
            return candidate.resolve().relative_to(root_resolved).as_posix()
        except (ValueError, OSError):
            try:
                return raw.relative_to(root).as_posix()
            except ValueError:
                return raw.as_posix()

    def _root_key(self, root: Path) -> str:
        return os.path.normcase(str(Path(root).resolve()))

    def _tag_file(self, path: Path, *, skip_existing: bool) -> None:
        target = Path(path)
        data = target.read_bytes()
        if data.startswith(FAKE_TAG_MAGIC):
            if skip_existing and data.endswith(FAKE_REPLAYGAIN_MARKER):
                return  # already carries ReplayGain -> -S skips it
            target.write_bytes(data + FAKE_REPLAYGAIN_MARKER)
            return
        key = os.path.normcase(str(target.resolve()))
        if skip_existing and key in self._tagged_real:
            return
        st = target.stat()
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self._tagged_real.add(key)

    def _tag_tree(self, root: Path, *, skip_existing: bool = True) -> None:
        from ytm_sync.services.maintenance import discover_audio_files

        for fp in discover_audio_files(Path(root)):
            self._tag_file(fp.path, skip_existing=skip_existing)

    # -- adapter surface -----------------------------------------------------
    def run(self, root: Path, *, skip_existing: bool = True, read_only: bool = False) -> None:
        """Full-root sweep (``rsgain easy``; ``skip_existing=False`` = full-force)."""

        if read_only:
            raise AssertionError("fake rsgain must never be invoked in read-only mode")
        target = Path(root)
        self.full_calls.append(FullScanCall(root=target, skip_existing=bool(skip_existing)))
        if self._root_key(target) in self.fail_roots:
            raise RuntimeError(f"simulated rsgain failure for root {target.name}")
        if self.full_failures:
            failure = self.full_failures.pop(0)
            if failure is not None:
                raise failure
        if self.mutate_files:
            self._tag_tree(target, skip_existing=bool(skip_existing))
        return None

    def run_files(
        self,
        root: Path,
        files: Sequence[Path],
        *,
        skip_existing: bool = True,
        read_only: bool = False,
    ) -> None:
        """Explicit-file scan (``rsgain custom``)."""

        if read_only:
            raise AssertionError("fake rsgain must never be invoked in read-only mode")
        target_root = Path(root)
        paths = tuple(Path(f) for f in files)
        relative_paths = tuple(self._relative(target_root, p) for p in paths)
        call = FileScanCall(
            root=target_root,
            files=paths,
            relative_paths=relative_paths,
            skip_existing=bool(skip_existing),
        )
        self.file_calls.append(call)
        if not paths:
            raise AssertionError("fake rsgain run_files was called with no files")
        if self._root_key(target_root) in self.fail_roots:
            raise RuntimeError(f"simulated rsgain failure for root {target_root.name}")
        if self.transient_failures:
            failure = self.transient_failures.pop(0)
            if failure is not None:
                raise failure
        failed = [
            rel
            for rel, path in zip(relative_paths, paths)
            if rel in self.fail_files or Path(rel).name in self.fail_files
        ]
        if failed:
            raise RuntimeError("simulated rsgain failure for " + ", ".join(failed))
        if self.mutate_files:
            for path in paths:
                self._tag_file(path, skip_existing=bool(skip_existing))
        return None


class FakeNotifier:
    def __init__(self, result: bool = True, failures: Sequence[BaseException | None] | None = None) -> None:
        self.calls: list[dict[str, str]] = []
        self.result = result
        self.failures: list[BaseException | None] = list(failures or [])

    def send(self, title: str, message: str) -> bool:
        self.calls.append({"title": title, "body": message})
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        return self.result

    @property
    def titles(self) -> list[str]:
        return [call["title"] for call in self.calls]


def make_info(
    video_id: str,
    title: str,
    *,
    artist: str = "Artist A",
    album: str = "Album A",
    **extra: Any,
) -> dict[str, Any]:
    """Build a yt-dlp-like info mapping for FakeYtMusic."""

    info: dict[str, Any] = {
        "id": video_id,
        "title": title,
        "artist": artist,
        "album": album,
        "release_date": "2021-05-07",
        "track_number": 1,
        "disc_number": 1,
        "genre": "Pop",
        "description": f"Description for {title}",
        "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        "channel_id": "UCtestchannel",
        "view_count": 12345,
        "like_count": 678,
    }
    info.update(extra)
    return info


def listed(video_id: str, title: str = "", *, availability: str | None = None) -> ListedEntry:
    return ListedEntry(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=title or f"Title {video_id}",
        availability=availability,
    )


def playlist_listing(
    youtube_id: str,
    title: str,
    entries: Iterable[ListedEntry | tuple[str, str]],
    *,
    url: str = "",
    kind: SourceKind = SourceKind.PLAYLIST,
) -> SourceListing:
    built: list[ListedEntry] = []
    for entry in entries:
        if isinstance(entry, ListedEntry):
            built.append(entry)
        else:
            video_id, entry_title = entry
            built.append(listed(video_id, entry_title))
    return SourceListing(
        kind=kind,
        youtube_id=youtube_id,
        title=title,
        url=url or f"https://www.youtube.com/playlist?list={youtube_id}",
        entries=tuple(built),
    )


def track_listing(video_id: str, title: str, *, url: str = "") -> SourceListing:
    return SourceListing(
        kind=SourceKind.TRACK,
        youtube_id=video_id,
        title=title,
        url=url or f"https://www.youtube.com/watch?v={video_id}",
        entries=(listed(video_id, title),),
    )


class FakeYtMusic:
    """Offline replacement for ``YtMusicAdapter``.

    ``sources`` maps URL -> :class:`SourceListing` (or a callable/exception for
    dynamic/failing inspection).  ``infos`` maps video id -> info mapping and
    marks the ids that are allowed to download.  ``downloads`` maps video id ->
    queue of outcomes: an exception instance is raised, a callable is invoked
    (may return a :class:`DownloadedTrack` or raise), an exhausted queue means
    a normal successful download.
    """

    def __init__(
        self,
        *,
        sources: Mapping[str, Any] | None = None,
        infos: Mapping[str, Mapping[str, Any]] | None = None,
        downloads: Mapping[str, Sequence[Any]] | None = None,
        strict: bool = True,
        audio_factory: Callable[[], bytes] | None = None,
    ) -> None:
        self.sources: dict[str, Any] = dict(sources or {})
        self.infos: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (infos or {}).items()}
        self.download_behaviors: dict[str, list[Any]] = {
            k: list(v) for k, v in (downloads or {}).items()
        }
        self.strict = strict
        self.audio_factory = audio_factory or make_wav_bytes
        self.inspect_calls: list[str] = []
        self.download_calls: list[dict[str, Any]] = []
        self.attempts: dict[str, int] = {}
        self.download_callback: Callable[..., Any] | None = None

    # -- YtMusicAdapter surface used by sync --------------------------------
    def inspect_source(self, url: str) -> SourceListing:
        self.inspect_calls.append(url)
        spec = self.sources.get(url)
        if callable(spec):
            spec = spec(url, self)
        if isinstance(spec, BaseException):
            raise spec
        if spec is None:
            raise SourceInspectionError(
                FailureCategory.TRANSIENT, f"fake ytmusic has no source registered for {url}"
            )
        return spec

    def download(self, video_id: str, url: str, staging_dir: Path) -> DownloadedTrack:
        staging = Path(staging_dir)
        self.download_calls.append(
            {"video_id": video_id, "url": url, "staging_dir": str(staging)}
        )
        self.attempts[video_id] = self.attempts.get(video_id, 0) + 1
        if self.download_callback is not None:
            self.download_callback(video_id, url, staging, self)
        queue = self.download_behaviors.get(video_id)
        behavior = queue.pop(0) if queue else None
        if isinstance(behavior, BaseException):
            raise behavior
        if callable(behavior):
            outcome = behavior(video_id, url, staging, self)
            if outcome is not None:
                return outcome
        if video_id not in self.infos and self.strict:
            raise RuntimeError(f"unexpected fake download for {video_id!r} (not in infos)")
        info = dict(self.infos.get(video_id) or {})
        info.setdefault("id", video_id)
        info.setdefault("title", info.get("title") or f"Song {video_id}")
        info.setdefault("artist", info.get("artist") or "Fake Artist")
        audio_path = staging / f"{video_id}.wav"
        audio_path.write_bytes(self.audio_factory())
        return DownloadedTrack(
            video_id=video_id,
            info=info,
            audio_path=audio_path,
            thumbnail_path=None,
            info_json_path=None,
        )


FAKE_ESSENTIA_MARKER = b"\nFAKE-ESSENTIA:GENRE=Electronic;MOOD=Calm\n"


class FakeEssentia:
    """Fake CPU Essentia tagger injected through ``SyncAdapters.essentia``.

    The production tagger runs the vendored script as a subprocess on the
    *staged* Opus.  This fake records each call, then by default appends
    ``FAKE_ESSENTIA_MARKER`` bytes to the staged file to simulate new
    GENRE/MOOD tags while keeping the fake tag header readable.  ``failures``
    is a queue of exceptions to raise (one per call); ``mutator`` can rewrite
    the staged file instead of appending the marker (e.g. to simulate a tagger
    that corrupts the file or changes its embedded youtube_id).  Returns None
    on success: PublishService must ignore the return value.
    """

    def __init__(
        self,
        *,
        marker: bytes = FAKE_ESSENTIA_MARKER,
        mutate: bool = True,
        failures: Sequence[BaseException | None] | None = None,
        mutator: Callable[[Path], None] | None = None,
    ) -> None:
        self.marker = marker
        self.mutate = mutate
        self.failures: list[BaseException | None] = list(failures or [])
        self.mutator = mutator
        self.calls: list[dict[str, Any]] = []

    def tag(self, path: Path, *, root: Path, video_id: str, title: str) -> None:
        target = Path(path)
        existed = target.is_file()
        before = target.read_bytes() if existed else b""
        stat = target.stat() if existed else None
        call: dict[str, Any] = {
            "path": target,
            "root": Path(root),
            "video_id": video_id,
            "title": title,
            "existed": existed,
            "bytes_before": before,
            "mtime_ns_before": stat.st_mtime_ns if stat is not None else None,
        }
        self.calls.append(call)
        failure = self.failures.pop(0) if self.failures else None
        if failure is not None:
            call["raised"] = failure
            raise failure
        if self.mutator is not None:
            self.mutator(target)
        elif self.mutate:
            with open(target, "ab") as handle:
                handle.write(self.marker)
        after_stat = target.stat() if target.is_file() else None
        call["bytes_after"] = target.read_bytes() if after_stat is not None else b""
        call["mtime_ns_after"] = after_stat.st_mtime_ns if after_stat is not None else None
        return None


@dataclass
class Fakes:
    """Bundle of injectable external fakes + ``SyncAdapters`` factory."""

    ytmusic: FakeYtMusic
    encoder: Any = None
    tagger: Any = None
    artwork_resolver: Any = None
    musicbrainz: Any = None
    rsgain: Any = None
    notifier: Any = None
    audio_info: Any = None
    sleeps: list[float] = field(default_factory=list)
    random_value: float = 0.5
    real_audio: bool = False

    def __post_init__(self) -> None:
        if self.real_audio:
            from ytm_sync.adapters.audio import encode_opus, read_audio_info, tag_opus

            if self.encoder is None:
                self.encoder = encode_opus
            if self.tagger is None:
                self.tagger = tag_opus
            if self.audio_info is None:
                self.audio_info = read_audio_info
        else:
            if self.encoder is None:
                self.encoder = FakeEncoder()
            if self.tagger is None:
                self.tagger = FakeTagger()
            if self.audio_info is None:
                self.audio_info = fake_audio_info
        if self.artwork_resolver is None:
            self.artwork_resolver = FakeArtworkResolver()
        if self.musicbrainz is None:
            self.musicbrainz = FakeMusicBrainz()
        if self.rsgain is None:
            self.rsgain = FakeRsgain()
        if self.notifier is None:
            self.notifier = FakeNotifier()

    def adapters(self, **overrides: Any) -> "SyncAdapters":
        from ytm_sync.services.sync import SyncAdapters

        values: dict[str, Any] = {
            "ytmusic": self.ytmusic,
            "musicbrainz": self.musicbrainz,
            "rsgain": self.rsgain,
            "notifier": self.notifier,
            "artwork_resolver": self.artwork_resolver,
            "encoder": self.encoder,
            "tagger": self.tagger,
            "audio_info": self.audio_info,
            "sleep": self.sleeps.append,
            "random": lambda: self.random_value,
        }
        values.update(overrides)
        return SyncAdapters(**values)


# ---------------------------------------------------------------------------
# Stateful fake Subsonic / Navidrome
# ---------------------------------------------------------------------------


def navidrome_entry(song_id: str, path: str, *, title: str = "", artist: str = "") -> dict[str, Any]:
    """A real-Navidrome-shaped playlist entry: ``id`` (song id) + ``path`` only."""

    return {
        "id": song_id,
        "path": path,
        "title": title or song_id,
        "artist": artist or "Artist A",
        "album": "Album A",
    }


class FakeSubsonic:
    """In-memory Navidrome playlists for the control job.

    ``playlists`` maps playlist id -> {"name": str, "entries": [entry dict]}.
    Entries are real-Navidrome-shaped by default (``id`` + ``path``, no
    ``playlistEntryId``); an entry may carry ``playlistEntryId`` explicitly to
    exercise servers that expose it.

    Removal failures can be injected with ``fail_remove_ids`` (song ids for
    which ``remove_entry`` raises :class:`SubsonicError`) and read failures
    with ``fail_get_playlists`` / ``fail_get_playlist_ids``.
    """

    def __init__(self, playlists: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self.playlists: dict[str, dict[str, Any]] = {}
        for pid, spec in (playlists or {}).items():
            self.playlists[pid] = {
                "name": spec.get("name", pid),
                "entries": [dict(e) for e in spec.get("entries", [])],
            }
        self.fail_remove_ids: set[str] = set()
        self.fail_get_playlists: BaseException | None = None
        self.fail_get_playlist_ids: set[str] = set()
        self.get_playlists_calls: int = 0
        self.get_playlist_calls: list[str] = []
        self.remove_attempts: list[dict[str, Any]] = []
        self.removed: list[dict[str, Any]] = []
        self.remove_calls: list[tuple[str, int]] = []  # successful (playlist_id, index)

    # -- helpers ------------------------------------------------------------
    def playlist_ids(self) -> list[str]:
        return list(self.playlists)

    def entries(self, playlist_id: str) -> list[dict[str, Any]]:
        return [dict(e) for e in self.playlists[playlist_id]["entries"]]

    def entry_keys(self, playlist_id: str) -> list[tuple[str, str]]:
        """Return ordered ``(id, path)`` pairs currently in the playlist."""

        return [(str(e.get("id") or ""), str(e.get("path") or "")) for e in self.playlists[playlist_id]["entries"]]

    @staticmethod
    def _to_playlist(pid: str, spec: Mapping[str, Any], *, include_entries: bool) -> SubsonicPlaylist:
        from ytm_sync.adapters.subsonic import SubsonicEntry

        raw_entries = spec.get("entries", []) if include_entries else []
        entries = tuple(
            SubsonicEntry(
                index=index,
                playlist_entry_id=(str(e["playlistEntryId"]) if e.get("playlistEntryId") else None),
                song_id=(str(e.get("songId") or e.get("id")) if (e.get("songId") or e.get("id")) else None),
                path=str(e.get("path") or ""),
                title=str(e.get("title") or ""),
                artist=str(e.get("artist") or ""),
                album=str(e.get("album") or ""),
                raw=dict(e),
            )
            for index, e in enumerate(raw_entries)
        )
        return SubsonicPlaylist(
            id=pid,
            name=str(spec.get("name") or pid),
            song_count=len(raw_entries),
            entries=entries,
        )

    # -- client surface used by run_control ---------------------------------
    def get_playlists(self) -> list[SubsonicPlaylist]:
        self.get_playlists_calls += 1
        if self.fail_get_playlists is not None:
            raise self.fail_get_playlists
        return [self._to_playlist(pid, spec, include_entries=False) for pid, spec in self.playlists.items()]

    def get_playlist(self, playlist_id: str) -> SubsonicPlaylist:
        self.get_playlist_calls.append(playlist_id)
        if playlist_id in self.fail_get_playlist_ids:
            raise SubsonicError(f"simulated getPlaylist failure for {playlist_id}")
        if playlist_id not in self.playlists:
            raise SubsonicError(f"playlist not found: {playlist_id}", code=70)
        return self._to_playlist(playlist_id, self.playlists[playlist_id], include_entries=True)

    def remove_entry(self, playlist_id: str, index: int) -> None:
        self.remove_attempts.append({"playlist_id": playlist_id, "index": index})
        spec = self.playlists.get(playlist_id)
        if spec is None:
            raise SubsonicError(f"playlist not found: {playlist_id}", code=70)
        entries = spec["entries"]
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(entries):
            raise SubsonicError(f"playlist index out of range: {index}", code=70)
        target = entries[index]
        song_id = str(target.get("songId") or target.get("id") or "")
        if song_id in self.fail_remove_ids:
            raise SubsonicError(f"simulated updatePlaylist failure for song {song_id}", code=0)
        removed = entries.pop(index)
        self.remove_calls.append((playlist_id, index))
        self.removed.append(
            {"playlist_id": playlist_id, "index": index, "id": removed.get("id"), "path": removed.get("path")}
        )


# ---------------------------------------------------------------------------
# Tree snapshots and file fingerprints
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_tree(root: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Snapshot the whole tree: dirs, files, symlinks + bytes hash/size/mtime_ns.

    Keys are POSIX paths relative to *root*; the root directory itself is
    ``"."``.  Directory ``mtime_ns`` is included too, so creating or removing
    any child anywhere in the tree is detected even if it is later removed.
    """

    base = Path(root)
    result: dict[str, dict[str, Any]] = {}

    def record(path: Path, rel: str) -> None:
        st = path.lstat()
        mode = st.st_mode
        if stat.S_ISLNK(mode):
            result[rel] = {
                "type": "symlink",
                "target": os.readlink(path),
                "mtime_ns": st.st_mtime_ns,
            }
        elif stat.S_ISDIR(mode):
            result[rel] = {"type": "dir", "mtime_ns": st.st_mtime_ns}
        else:
            result[rel] = {
                "type": "file",
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": sha256_file(path),
            }

    if not base.exists() and not base.is_symlink():
        return result
    record(base, ".")
    if base.is_dir() and not base.is_symlink():
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames.sort()
            filenames.sort()
            current = Path(dirpath)
            for name in dirnames:
                path = current / name
                record(path, path.relative_to(base).as_posix())
            for name in filenames:
                path = current / name
                record(path, path.relative_to(base).as_posix())
    return result


def snapshot_diff(
    before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]
) -> dict[str, tuple[Any, Any]]:
    """Return ``rel -> (before, after)`` for added/removed/changed entries."""

    diff: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(before) | set(after)):
        old = before.get(key)
        new = after.get(key)
        if old != new:
            diff[key] = (old, new)
    return diff


def tree_digest(snapshot: Mapping[str, Mapping[str, Any]]) -> str:
    """Stable digest of a snapshot (for concise assertion messages)."""

    return sha256_bytes(json.dumps(snapshot, sort_keys=True, default=str).encode("utf-8"))


def file_fingerprint(path: str | os.PathLike[str]) -> dict[str, Any]:
    target = Path(path)
    st = target.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256_file(target)}


# ---------------------------------------------------------------------------
# Settings / environment / CLI helpers
# ---------------------------------------------------------------------------


def make_settings(
    roots: Sequence[str | os.PathLike[str]],
    *,
    read_only: bool = False,
    env_extra: Mapping[str, str] | None = None,
    retry_base_seconds: float = 30.0,
    retry_max_seconds: float = 900.0,
    retry_max_attempts: int = 2,
    retry_jitter: float = 0.0,
    musicbrainz: bool = False,
) -> Settings:
    """Build typed settings from a clean fake environment (never real creds)."""

    env: dict[str, str] = {
        "YTDL_NO_MUSICBRAINZ": "0" if musicbrainz else "1",
        "YTM_SYNC_RETRY_BASE_SECONDS": str(retry_base_seconds),
        "YTM_SYNC_RETRY_MAX_SECONDS": str(retry_max_seconds),
        "YTM_SYNC_RETRY_MAX_ATTEMPTS": str(retry_max_attempts),
        "YTM_SYNC_RETRY_JITTER": str(retry_jitter),
        "YTM_SYNC_MB_RATE_LIMIT": "1.0",
    }
    if read_only:
        env["YTM_SYNC_READ_ONLY"] = "1"
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    return parse_settings(env, root_overrides=[str(Path(r)) for r in roots])


def navidrome_env(
    roots: Sequence[str | os.PathLike[str]],
    *,
    remote_prefix: str = "/music/org",
    extra_pairs: Sequence[tuple[str, str | os.PathLike[str]]] = (),
) -> dict[str, str]:
    """Environment for control tests: fake Navidrome creds + path mapping."""

    pairs = [(remote_prefix, str(Path(roots[0])))]
    pairs.extend((remote, str(Path(local))) for remote, local in extra_pairs)
    path_map = ";".join(f"{remote}={local}" for remote, local in pairs)
    return {
        "NAVI_URL": "http://navidrome.test.invalid:4533",
        "NAVI_USER": "qa-user",
        "NAVI_PASS": "qa-not-a-real-password",
        "SALT": "qa-testsalt",
        "NAVI_PATH_MAP": path_map,
    }


def clean_cli_env(tmp_path: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Minimal subprocess environment: no real credentials or dotenv loading."""

    temp_dir = tmp_path / "cli-temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "COMSPEC": os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
        "PATH": os.environ.get("PATH", ""),
        "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
        "TEMP": str(temp_dir),
        "TMP": str(temp_dir),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Explicit nonexistent env file: the CLI bootstrap must not discover a
        # developer .env by walking up from the temp cwd.
        "YTM_SYNC_ENV_FILE": str(tmp_path / "no-such-env-file.env"),
    }
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def run_cli(
    tmp_path: Path,
    args: Sequence[str],
    *,
    extra_env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    """Run ``python -B -m ytm_sync ...`` in an isolated env/cwd."""

    env = clean_cli_env(tmp_path, extra_env)
    workdir = Path(cwd) if cwd is not None else tmp_path
    return subprocess.run(
        [sys.executable, "-B", "-m", "ytm_sync", *args],
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


# ---------------------------------------------------------------------------
# Seeded library helper (one successful writable fake-sync pass)
# ---------------------------------------------------------------------------

DEFAULT_SEED_URL = "https://www.youtube.com/playlist?list=PLseed"


@dataclass
class SeedResult:
    root: Path
    fakes: Fakes
    settings: Settings
    result: Any
    infos: dict[str, dict[str, Any]]
    listing: SourceListing
    url: str
    paths: dict[str, str]
    playlist_path: Path
    playlist_rel: str
    clock: FakeClock


def seed_playlist(
    root: str | os.PathLike[str],
    tracks: Sequence[Mapping[str, Any]],
    *,
    playlist_title: str = "Seed Mix",
    playlist_id: str = "PLseed",
    url: str = DEFAULT_SEED_URL,
    clock: FakeClock | None = None,
    run_id: str = "seed-run",
    fakes: Fakes | None = None,
) -> SeedResult:
    """Run one successful fake sync that creates *tracks* in *root*.

    Each track mapping needs ``video_id`` and ``title``; ``artist`` defaults to
    ``"Artist A"`` and ``album`` to ``"Album A"``.
    """

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    clock = clock or FakeClock()
    infos: dict[str, dict[str, Any]] = {}
    entries: list[ListedEntry] = []
    paths: dict[str, str] = {}
    for spec in tracks:
        video_id = str(spec["video_id"])
        title = str(spec["title"])
        artist = str(spec.get("artist", "Artist A"))
        album = str(spec.get("album", "Album A"))
        extra = {k: v for k, v in spec.items() if k not in {"video_id", "title", "artist", "album"}}
        info = make_info(video_id, title, artist=artist, album=album, **extra)
        infos[video_id] = info
        entries.append(ListedEntry(video_id=video_id, url=info["webpage_url"], title=title))
        artists = tuple(part.strip() for part in artist.split(",") if part.strip())
        paths[video_id] = naming.build_relative_path(title, album, artists)
    listing = SourceListing(
        kind=SourceKind.PLAYLIST,
        youtube_id=playlist_id,
        title=playlist_title,
        url=url,
        entries=tuple(entries),
    )
    (root_path / "urls.txt").write_text(url + "\n", encoding="utf-8")
    if fakes is None:
        ytmusic = FakeYtMusic(sources={url: listing}, infos=infos)
        fakes = Fakes(ytmusic=ytmusic)
    else:
        fakes.ytmusic.sources[url] = listing
        fakes.ytmusic.infos.update(infos)
    settings = make_settings([root_path])
    from ytm_sync.services.sync import run_sync

    result = run_sync(settings, adapters=fakes.adapters(), clock=clock, run_id=run_id)
    playlist_filename = naming.sanitize_component(playlist_title, fallback=playlist_id or "playlist")
    playlist_rel = f"playlists/{playlist_filename}.m3u8"
    return SeedResult(
        root=root_path,
        fakes=fakes,
        settings=settings,
        result=result,
        infos=infos,
        listing=listing,
        url=url,
        paths=paths,
        playlist_path=root_path / playlist_rel,
        playlist_rel=playlist_rel,
        clock=clock,
    )


__all__ = [
    "DEFAULT_NOW",
    "DEFAULT_SEED_URL",
    "FAKE_ESSENTIA_MARKER",
    "FAKE_REPLAYGAIN_MARKER",
    "FAKE_TAG_MAGIC",
    "FileScanCall",
    "FullScanCall",
    "FakeArtworkResolver",
    "FakeClock",
    "FakeEncoder",
    "FakeEssentia",
    "FakeMusicBrainz",
    "FakeNotifier",
    "FakeRsgain",
    "FakeSubsonic",
    "FakeTagger",
    "FakeYtMusic",
    "Fakes",
    "SeedResult",
    "clean_cli_env",
    "fake_audio_bytes",
    "fake_audio_info",
    "file_fingerprint",
    "listed",
    "make_info",
    "make_settings",
    "make_wav_bytes",
    "navidrome_env",
    "navidrome_entry",
    "playlist_listing",
    "run_cli",
    "seed_playlist",
    "sha256_bytes",
    "sha256_file",
    "snapshot_diff",
    "snapshot_tree",
    "track_listing",
    "tree_digest",
    "write_fake_audio",
]
