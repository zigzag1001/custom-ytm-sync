"""Local media processing: ffmpeg Opus encoding, mutagen tagging and inspection.

Everything in this module is local (no network).  Encoding and tagging operate
only on the two explicit paths they are given so the publish service can build
the final file inside its private staging directory.  Failures are raised as
:class:`AudioProcessingError` -- a *local* failure the pipeline must not confuse
with a YouTube retry.

``read_audio_info`` is the opposite: a best-effort, read-only inspection used
for archive reconciliation, adoption and playlist display text.  It never
raises and never writes.

Legacy-compatible Vorbis comment names written to Ogg Opus files::

    title, artist (multi), album, albumartist, date, tracknumber, discnumber,
    genre (multi), comment (source URL), description,
    youtube_id, youtube_channel_id, youtube_playlist_id,
    youtube_view_count, youtube_like_count,
    mb_recording_id, mb_release_id, mb_artist_ids (comma-joined), isrc,
    label, catalog_number, metadata_block_picture (FLAC Picture, type 3)
"""

from __future__ import annotations

import base64
import logging
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable

import mutagen
from mutagen.flac import FLAC, Picture
from mutagen.id3 import ID3
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis
from mutagen.wave import WAVE

from ..models import Artwork, AudioInfo, ResolvedMetadata

logger = logging.getLogger(__name__)

__all__ = ["AudioProcessingError", "encode_opus", "tag_opus", "read_audio_info"]


class AudioProcessingError(RuntimeError):
    """A local encode/tag/read failure (never retried as a YouTube error)."""


# High-quality transparent-ish VBR Opus, audio application tuning.  ``-vn`` +
# explicit audio mapping and ``-map_metadata -1`` guarantee no video stream and
# no source metadata leaks into the freshly encoded file (we write our own tags).
_FFMPEG_OUTPUT_ARGS: tuple[str, ...] = (
    "-vn",
    "-map",
    "0:a:0",
    "-map_metadata",
    "-1",
    "-map_chapters",
    "-1",
    "-c:a",
    "libopus",
    "-b:a",
    "256k",
    "-vbr",
    "on",
    "-application",
    "audio",
    "-f",
    "opus",
)

_STDERR_TAIL_LIMIT = 500

Runner = Callable[..., Any]


# ---------------------------------------------------------------------------
# ffmpeg encoding
# ---------------------------------------------------------------------------


def _remove_partial(path: Path) -> None:
    """Best-effort removal of an incomplete output file in staging."""

    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:  # pragma: no cover - defensive cleanup only
        pass


def _stderr_tail(raw: Any, limit: int = _STDERR_TAIL_LIMIT) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        text = bytes(raw).decode("utf-8", "replace")
    else:
        text = str(raw)
    text = " ".join(text.split())
    return text[-limit:]


def encode_opus(
    source: Path,
    destination: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout: float = 180.0,
    runner: Runner = subprocess.run,
) -> None:
    """Transcode ``source`` to an Ogg Opus file at ``destination`` with ffmpeg.

    ``destination`` is expected to live in the caller's staging directory; its
    parent directory must already exist and is never created here.  Nothing is
    written anywhere except ``destination`` itself (and a partial output is
    removed on failure).

    Raises :class:`AudioProcessingError` when the destination directory is
    missing, ffmpeg is missing/not executable, ffmpeg exits non-zero, the
    timeout expires, or ffmpeg reports success without producing a non-empty
    file.  ``runner`` is injectable for tests and defaults to
    :func:`subprocess.run`.
    """

    src = Path(source)
    dest = Path(destination)

    try:
        parent_exists = dest.parent.is_dir()
    except OSError:
        parent_exists = False
    if not parent_exists:
        raise AudioProcessingError(
            f"destination directory does not exist (create staging first): {dest.parent}"
        )

    binary = str(ffmpeg_bin).strip() if ffmpeg_bin is not None else ""
    if not binary:
        raise AudioProcessingError("ffmpeg binary is not configured")

    command = [
        binary,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        *_FFMPEG_OUTPUT_ARGS,
        str(dest),
    ]

    run = runner if runner is not None else subprocess.run
    try:
        completed = run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        _remove_partial(dest)
        raise AudioProcessingError(
            f"ffmpeg timed out after {timeout}s while encoding {src.name!r}"
        ) from exc
    except FileNotFoundError as exc:
        raise AudioProcessingError(f"ffmpeg binary not found: {binary!r}") from exc
    except PermissionError as exc:
        raise AudioProcessingError(f"ffmpeg binary is not executable: {binary!r}") from exc
    except OSError as exc:
        raise AudioProcessingError(f"could not run ffmpeg ({binary!r}): {exc}") from exc

    returncode = getattr(completed, "returncode", None)
    if returncode != 0:
        detail = _stderr_tail(getattr(completed, "stderr", None))
        _remove_partial(dest)
        message = f"ffmpeg failed with exit code {returncode} while encoding {src.name!r}"
        if detail:
            message += f": {detail}"
        raise AudioProcessingError(message)

    # Trust but verify: a zero exit without an output file is not success.
    try:
        produced = dest.is_file() and dest.stat().st_size > 0
    except OSError:
        produced = False
    if not produced:
        raise AudioProcessingError(
            f"ffmpeg reported success but produced no output at {dest}"
        )


# ---------------------------------------------------------------------------
# Opus tagging
# ---------------------------------------------------------------------------

# Every Vorbis comment this adapter owns.  They are removed before the new
# values are written so re-tagging a file never leaves stale provenance behind.
_MANAGED_TAG_KEYS: tuple[str, ...] = (
    "title",
    "artist",
    "album",
    "albumartist",
    "date",
    "tracknumber",
    "discnumber",
    "genre",
    "comment",
    "description",
    "youtube_id",
    "youtube_channel_id",
    "youtube_playlist_id",
    "youtube_view_count",
    "youtube_like_count",
    "mb_recording_id",
    "mb_release_id",
    "mb_artist_ids",
    "isrc",
    "label",
    "catalog_number",
    "metadata_block_picture",
)


def _clean_values(values: Iterable[Any]) -> list[str]:
    cleaned: list[str] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, (bytes, bytearray)):
            text = bytes(value).decode("utf-8", "replace").strip()
        else:
            text = str(value).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _first_tag(audio: Any, key: str) -> str:
    """Return the first non-empty value of a Vorbis comment on ``audio``."""

    try:
        values = audio.get(key)
    except Exception:  # pragma: no cover - defensive
        return ""
    if values is None:
        return ""
    if isinstance(values, (str, bytes, bytearray)):
        values = [values]
    try:
        for value in values:
            text = _clean_values([value])
            if text:
                return text[0]
    except TypeError:
        return ""
    return ""


def tag_opus(path: Path, metadata: ResolvedMetadata, artwork: Artwork | None) -> None:
    """Write library metadata and optional cover art into an Ogg Opus file.

    Required identity fields: a non-empty ``metadata.title`` and a non-empty
    ``metadata.youtube_id``.  They are written and then verified by reopening
    the saved file; a mismatch (or unreadable audio info / artwork) raises
    :class:`AudioProcessingError`.  Multi-valued ``artist`` and ``genre`` are
    written as separate Vorbis comment values; ``mb_artist_ids`` is a single
    comma-joined value.  Empty optional fields are omitted (and any stale value
    from a previous tag pass is removed).

    ``artwork`` is embedded as a base64 FLAC Picture in
    ``metadata_block_picture`` (type 3 front cover, description ``Cover``,
    the artwork's actual MIME type).  Passing ``None`` leaves the file without
    embedded artwork.

    The only file written is ``path`` itself (mutagen rewrites it in place).
    """

    target = Path(path)
    expected_title = str(metadata.title or "").strip()
    expected_youtube_id = str(metadata.youtube_id or "").strip()
    if not expected_title:
        raise AudioProcessingError("cannot tag an Opus file with an empty title")
    if not expected_youtube_id:
        raise AudioProcessingError(
            "cannot tag an Opus file without a youtube_id identity tag"
        )

    tags: list[tuple[str, list[str]]] = [
        ("title", [expected_title]),
        ("youtube_id", [expected_youtube_id]),
    ]

    def add(key: str, values: Iterable[Any]) -> None:
        cleaned = _clean_values(values)
        if cleaned:
            tags.append((key, cleaned))

    add("artist", metadata.artists or ())
    add("album", [metadata.album])
    add("albumartist", [metadata.album_artist])
    add("date", [metadata.date])
    add("tracknumber", [metadata.track_number])
    add("discnumber", [metadata.disc_number])
    add("genre", metadata.genres or ())
    add("comment", [metadata.comment])
    add("description", [metadata.description])
    add("youtube_channel_id", [metadata.youtube_channel_id])
    add("youtube_playlist_id", [metadata.youtube_playlist_id])
    add("youtube_view_count", [metadata.youtube_view_count])
    add("youtube_like_count", [metadata.youtube_like_count])
    add("mb_recording_id", [metadata.mb_recording_id])
    add("mb_release_id", [metadata.mb_release_id])
    artist_ids = _clean_values(metadata.mb_artist_ids or ())
    if artist_ids:
        # Legacy-compatible single value: comma-joined without spaces.
        tags.append(("mb_artist_ids", [",".join(artist_ids)]))
    add("isrc", [metadata.isrc])
    add("label", [metadata.label])
    add("catalog_number", [metadata.catalog_number])

    # Validate/encode artwork before touching the file.
    art_data = b""
    art_mime = ""
    picture_value = ""
    if artwork is not None:
        raw_data = getattr(artwork, "data", b"") or b""
        try:
            art_data = bytes(raw_data)
        except Exception as exc:  # pragma: no cover - defensive
            raise AudioProcessingError(f"artwork data is not bytes-like: {exc}") from exc
        art_mime = str(getattr(artwork, "mime_type", "") or "").strip()
        if not art_data:
            raise AudioProcessingError("artwork data is empty; refusing to embed it")
        if not art_mime:
            raise AudioProcessingError("artwork mime type is empty; refusing to embed it")
        try:
            picture = Picture()
            picture.type = 3  # front cover
            picture.desc = "Cover"
            picture.mime = art_mime
            picture.data = art_data
            picture_value = base64.b64encode(picture.write()).decode("ascii")
        except Exception as exc:
            raise AudioProcessingError(f"could not encode cover artwork: {exc}") from exc

    # Open, replace managed tags, save in place.
    try:
        audio = OggOpus(str(target))
        if audio.tags is None:  # pragma: no cover - OggOpus always has a comment header
            raise AudioProcessingError(f"not a taggable Ogg Opus file: {target}")
        for key in _MANAGED_TAG_KEYS:
            try:
                del audio.tags[key]
            except KeyError:
                pass
        for key, values in tags:
            audio[key] = values
        if picture_value:
            audio["metadata_block_picture"] = [picture_value]
        audio.save()
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"failed to tag Opus file {target}: {exc}") from exc

    # Reopen from disk and verify the required identity fields, audio info and
    # embedded artwork actually persisted.
    try:
        check = OggOpus(str(target))
        info = check.info
        length = float(info.length)
        channels = int(getattr(info, "channels", 0) or 0)
        got_title = _first_tag(check, "title")
        got_youtube_id = _first_tag(check, "youtube_id")
        stored_pictures = check.get("metadata_block_picture") or []
        if isinstance(stored_pictures, (str, bytes, bytearray)):
            stored_pictures = [stored_pictures]
        stored_pictures = list(stored_pictures)
    except Exception as exc:
        raise AudioProcessingError(
            f"tag verification failed: could not reopen Opus file {target}: {exc}"
        ) from exc

    if not math.isfinite(length) or length <= 0 or channels < 1:
        raise AudioProcessingError(
            f"tag verification failed: reopened Opus file {target} has unreadable audio info"
        )
    if got_title != expected_title:
        raise AudioProcessingError(
            f"tag verification failed: title mismatch for {target} "
            f"(expected {expected_title!r}, got {got_title!r})"
        )
    if got_youtube_id != expected_youtube_id:
        raise AudioProcessingError(
            f"tag verification failed: youtube_id mismatch for {target} "
            f"(expected {expected_youtube_id!r}, got {got_youtube_id!r})"
        )

    if art_data:
        if not stored_pictures:
            raise AudioProcessingError(
                f"tag verification failed: embedded artwork missing from {target}"
            )
        try:
            parsed = Picture(base64.b64decode(stored_pictures[0]))
            parsed_data = bytes(parsed.data or b"")
        except Exception as exc:
            raise AudioProcessingError(
                f"tag verification failed: embedded artwork unreadable in {target}: {exc}"
            ) from exc
        if parsed.type != 3 or parsed.mime != art_mime or parsed_data != art_data:
            raise AudioProcessingError(
                f"tag verification failed: embedded artwork mismatch in {target}"
            )
    elif stored_pictures:
        raise AudioProcessingError(
            f"tag verification failed: unexpected artwork present in {target}"
        )


# ---------------------------------------------------------------------------
# Best-effort read-only inspection
# ---------------------------------------------------------------------------

# YouTube URLs that can carry a video id in a comment / description.  The id
# is always exactly 11 URL-safe characters; the lookahead prevents truncated
# matches.  Handles watch?v=, youtu.be/, shorts/, embed/, live/, v/ and
# music.youtube.com links as well as extra query parameters before ``v=``.
_YOUTUBE_URL_RE = re.compile(
    r"(?:https?://)?(?:[\w-]+\.)*"
    r"(?:youtube(?:-nocookie)?\.com/(?:watch\?(?:[^\s#&]*&)*v=|shorts/|embed/|live/|v/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)

# Extension hints used only as a fallback when mutagen's content sniffing fails.
_EXTENSION_CLASSES: dict[str, tuple[type, ...]] = {
    ".opus": (OggOpus,),
    ".ogg": (OggVorbis, OggOpus),
    ".oga": (OggVorbis, OggOpus),
    ".flac": (FLAC,),
    ".mp3": (MP3,),
    ".m4a": (MP4,),
    ".m4b": (MP4,),
    ".mp4": (MP4,),
    ".wav": (WAVE,),
}


def _youtube_id_from_texts(texts: Iterable[Any]) -> str:
    for value in texts:
        text = _clean_values([value])
        if not text:
            continue
        match = _YOUTUBE_URL_RE.search(text[0])
        if match:
            return match.group(1)
    return ""


def _duration_seconds(info: Any) -> int:
    """Whole seconds, truncated like the legacy ``int(length)`` EXTINF logic.

    Returns -1 only when the length is missing, non-numeric or negative;
    a valid fractional duration of e.g. 1.9 s is reported as 1 s.
    """

    try:
        raw = getattr(info, "length", None)
        if raw is None:
            return -1
        length = float(raw)
    except (TypeError, ValueError):
        return -1
    if not math.isfinite(length) or length < 0:
        return -1
    return int(length)


def _open_audio(path: Path) -> Any | None:
    """Open ``path`` with mutagen; ``None`` when it is not a readable audio file."""

    try:
        if not path.is_file():
            return None
    except OSError:
        return None

    try:
        audio = mutagen.File(str(path))
    except Exception:
        audio = None
    if audio is not None:
        return audio

    # Content sniffing failed (or the file is unusual): try format classes
    # hinted by the suffix.  For ``.ogg`` an Ogg Opus file is detected by the
    # second candidate, and an unknown suffix still gets content detection.
    for cls in _EXTENSION_CLASSES.get(path.suffix.lower(), ()):
        try:
            return cls(str(path))
        except Exception:
            continue
    return None


def _tags_kind(audio: Any, tags: Any) -> str:
    if isinstance(audio, MP4):
        return "mp4"
    if isinstance(tags, ID3) or isinstance(audio, (MP3, WAVE)):
        return "id3"
    if isinstance(audio, (OggOpus, OggVorbis, FLAC)):
        return "vorbis"
    if tags is not None and hasattr(audio, "get") and hasattr(tags, "get"):
        return "vorbis"
    return "none"


def _id3_texts(tags: ID3, frame_id: str) -> list[str]:
    try:
        frames = tags.getall(frame_id)
    except Exception:
        frames = []
    values: list[str] = []
    for frame in frames:
        text = getattr(frame, "text", None)
        if text is None:
            continue
        values.extend(_clean_values(text if isinstance(text, (list, tuple)) else [text]))
    return values


def _id3_txxx(tags: ID3, description: str) -> list[str]:
    """All TXXX values whose description matches ``description`` (any case)."""

    wanted = description.casefold()
    values: list[str] = []
    try:
        frames = list(tags.items())
    except Exception:
        return values
    for key, frame in frames:
        if not str(key).upper().startswith("TXXX"):
            continue
        desc = str(getattr(frame, "desc", "") or "").strip().casefold()
        if desc != wanted:
            continue
        text = getattr(frame, "text", None)
        if text is None:
            continue
        values.extend(_clean_values(text if isinstance(text, (list, tuple)) else [text]))
    return values


def _id3_comment_texts(tags: ID3) -> list[str]:
    values: list[str] = []
    try:
        frames = tags.getall("COMM")
    except Exception:
        frames = []
    for frame in frames:
        text = getattr(frame, "text", None)
        if text is None:
            continue
        values.extend(_clean_values(text if isinstance(text, (list, tuple)) else [text]))
    if not values:
        # Older/odd taggers may store comments under a differently-cased key.
        try:
            items = list(tags.items())
        except Exception:
            items = []
        for key, frame in items:
            if str(key).upper().startswith("COMM"):
                text = getattr(frame, "text", None)
                if text is not None:
                    values.extend(
                        _clean_values(text if isinstance(text, (list, tuple)) else [text])
                    )
    return values


def _id3_has_artwork(tags: ID3) -> bool:
    try:
        frames = tags.getall("APIC")
    except Exception:
        frames = []
    for frame in frames:
        try:
            if bytes(getattr(frame, "data", b"") or b""):
                return True
        except Exception:
            continue
    return False


def _mp4_freeform_texts(tags: Any, name: str) -> list[str]:
    wanted = name.casefold()
    values: list[str] = []
    try:
        keys = list(tags.keys())
    except Exception:
        return values
    for key in keys:
        text_key = str(key)
        lowered = text_key.casefold()
        if lowered == wanted or lowered.endswith(":" + wanted):
            try:
                values.extend(_clean_values(tags.get(key) or []))
            except Exception:
                continue
    return values


def _mp4_has_artwork(tags: Any) -> bool:
    try:
        covers = tags.get("covr") or []
    except Exception:
        return False
    for cover in covers:
        try:
            if bytes(cover):
                return True
        except Exception:
            continue
    return False


def _vorbis_has_artwork(audio: Any, vorbis_get: Callable[[str], list[str]]) -> bool:
    if isinstance(audio, FLAC):
        try:
            for picture in audio.pictures:
                if bytes(getattr(picture, "data", b"") or b""):
                    return True
        except Exception:
            pass
    for raw in vorbis_get("metadata_block_picture"):
        try:
            picture = Picture(base64.b64decode(raw))
            if bytes(picture.data or b""):
                return True
        except Exception:
            continue
    return False


def _extract_with_vorbis(audio: Any, duration: int) -> AudioInfo:
    def get(key: str) -> list[str]:
        try:
            values = audio.get(key)
        except Exception:
            return []
        if values is None:
            return []
        return _clean_values(values if isinstance(values, (list, tuple)) else [values])

    title_values = get("title")
    artists = tuple(get("artist"))
    youtube_id = (get("youtube_id") or [""])[0]
    if not youtube_id:
        youtube_id = _youtube_id_from_texts([*get("comment"), *get("description")])
    has_artwork = _vorbis_has_artwork(audio, get)
    return AudioInfo(
        youtube_id=youtube_id,
        title=title_values[0] if title_values else "",
        artists=artists,
        duration_seconds=duration,
        has_artwork=has_artwork,
        readable=True,
    )


def _extract_with_id3(tags: Any, duration: int) -> AudioInfo:
    if tags is None:
        return AudioInfo(duration_seconds=duration, readable=True)
    title_values = _id3_texts(tags, "TIT2")
    artists = tuple(_id3_texts(tags, "TPE1"))
    youtube_id_values = _id3_txxx(tags, "youtube_id")
    youtube_id = youtube_id_values[0] if youtube_id_values else ""
    comments = _id3_comment_texts(tags)
    descriptions = _id3_txxx(tags, "description")
    if not youtube_id:
        youtube_id = _youtube_id_from_texts([*comments, *descriptions])
    return AudioInfo(
        youtube_id=youtube_id,
        title=title_values[0] if title_values else "",
        artists=artists,
        duration_seconds=duration,
        has_artwork=_id3_has_artwork(tags),
        readable=True,
    )


def _extract_with_mp4(tags: Any, duration: int) -> AudioInfo:
    if tags is None:
        return AudioInfo(duration_seconds=duration, readable=True)

    def get(key: str) -> list[str]:
        try:
            return _clean_values(tags.get(key) or [])
        except Exception:
            return []

    title_values = get("\xa9nam")
    artists = tuple(get("\xa9ART"))
    youtube_id_values = _mp4_freeform_texts(tags, "youtube_id")
    youtube_id = youtube_id_values[0] if youtube_id_values else ""
    comments = get("\xa9cmt")
    descriptions: list[str] = []
    for desc_key in ("desc", "ldes", "\xa9des"):
        descriptions.extend(get(desc_key))
    descriptions.extend(_mp4_freeform_texts(tags, "description"))
    if not youtube_id:
        youtube_id = _youtube_id_from_texts([*comments, *descriptions])
    return AudioInfo(
        youtube_id=youtube_id,
        title=title_values[0] if title_values else "",
        artists=artists,
        duration_seconds=duration,
        has_artwork=_mp4_has_artwork(tags),
        readable=True,
    )


def _info_from_audio(audio: Any) -> AudioInfo:
    try:
        info = audio.info
        if info is None:
            return AudioInfo()
        duration = _duration_seconds(info)
    except Exception:
        return AudioInfo()

    tags = getattr(audio, "tags", None)
    kind = _tags_kind(audio, tags)
    try:
        if kind == "mp4":
            return _extract_with_mp4(tags, duration)
        if kind == "id3":
            return _extract_with_id3(tags, duration)
        if kind == "vorbis":
            return _extract_with_vorbis(audio, duration)
    except Exception:
        logger.debug("partial audio metadata read failure", exc_info=True)
        return AudioInfo(duration_seconds=duration, readable=True)
    return AudioInfo(duration_seconds=duration, readable=True)


def read_audio_info(path: Path) -> AudioInfo:
    """Best-effort read of the facts the library needs from an audio file.

    Never raises, for any input.  Supports Ogg Opus, Ogg Vorbis, FLAC, MP3,
    M4A/MP4 (and WAV) via mutagen, with a content-sniffing fallback for odd or
    missing suffixes.  An unreadable/missing/corrupt file yields the defaults
    of :class:`AudioInfo` (``readable=False``, ``duration_seconds=-1``,
    ``has_artwork=False`` and empty strings).

    ``youtube_id`` comes from the ``youtube_id`` tag when present, otherwise
    from a YouTube URL found in the comment or description tag.  Duration is
    whole seconds truncated like the legacy ``int(info.length)`` EXTINF logic,
    or -1 when unknown.
    """

    try:
        target = Path(path)
        audio = _open_audio(target)
    except Exception:
        return AudioInfo()
    if audio is None:
        return AudioInfo()
    try:
        return _info_from_audio(audio)
    except Exception:  # pragma: no cover - never raise by contract
        logger.debug("audio info extraction failed for %r", path, exc_info=True)
        return AudioInfo()
