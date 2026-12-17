"""Tests for the local audio adapter (real ffmpeg + mutagen, no network).

Tiny lavfi sine fixtures are generated with the real ffmpeg binary and tagged
with the real mutagen classes, so encode/tag/read behaviour is exercised end to
end.  Failure paths use an injected runner for deterministic timeout/crash
cases plus one real corrupt-input failure.
"""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from mutagen.flac import FLAC, Picture
from mutagen.id3 import APIC, COMM, TIT2, TPE1, TXXX
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis
from PIL import Image

from ytm_sync.adapters import audio as audio_mod
from ytm_sync.adapters.audio import (
    AudioProcessingError,
    encode_opus,
    read_audio_info,
    tag_opus,
)
from ytm_sync.models import Artwork, AudioInfo, ResolvedMetadata

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not available on PATH")


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (80, 60), color=(200, 30, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def _ffmpeg_run(binary: str, *args: str) -> None:
    completed = subprocess.run(
        [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"fixture ffmpeg failed ({completed.returncode}): "
            + completed.stderr.decode("utf-8", "replace")[-500:]
        )


@pytest.fixture(scope="module")
def ffmpeg_bin() -> str:
    if FFMPEG is None:
        pytest.skip("ffmpeg is not available on PATH")
    return FFMPEG


@pytest.fixture(scope="module")
def media(tmp_path_factory, ffmpeg_bin: str) -> SimpleNamespace:
    """One tiny (1.2 s) sine in every container format we read."""

    root = tmp_path_factory.mktemp("media")
    wav = root / "sine.wav"
    _ffmpeg_run(
        ffmpeg_bin,
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
        "-c:a", "pcm_s16le", str(wav),
    )
    opus = root / "sine.opus"
    _ffmpeg_run(ffmpeg_bin, "-i", str(wav), "-c:a", "libopus", "-b:a", "64k", "-f", "opus", str(opus))
    ogg = root / "sine.ogg"
    _ffmpeg_run(ffmpeg_bin, "-i", str(wav), "-c:a", "libvorbis", "-q:a", "2", str(ogg))
    flac = root / "sine.flac"
    _ffmpeg_run(ffmpeg_bin, "-i", str(wav), "-c:a", "flac", str(flac))
    mp3 = root / "sine.mp3"
    _ffmpeg_run(ffmpeg_bin, "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "64k", str(mp3))
    m4a = root / "sine.m4a"
    _ffmpeg_run(ffmpeg_bin, "-i", str(wav), "-c:a", "aac", "-b:a", "64k", str(m4a))
    return SimpleNamespace(root=root, wav=wav, opus=opus, ogg=ogg, flac=flac, mp3=mp3, m4a=m4a)


@pytest.fixture
def fresh_opus(media, tmp_path) -> Path:
    destination = tmp_path / "staged.opus"
    shutil.copyfile(media.opus, destination)
    return destination


def make_metadata(**overrides) -> ResolvedMetadata:
    values = dict(
        title="Café del Mar – 夜 (Edit)",
        artists=("M83", "Guest Artist"),
        album="Hurry Up, We're Dreaming",
        album_artist="M83",
        date="2011-10-18",
        track_number="3",
        disc_number="2",
        genres=("Synthpop", "Dream Pop"),
        description="Line one\nLine two: listen at https://example.com/notes",
        comment="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        youtube_id="dQw4w9WgXcQ",
        youtube_channel_id="UCchannel123",
        youtube_playlist_id="PLplaylist123",
        youtube_view_count="123456789",
        youtube_like_count="9876543",
        mb_recording_id="rec-1111-2222",
        mb_release_id="rel-3333-4444",
        mb_artist_ids=("artist-aaa", "artist-bbb", "artist-ccc"),
        isrc="USABC1234567",
        label="Mute Records",
        catalog_number="CDSTUMM123",
        provenance={"title": "youtube", "album": "musicbrainz"},
    )
    values.update(overrides)
    return ResolvedMetadata(**values)


class FakeRunner:
    """Minimal subprocess.run stand-in for deterministic failure paths."""

    def __init__(self, *, returncode: int = 0, stderr: bytes | str = b"", create_destination: bool = False):
        self.returncode = returncode
        self.stderr = stderr
        self.create_destination = create_destination
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, command, **kwargs):
        self.calls.append((list(command), kwargs))
        if self.create_destination:
            Path(command[-1]).write_bytes(b"OggS" + b"\x00" * 64)
        return subprocess.CompletedProcess(command, self.returncode, stdout=b"", stderr=self.stderr)


# ---------------------------------------------------------------------------
# encode_opus: command construction and failure classification
# ---------------------------------------------------------------------------


def test_encode_opus_builds_expected_ffmpeg_command(tmp_path):
    source = tmp_path / "input.webm"
    destination = tmp_path / "out.part"
    runner = FakeRunner(create_destination=True)
    encode_opus(source, destination, ffmpeg_bin="my-ffmpeg", timeout=42.5, runner=runner)

    assert len(runner.calls) == 1
    command, kwargs = runner.calls[0]
    assert command[0] == "my-ffmpeg"
    # No stdin, quiet banner, error-level logs, overwrite staging destination.
    assert command[1:6] == ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    assert command[command.index("-i") + 1] == str(source)
    assert command[-1] == str(destination)
    # High-quality VBR libopus, audio application, no video/metadata/chapters.
    assert "-vn" in command
    assert command[command.index("-c:a") + 1] == "libopus"
    assert command[command.index("-b:a") + 1] == "256k"
    assert command[command.index("-vbr") + 1] == "on"
    assert command[command.index("-application") + 1] == "audio"
    assert command[command.index("-map_metadata") + 1] == "-1"
    assert command[command.index("-map_chapters") + 1] == "-1"
    assert command[command.index("-f") + 1] == "opus"
    # Runner is called with a timeout and without shell interpolation.
    assert kwargs["timeout"] == 42.5
    assert kwargs["check"] is False
    assert "shell" not in kwargs


def test_encode_opus_requires_existing_destination_parent(tmp_path):
    runner = FakeRunner(create_destination=True)
    missing_parent = tmp_path / "not-created-staging"
    with pytest.raises(AudioProcessingError, match="destination directory"):
        encode_opus(tmp_path / "in.wav", missing_parent / "out.opus", runner=runner)
    assert runner.calls == []
    assert not missing_parent.exists()


def test_encode_opus_rejects_empty_binary(tmp_path):
    runner = FakeRunner(create_destination=True)
    with pytest.raises(AudioProcessingError, match="not configured"):
        encode_opus(tmp_path / "in.wav", tmp_path / "out.opus", ffmpeg_bin="  ", runner=runner)
    assert runner.calls == []


def test_encode_opus_missing_binary_raises_audio_processing_error(tmp_path):
    destination = tmp_path / "out.opus"
    missing_binary = str(tmp_path / "definitely-no-such-ffmpeg-binary")
    with pytest.raises(AudioProcessingError, match="not found"):
        encode_opus(tmp_path / "in.wav", destination, ffmpeg_bin=missing_binary)
    assert not destination.exists()


def test_encode_opus_nonzero_exit_removes_partial_and_reports_stderr(tmp_path):
    destination = tmp_path / "partial.opus"

    def failing_runner(command, **kwargs):
        Path(command[-1]).write_bytes(b"garbage-partial")
        return subprocess.CompletedProcess(
            command, 1, stdout=b"", stderr=b"[libopus] boom: encoder exploded\nmore detail"
        )

    with pytest.raises(AudioProcessingError) as excinfo:
        encode_opus(tmp_path / "in.wav", destination, runner=failing_runner)
    message = str(excinfo.value)
    assert "exit code 1" in message
    assert "boom: encoder exploded" in message
    assert not destination.exists()


def test_encode_opus_timeout_raises_and_removes_partial(tmp_path):
    destination = tmp_path / "slow.opus"
    seen_timeouts: list[object] = []

    def slow_runner(command, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        Path(command[-1]).write_bytes(b"partial output that must not survive")
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 1.0))

    with pytest.raises(AudioProcessingError, match="timed out") as excinfo:
        encode_opus(tmp_path / "in.wav", destination, timeout=3.5, runner=slow_runner)
    assert isinstance(excinfo.value.__cause__, subprocess.TimeoutExpired)
    assert seen_timeouts == [3.5]
    assert not destination.exists()


def test_encode_opus_success_without_output_file_is_an_error(tmp_path):
    destination = tmp_path / "missing-output.opus"
    runner = FakeRunner(returncode=0)
    with pytest.raises(AudioProcessingError, match="no output"):
        encode_opus(tmp_path / "in.wav", destination, runner=runner)
    assert not destination.exists()


def test_encode_opus_success_with_empty_output_file_is_an_error(tmp_path):
    destination = tmp_path / "empty-output.opus"

    def empty_runner(command, **kwargs):
        Path(command[-1]).write_bytes(b"")
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    with pytest.raises(AudioProcessingError, match="no output"):
        encode_opus(tmp_path / "in.wav", destination, runner=empty_runner)


# ---------------------------------------------------------------------------
# encode_opus: real ffmpeg
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_encode_opus_real_ffmpeg_produces_playable_opus(media, ffmpeg_bin, tmp_path):
    destination = tmp_path / "encoded.opus"
    encode_opus(media.wav, destination, ffmpeg_bin=ffmpeg_bin, timeout=60.0)

    assert destination.is_file() and destination.stat().st_size > 0
    audio = OggOpus(str(destination))
    assert audio.info.channels == 1
    assert audio.info.length == pytest.approx(1.2, abs=0.08)
    # Fresh encode: no source tags; only container/encoder bookkeeping.
    assert audio.get("title") is None
    assert audio.get("youtube_id") is None

    info = read_audio_info(destination)
    assert info == AudioInfo(
        youtube_id="", title="", artists=(), duration_seconds=1, has_artwork=False, readable=True
    )


@requires_ffmpeg
def test_encode_opus_works_when_destination_has_no_opus_suffix(media, ffmpeg_bin, tmp_path):
    destination = tmp_path / "stage.part"
    encode_opus(media.wav, destination, ffmpeg_bin=ffmpeg_bin, timeout=60.0)
    info = read_audio_info(destination)
    # Content sniffing (not the suffix) must recognise the Ogg Opus file.
    assert info.readable is True
    assert info.duration_seconds == 1


@requires_ffmpeg
def test_encode_opus_strips_source_metadata_and_artwork(media, ffmpeg_bin, tmp_path):
    tagged_source = tmp_path / "tagged-source.opus"
    shutil.copyfile(media.opus, tagged_source)
    tag_opus(
        tagged_source,
        make_metadata(),
        Artwork(data=_image_bytes("JPEG"), mime_type="image/jpeg", source="cover_art_archive"),
    )
    destination = tmp_path / "clean.opus"
    encode_opus(tagged_source, destination, ffmpeg_bin=ffmpeg_bin, timeout=60.0)

    audio = OggOpus(str(destination))
    for key in (
        "title",
        "artist",
        "album",
        "genre",
        "youtube_id",
        "comment",
        "description",
        "metadata_block_picture",
        "mb_recording_id",
    ):
        assert audio.get(key) is None, key
    info = read_audio_info(destination)
    assert info.readable is True
    assert info.title == "" and info.youtube_id == "" and info.has_artwork is False


@requires_ffmpeg
def test_encode_opus_drops_video_stream_from_source(media, ffmpeg_bin, tmp_path):
    video_source = tmp_path / "video.mp4"
    _ffmpeg_run(
        ffmpeg_bin,
        "-f", "lavfi", "-i", "testsrc=duration=1.0:size=64x64:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac", "-b:a", "64k", "-shortest",
        str(video_source),
    )
    destination = tmp_path / "audio-only.opus"
    encode_opus(video_source, destination, ffmpeg_bin=ffmpeg_bin, timeout=60.0)

    info = read_audio_info(destination)
    assert info.readable is True
    assert info.duration_seconds == 1
    if FFPROBE is not None:
        probe = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(destination)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert probe.returncode == 0
        assert probe.stdout.split() == ["audio"]


@requires_ffmpeg
def test_encode_opus_real_corrupt_source_raises(ffmpeg_bin, tmp_path):
    broken = tmp_path / "broken.webm"
    broken.write_bytes(bytes(range(256)) * 3)
    destination = tmp_path / "out.opus"
    with pytest.raises(AudioProcessingError, match="ffmpeg failed"):
        encode_opus(broken, destination, ffmpeg_bin=ffmpeg_bin, timeout=60.0)
    assert not destination.exists()


@requires_ffmpeg
def test_encode_opus_real_timeout_raises(media, ffmpeg_bin, tmp_path):
    destination = tmp_path / "too-slow.opus"
    with pytest.raises(AudioProcessingError, match="timed out"):
        encode_opus(media.wav, destination, ffmpeg_bin=ffmpeg_bin, timeout=0.001)
    assert not destination.exists()


# ---------------------------------------------------------------------------
# tag_opus
# ---------------------------------------------------------------------------


def test_tag_opus_writes_all_legacy_compatible_fields_and_jpeg_artwork(fresh_opus):
    metadata = make_metadata()
    jpeg = _image_bytes("JPEG", (80, 80))
    artwork = Artwork(data=jpeg, mime_type="image/jpeg", source="cover_art_archive")

    tag_opus(fresh_opus, metadata, artwork)

    audio = OggOpus(str(fresh_opus))
    assert audio.get("title") == [metadata.title]
    assert audio.get("artist") == ["M83", "Guest Artist"]
    assert audio.get("album") == [metadata.album]
    assert audio.get("albumartist") == ["M83"]
    assert audio.get("date") == ["2011-10-18"]
    assert audio.get("tracknumber") == ["3"]
    assert audio.get("discnumber") == ["2"]
    assert audio.get("genre") == ["Synthpop", "Dream Pop"]
    assert audio.get("comment") == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert audio.get("description") == [metadata.description]
    assert audio.get("youtube_id") == ["dQw4w9WgXcQ"]
    assert audio.get("youtube_channel_id") == ["UCchannel123"]
    assert audio.get("youtube_playlist_id") == ["PLplaylist123"]
    assert audio.get("youtube_view_count") == ["123456789"]
    assert audio.get("youtube_like_count") == ["9876543"]
    assert audio.get("mb_recording_id") == ["rec-1111-2222"]
    assert audio.get("mb_release_id") == ["rel-3333-4444"]
    # Legacy-compatible names: mb_artist_ids is one comma-joined value.
    assert audio.get("mb_artist_ids") == ["artist-aaa,artist-bbb,artist-ccc"]
    assert audio.get("isrc") == ["USABC1234567"]
    assert audio.get("label") == ["Mute Records"]
    assert audio.get("catalog_number") == ["CDSTUMM123"]

    stored = audio.get("metadata_block_picture")
    assert isinstance(stored, list) and len(stored) == 1
    picture = Picture(base64.b64decode(stored[0]))
    assert picture.type == 3
    assert picture.desc == "Cover"
    assert picture.mime == "image/jpeg"
    assert picture.data == jpeg

    info = read_audio_info(fresh_opus)
    assert info == AudioInfo(
        youtube_id="dQw4w9WgXcQ",
        title=metadata.title,
        artists=("M83", "Guest Artist"),
        duration_seconds=1,
        has_artwork=True,
        readable=True,
    )


def test_tag_opus_embeds_png_artwork_with_actual_mime(fresh_opus):
    png = _image_bytes("PNG", (40, 24), (10, 120, 220))
    tag_opus(
        fresh_opus,
        make_metadata(mb_artist_ids=("only-one",), genres=("Ambient",)),
        Artwork(data=png, mime_type="image/png", source="cover_art_archive"),
    )
    audio = OggOpus(str(fresh_opus))
    assert audio.get("genre") == ["Ambient"]
    assert audio.get("mb_artist_ids") == ["only-one"]
    stored = audio.get("metadata_block_picture")
    picture = Picture(base64.b64decode(stored[0]))
    assert picture.type == 3
    assert picture.desc == "Cover"
    assert picture.mime == "image/png"
    assert picture.data == png
    assert read_audio_info(fresh_opus).has_artwork is True


def test_tag_opus_without_artwork_and_minimal_optional_fields(media, tmp_path):
    path = tmp_path / "minimal.opus"
    shutil.copyfile(media.opus, path)
    metadata = ResolvedMetadata(
        title="Only Title",
        artists=("Solo Artist",),
        album="Only Album",
        album_artist="Solo Artist",
        date="",
        track_number="",
        disc_number="",
        genres=(),
        description="",
        comment="",
        youtube_id="abcdefghijk",
        youtube_channel_id="",
        youtube_playlist_id="",
        youtube_view_count="",
        youtube_like_count="",
    )
    tag_opus(path, metadata, None)

    audio = OggOpus(str(path))
    # Required / core identity tags are present.
    assert audio.get("title") == ["Only Title"]
    assert audio.get("artist") == ["Solo Artist"]
    assert audio.get("album") == ["Only Album"]
    assert audio.get("albumartist") == ["Solo Artist"]
    assert audio.get("youtube_id") == ["abcdefghijk"]
    # Empty optional fields are omitted entirely (no empty Vorbis comments).
    for key in (
        "date",
        "tracknumber",
        "discnumber",
        "genre",
        "comment",
        "description",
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
    ):
        assert audio.get(key) is None, key

    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="abcdefghijk",
        title="Only Title",
        artists=("Solo Artist",),
        duration_seconds=1,
        has_artwork=False,
        readable=True,
    )


def test_tag_opus_retag_replaces_managed_fields_and_clears_stale_values(fresh_opus):
    tag_opus(
        fresh_opus,
        make_metadata(),
        Artwork(data=_image_bytes("JPEG"), mime_type="image/jpeg", source="cover_art_archive"),
    )

    second = make_metadata(
        title="Second Title",
        artists=("New Artist",),
        album="",
        album_artist="",
        date="",
        track_number="",
        disc_number="",
        genres=("Jazz",),
        description="",
        comment="",
        youtube_id="newVid12345",
        youtube_channel_id="",
        youtube_playlist_id="",
        youtube_view_count="",
        youtube_like_count="",
        mb_recording_id="",
        mb_release_id="",
        mb_artist_ids=(),
        isrc="",
        label="",
        catalog_number="",
    )
    tag_opus(fresh_opus, second, None)

    audio = OggOpus(str(fresh_opus))
    assert audio.get("title") == ["Second Title"]
    assert audio.get("artist") == ["New Artist"]
    assert audio.get("genre") == ["Jazz"]
    assert audio.get("youtube_id") == ["newVid12345"]
    for key in (
        "album",
        "albumartist",
        "date",
        "tracknumber",
        "discnumber",
        "comment",
        "description",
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
    ):
        assert audio.get(key) is None, key

    info = read_audio_info(fresh_opus)
    assert info.youtube_id == "newVid12345"
    assert info.title == "Second Title"
    assert info.artists == ("New Artist",)
    assert info.has_artwork is False


def test_tag_opus_only_writes_the_target_file(fresh_opus):
    sibling = fresh_opus.parent / "sibling.txt"
    sibling.write_bytes(b"do not touch me")
    sibling_before = (sibling.read_bytes(), sibling.stat().st_mtime_ns)
    before_names = sorted(p.name for p in fresh_opus.parent.iterdir())

    tag_opus(
        fresh_opus,
        make_metadata(),
        Artwork(data=_image_bytes("PNG", (16, 16)), mime_type="image/png", source="cover_art_archive"),
    )

    after_names = sorted(p.name for p in fresh_opus.parent.iterdir())
    assert after_names == before_names
    assert (sibling.read_bytes(), sibling.stat().st_mtime_ns) == sibling_before


def test_tag_opus_handles_unicode_values_and_odd_unicode_filename(media, tmp_path):
    path = tmp_path / "Ünïcode – 曲 (Live) [abc].opus"
    shutil.copyfile(media.opus, path)
    metadata = make_metadata(
        title="Café 夜 – naïve",
        artists=("Björk", "坂本龍一"),
        album="アルバム",
        description="Zeile 1\nZeile 2 — 説明",
    )
    tag_opus(path, metadata, None)

    audio = OggOpus(str(path))
    assert audio.get("title") == ["Café 夜 – naïve"]
    assert audio.get("artist") == ["Björk", "坂本龍一"]
    assert audio.get("album") == ["アルバム"]
    assert audio.get("description") == ["Zeile 1\nZeile 2 — 説明"]
    info = read_audio_info(path)
    assert info.title == "Café 夜 – naïve"
    assert info.artists == ("Björk", "坂本龍一") and info.readable is True


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"title": ""}, "title"),
        ({"title": "   "}, "title"),
        ({"youtube_id": ""}, "youtube_id"),
        ({"youtube_id": "  "}, "youtube_id"),
    ],
)
def test_tag_opus_requires_title_and_youtube_id(fresh_opus, overrides, fragment):
    original = fresh_opus.read_bytes()
    with pytest.raises(AudioProcessingError, match=fragment):
        tag_opus(fresh_opus, make_metadata(**overrides), None)
    assert fresh_opus.read_bytes() == original


def test_tag_opus_rejects_empty_artwork_without_touching_file(fresh_opus):
    original = fresh_opus.read_bytes()
    with pytest.raises(AudioProcessingError, match="artwork"):
        tag_opus(
            fresh_opus,
            make_metadata(),
            Artwork(data=b"", mime_type="image/jpeg", source="cover_art_archive"),
        )
    assert fresh_opus.read_bytes() == original


def test_tag_opus_rejects_empty_artwork_mime(fresh_opus):
    original = fresh_opus.read_bytes()
    with pytest.raises(AudioProcessingError, match="mime"):
        tag_opus(
            fresh_opus,
            make_metadata(),
            Artwork(data=_image_bytes(), mime_type="  ", source="cover_art_archive"),
        )
    assert fresh_opus.read_bytes() == original


def test_tag_opus_missing_or_corrupt_file_raises_audio_processing_error(tmp_path):
    with pytest.raises(AudioProcessingError):
        tag_opus(tmp_path / "missing.opus", make_metadata(), None)

    corrupt = tmp_path / "corrupt.opus"
    corrupt.write_bytes(b"not an ogg opus file" * 8)
    with pytest.raises(AudioProcessingError):
        tag_opus(corrupt, make_metadata(), None)


def test_tag_opus_save_failure_is_wrapped(fresh_opus, monkeypatch):
    real = OggOpus

    class FailingSave(real):
        def save(self, *args, **kwargs):
            raise OSError("disk full while saving tags")

    monkeypatch.setattr(audio_mod, "OggOpus", FailingSave)
    with pytest.raises(AudioProcessingError, match="failed to tag"):
        tag_opus(fresh_opus, make_metadata(), None)


def test_tag_opus_verification_fails_when_tags_did_not_persist(fresh_opus, monkeypatch):
    real = OggOpus

    class SilentSave(real):
        def save(self, *args, **kwargs):
            return None  # pretend success without writing anything

    monkeypatch.setattr(audio_mod, "OggOpus", SilentSave)
    with pytest.raises(AudioProcessingError, match="verification failed"):
        tag_opus(fresh_opus, make_metadata(), None)


def test_tag_opus_verification_fails_when_youtube_id_is_dropped(fresh_opus, monkeypatch):
    real = OggOpus

    class DroppingSave(real):
        def save(self, *args, **kwargs):
            # Simulate a writer that silently drops the identity tag.
            if "youtube_id" in self.tags:
                del self.tags["youtube_id"]
            return super().save(*args, **kwargs)

    monkeypatch.setattr(audio_mod, "OggOpus", DroppingSave)
    with pytest.raises(AudioProcessingError, match="youtube_id"):
        tag_opus(fresh_opus, make_metadata(), None)


# ---------------------------------------------------------------------------
# read_audio_info: Opus and YouTube URL fallbacks
# ---------------------------------------------------------------------------


def test_read_audio_info_fresh_untagged_opus(media):
    info = read_audio_info(media.opus)
    assert info == AudioInfo(
        youtube_id="", title="", artists=(), duration_seconds=1, has_artwork=False, readable=True
    )


@requires_ffmpeg
def test_read_audio_info_duration_truncates_fractional_seconds_like_legacy_extinf(media, ffmpeg_bin, tmp_path):
    path = tmp_path / "one-point-six.opus"
    _ffmpeg_run(
        ffmpeg_bin,
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.6",
        "-c:a", "libopus", "-b:a", "48k", "-f", "opus", str(path),
    )
    info = read_audio_info(path)
    assert info.readable is True
    # Legacy #EXTINF logic used int(info.length): 1.6 s -> 1 s, never rounded up.
    assert info.duration_seconds == 1


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://music.youtube.com/watch?v=abcdEFGH123&si=xyz", "abcdEFGH123"),
        ("https://youtu.be/9bZkp7q19f0?t=42", "9bZkp7q19f0"),
        ("https://www.youtube.com/shorts/abcdefghijk", "abcdefghijk"),
        ("https://www.youtube.com/watch?feature=share&v=zyxwvutsrqp", "zyxwvutsrqp"),
        ("https://www.youtube.com/embed/ABCDEFGHIJK", "ABCDEFGHIJK"),
        ("https://www.youtube.com/live/liveVid1234", "liveVid1234"),
        ("https://www.youtube.com/watch?v=a-B_cD12345", "a-B_cD12345"),
        ("youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_read_audio_info_extracts_youtube_url_from_comment(media, tmp_path, url, expected):
    path = tmp_path / "url-comment.opus"
    shutil.copyfile(media.opus, path)
    audio = OggOpus(str(path))
    audio["comment"] = [f"Source: {url}"]
    audio.save()

    info = read_audio_info(path)
    assert info.readable is True
    assert info.youtube_id == expected


def test_read_audio_info_extracts_youtube_url_from_description(media, tmp_path):
    path = tmp_path / "url-description.opus"
    shutil.copyfile(media.opus, path)
    audio = OggOpus(str(path))
    audio["title"] = ["From Description"]
    audio["description"] = ["Watch the video at https://youtu.be/descVid1234 now"]
    audio.save()

    info = read_audio_info(path)
    assert info.readable is True
    assert info.youtube_id == "descVid1234"
    assert info.title == "From Description"


def test_read_audio_info_prefers_youtube_id_tag_over_comment_url(media, tmp_path):
    path = tmp_path / "tag-wins.opus"
    shutil.copyfile(media.opus, path)
    audio = OggOpus(str(path))
    audio["youtube_id"] = ["tagVid12345"]
    audio["comment"] = ["https://youtu.be/commentVid1"]
    audio["description"] = ["https://youtu.be/descVid9999"]
    audio.save()

    assert read_audio_info(path).youtube_id == "tagVid12345"


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abc",  # too short
        "https://youtu.be/abcdefghijkl",  # 12 chars: must not match the 11-char prefix
        "https://www.youtube.com/watch?v=tooLongVideoId",  # 15 chars
        "https://www.youtube.com/playlist?list=PL1234567890",
    ],
)
def test_read_audio_info_ignores_malformed_youtube_ids(media, tmp_path, url):
    path = tmp_path / "bad-id.opus"
    shutil.copyfile(media.opus, path)
    audio = OggOpus(str(path))
    audio["comment"] = [url]
    audio.save()
    info = read_audio_info(path)
    assert info.readable is True
    assert info.youtube_id == ""


def test_read_audio_info_ignores_non_youtube_urls(media, tmp_path):
    path = tmp_path / "other-url.opus"
    shutil.copyfile(media.opus, path)
    audio = OggOpus(str(path))
    audio["comment"] = ["https://example.com/watch?v=dQw4w9WgXcQ"]
    audio["description"] = ["https://soundcloud.com/artist/track"]
    audio.save()

    info = read_audio_info(path)
    assert info.youtube_id == ""
    assert info.readable is True


# ---------------------------------------------------------------------------
# read_audio_info: other containers
# ---------------------------------------------------------------------------


def test_read_audio_info_ogg_vorbis(media, tmp_path):
    path = tmp_path / "vorbis.ogg"
    shutil.copyfile(media.ogg, path)
    audio = OggVorbis(str(path))
    audio["title"] = ["Vorbis Song"]
    audio["artist"] = ["VA", "VB"]
    audio["youtube_id"] = ["vorbisVid12"]
    audio.save()

    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="vorbisVid12",
        title="Vorbis Song",
        artists=("VA", "VB"),
        duration_seconds=1,
        has_artwork=False,
        readable=True,
    )


def test_read_audio_info_flac_with_picture_and_comment_url(media, tmp_path):
    path = tmp_path / "song.flac"
    shutil.copyfile(media.flac, path)
    audio = FLAC(str(path))
    audio["title"] = "Flac Song"
    audio["artist"] = ["FA", "FB"]
    audio["comment"] = ["Listen: https://youtu.be/flacVid1234"]
    picture = Picture()
    picture.type = 3
    picture.mime = "image/jpeg"
    picture.desc = "Cover"
    picture.data = _image_bytes()
    audio.add_picture(picture)
    audio.save()

    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="flacVid1234",
        title="Flac Song",
        artists=("FA", "FB"),
        duration_seconds=1,
        has_artwork=True,
        readable=True,
    )


def _write_mp3_tags(path: Path, *, youtube_id: str | None = "mp3Vid12345", comment_url: str | None = None, artwork: bool = True) -> None:
    audio = MP3(str(path))
    if audio.tags is None:
        audio.add_tags()
    audio.tags.add(TIT2(encoding=3, text=["Mp3 Song"]))
    audio.tags.add(TPE1(encoding=3, text=["Mp3 Artist", "Second Artist"]))
    if youtube_id is not None:
        # Legacy-style custom TXXX frame.
        audio.tags.add(TXXX(encoding=3, desc="youtube_id", text=[youtube_id]))
    if comment_url is not None:
        audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=[f"Source: {comment_url}"]))
    if artwork:
        audio.tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=_image_bytes()))
    audio.save()


def test_read_audio_info_mp3_with_id3_tags_and_artwork(media, tmp_path):
    path = tmp_path / "tagged.mp3"
    shutil.copyfile(media.mp3, path)
    _write_mp3_tags(path)

    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="mp3Vid12345",
        title="Mp3 Song",
        artists=("Mp3 Artist", "Second Artist"),
        duration_seconds=1,
        has_artwork=True,
        readable=True,
    )


def test_read_audio_info_mp3_falls_back_to_comment_url_without_artwork(media, tmp_path):
    path = tmp_path / "tagged-url.mp3"
    shutil.copyfile(media.mp3, path)
    _write_mp3_tags(
        path,
        youtube_id=None,
        comment_url="https://music.youtube.com/watch?v=mp3Vid12345",
        artwork=False,
    )

    info = read_audio_info(path)
    assert info.youtube_id == "mp3Vid12345"
    assert info.title == "Mp3 Song"
    assert info.artists == ("Mp3 Artist", "Second Artist")
    assert info.has_artwork is False
    assert info.readable is True


def test_read_audio_info_mp3_without_any_tags_is_readable(media, tmp_path):
    path = tmp_path / "untagged.mp3"
    shutil.copyfile(media.mp3, path)
    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="", title="", artists=(), duration_seconds=1, has_artwork=False, readable=True
    )


def _write_m4a_tags(path: Path, *, youtube_id: str | None = "m4aVid12345", comment_url: str | None = None, artwork: bool = True) -> None:
    audio = MP4(str(path))
    audio["\xa9nam"] = ["M4A Song"]
    audio["\xa9ART"] = ["M4A Artist", "M4A Guest"]
    if youtube_id is not None:
        audio["----:com.apple.iTunes:youtube_id"] = [MP4FreeForm(youtube_id.encode("utf-8"))]
    if comment_url is not None:
        audio["\xa9cmt"] = [f"Source: {comment_url}"]
    if artwork:
        audio["covr"] = [MP4Cover(_image_bytes(), imageformat=MP4Cover.FORMAT_JPEG)]
    audio.save()


def test_read_audio_info_m4a_with_freeform_tag_and_cover(media, tmp_path):
    path = tmp_path / "tagged.m4a"
    shutil.copyfile(media.m4a, path)
    _write_m4a_tags(path)

    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="m4aVid12345",
        title="M4A Song",
        artists=("M4A Artist", "M4A Guest"),
        duration_seconds=1,
        has_artwork=True,
        readable=True,
    )


def test_read_audio_info_m4a_falls_back_to_comment_url(media, tmp_path):
    path = tmp_path / "tagged-url.m4a"
    shutil.copyfile(media.m4a, path)
    _write_m4a_tags(
        path,
        youtube_id=None,
        comment_url="https://youtu.be/m4aVid12345",
        artwork=False,
    )

    info = read_audio_info(path)
    assert info.youtube_id == "m4aVid12345"
    assert info.title == "M4A Song"
    assert info.artists == ("M4A Artist", "M4A Guest")
    assert info.has_artwork is False
    assert info.readable is True


def test_read_audio_info_untagged_m4a_is_readable(media, tmp_path):
    path = tmp_path / "untagged.m4a"
    shutil.copyfile(media.m4a, path)
    info = read_audio_info(path)
    assert info.readable is True
    assert info.duration_seconds == 1
    assert info.title == "" and info.artists == () and info.youtube_id == ""
    assert info.has_artwork is False


def test_read_audio_info_wav_is_readable(media, tmp_path):
    path = tmp_path / "sine.wav"
    shutil.copyfile(media.wav, path)
    info = read_audio_info(path)
    assert info == AudioInfo(
        youtube_id="", title="", artists=(), duration_seconds=1, has_artwork=False, readable=True
    )


def test_read_audio_info_odd_filenames_and_content_sniffing(media, tmp_path):
    names = [
        "Ünïcode – 曲 (Live) [abc].opus",
        "no_extension_file",
        "track.OPUS",
        "actually-opus.ogg",
        "looks-like-mp3.mp3",
    ]
    for name in names:
        path = tmp_path / name
        shutil.copyfile(media.opus, path)
        info = read_audio_info(path)
        assert info.readable is True, name
        assert info.duration_seconds == 1, name
        assert info.youtube_id == "", name


# ---------------------------------------------------------------------------
# read_audio_info: malformed inputs never raise
# ---------------------------------------------------------------------------


def test_read_audio_info_malformed_inputs_return_defaults(media, tmp_path):
    corrupt_opus = tmp_path / "corrupt.opus"
    corrupt_opus.write_bytes(b"this is definitely not an ogg opus file" * 4)
    empty_opus = tmp_path / "empty.opus"
    empty_opus.write_bytes(b"")
    corrupt_flac = tmp_path / "corrupt.flac"
    corrupt_flac.write_bytes(b"fLaC" + b"\x00" * 16)
    text_mp3 = tmp_path / "notes.mp3"
    text_mp3.write_text("just some text, not audio", encoding="utf-8")
    corrupt_m4a = tmp_path / "corrupt.m4a"
    corrupt_m4a.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    truncated_opus = tmp_path / "truncated.opus"
    truncated_opus.write_bytes(media.opus.read_bytes()[:48])

    candidates = [
        corrupt_opus,
        empty_opus,
        corrupt_flac,
        text_mp3,
        corrupt_m4a,
        truncated_opus,
        tmp_path / "missing.opus",
        tmp_path / "missing.flac",
        tmp_path / "missing.mp3",
        tmp_path / "missing.m4a",
        tmp_path,  # a directory
    ]
    for candidate in candidates:
        info = read_audio_info(candidate)
        assert info == AudioInfo(), candidate
        assert info.readable is False
        assert info.duration_seconds == -1
        assert info.has_artwork is False


def test_read_audio_info_never_raises_for_weird_path_objects(tmp_path):
    for candidate in (None, 123, "", tmp_path / ("x" * 240 + ".opus")):
        info = read_audio_info(candidate)  # type: ignore[arg-type]
        assert info == AudioInfo()


def test_read_audio_info_is_read_only(media, tmp_path):
    path = tmp_path / "readonly-check.opus"
    shutil.copyfile(media.opus, path)
    tag_opus(path, make_metadata(), Artwork(data=_image_bytes(), mime_type="image/jpeg", source="cover_art_archive"))
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    names_before = sorted(p.name for p in tmp_path.iterdir())

    info = read_audio_info(path)

    assert info.readable is True and info.has_artwork is True
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == names_before
