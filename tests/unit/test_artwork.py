"""Fake-session tests for artwork resolution (no live network, Pillow fixtures)."""

from __future__ import annotations

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from ytm_sync.adapters import artwork as artwork_mod
from ytm_sync.adapters.artwork import ArtworkError, ArtworkResolver
from ytm_sync.models import (
    ARTWORK_SOURCE_COVER_ART_ARCHIVE,
    ARTWORK_SOURCE_YOUTUBE,
    Artwork,
)

CAA_BASE = "https://coverartarchive.org/release/"
RELEASE_ID = "11111111-2222-3333-4444-555555555555"
CAA_URL = f"{CAA_BASE}{RELEASE_ID}/front-500"
THUMB_URL = "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg"
UA = "ytm-sync/0.1.0 ( https://example.test/contact )"


# ---------------------------------------------------------------------------
# Fakes and image helpers
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers if headers is not None else {}


class FakeSession:
    """Queue of responses/exceptions; records every GET call."""

    def __init__(self, responses=None, *, exc: BaseException | None = None):
        self.responses = list(responses or [])
        self.exc = exc
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        if self.exc is not None:
            raise self.exc
        if not self.responses:
            raise AssertionError(f"unexpected GET {url!r}")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class RaisingSession:
    """Session whose ``get`` raises whatever exception factory it is given."""

    def __init__(self, exc: BaseException):
        self.exc = exc
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        raise self.exc


def make_image(
    fmt: str = "JPEG",
    size: tuple[int, int] = (320, 180),
    color: tuple[int, ...] = (220, 40, 40),
    mode: str = "RGB",
) -> bytes:
    image = Image.new(mode, size, color)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def image_response(data: bytes, content_type: str | None = "image/jpeg", status: int = 200) -> FakeResponse:
    headers = {} if content_type is None else {"Content-Type": content_type}
    return FakeResponse(status, data, headers)


def decode(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def color_close(actual: tuple[int, ...], expected: tuple[int, ...], tolerance: int = 35) -> bool:
    return all(abs(a - e) <= tolerance for a, e in zip(actual, expected))


def resolver_for(session, *, timeout: float = 7.5, user_agent: str = UA) -> ArtworkResolver:
    return ArtworkResolver(timeout=timeout, user_agent=user_agent, session=session)


# ---------------------------------------------------------------------------
# Cover Art Archive success paths
# ---------------------------------------------------------------------------


def test_caa_jpeg_returned_unchanged_with_detected_mime_and_request_contract():
    jpeg = make_image("JPEG", (300, 300))
    session = FakeSession([image_response(jpeg, "image/jpeg")])
    resolver = resolver_for(session)

    art = resolver.resolve(
        mb_release_id=RELEASE_ID,
        thumbnail_path="/does/not/matter.webp",
        thumbnail_url=THUMB_URL,
    )

    assert isinstance(art, Artwork)
    assert art.source == ARTWORK_SOURCE_COVER_ART_ARCHIVE
    assert art.mime_type == "image/jpeg"
    assert art.data == jpeg  # original bytes preserved
    # CAA wins; the thumbnail URL is never fetched.
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url == CAA_URL
    assert kwargs["timeout"] == 7.5
    assert kwargs["allow_redirects"] is True
    assert kwargs["headers"]["User-Agent"] == UA
    assert kwargs["headers"]["Accept"].startswith("image/")


def test_caa_png_returns_original_png_bytes_and_actual_mime_even_if_declared_jpeg():
    png = make_image("PNG", (120, 90), (20, 140, 220))
    session = FakeSession([image_response(png, "image/jpeg")])
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_COVER_ART_ARCHIVE
    assert art.mime_type == "image/png"  # detected from bytes, not the header
    assert art.data == png


@pytest.mark.parametrize("content_type", ["image/png", "image/png; charset=binary", "IMAGE/PNG"])
def test_caa_declared_content_type_accepts_parameters_and_case(content_type):
    png = make_image("PNG", (64, 64), (10, 200, 10))
    session = FakeSession([image_response(png, content_type)])
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID)
    assert art is not None
    assert art.mime_type == "image/png"
    assert art.data == png


def test_caa_accepts_lowercase_header_name():
    jpeg = make_image("JPEG", (64, 64))
    session = FakeSession([FakeResponse(200, jpeg, {"content-type": "image/jpeg"})])
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID)
    assert art is not None
    assert art.source == ARTWORK_SOURCE_COVER_ART_ARCHIVE
    assert art.mime_type == "image/jpeg"


@pytest.mark.parametrize(
    "fmt, declared, tolerance",
    [
        ("WEBP", "image/webp", 35),
        ("GIF", "image/gif", 35),
        ("BMP", "image/bmp", 35),
        ("WEBP", "image/jpeg", 35),  # actual format decides, not declared
    ],
)
def test_caa_non_jpeg_png_formats_converted_to_jpeg(fmt, declared, tolerance):
    original = make_image(fmt, (96, 64), (30, 160, 60))
    session = FakeSession([image_response(original, declared)])
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_COVER_ART_ARCHIVE
    assert art.mime_type == "image/jpeg"
    assert art.data != original
    decoded = decode(art.data)
    assert decoded.format == "JPEG"
    assert decoded.mode == "RGB"
    assert decoded.size == (96, 64)
    assert color_close(decoded.getpixel((48, 32)), (30, 160, 60), tolerance)


# ---------------------------------------------------------------------------
# CAA validation failures -> thumbnail fallback
# ---------------------------------------------------------------------------


def test_caa_html_masquerading_as_image_is_rejected_and_thumbnail_used(tmp_path):
    staging = tmp_path / "thumb.jpg"
    staging.write_bytes(make_image("JPEG", (320, 180)))
    html = b"<!DOCTYPE html><html><body>Not an image at all</body></html>"
    session = FakeSession([image_response(html, "image/jpeg")])

    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID, thumbnail_path=staging)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    assert art.mime_type == "image/jpeg"
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (180, 180)
    assert len(session.calls) == 1  # thumbnail came from the staging file


@pytest.mark.parametrize(
    "declared",
    [None, "", "text/html", "text/plain", "application/octet-stream", "image", "imagex/jpeg"],
)
def test_caa_non_image_declared_content_type_rejected_even_with_jpeg_body(tmp_path, declared):
    staging = tmp_path / "thumb.jpg"
    staging.write_bytes(make_image("JPEG", (320, 180), (20, 30, 220)))
    jpeg = make_image("JPEG", (64, 64), (220, 20, 20))
    session = FakeSession([image_response(jpeg, declared)])

    art = resolver_for(session).resolve(
        mb_release_id=RELEASE_ID,
        thumbnail_path=staging,
        thumbnail_url=THUMB_URL,
    )

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    # The staging thumbnail (blue) is used, not the rejected CAA JPEG (red).
    decoded = decode(art.data)
    assert decoded.size == (180, 180)
    assert color_close(decoded.getpixel((90, 90)), (20, 30, 220))
    assert len(session.calls) == 1  # only the CAA request; no thumbnail URL fetch


def test_caa_declared_image_but_empty_body_falls_back_to_url(tmp_path):
    url_jpeg = make_image("JPEG", (200, 100), (10, 180, 20))
    session = FakeSession(
        [
            image_response(b"", "image/jpeg"),
            image_response(url_jpeg, "image/jpeg"),
        ]
    )
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID, thumbnail_url=THUMB_URL)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (100, 100)
    assert [call[0] for call in session.calls] == [CAA_URL, THUMB_URL]


def test_caa_truncated_jpeg_rejected_and_url_thumbnail_used(tmp_path):
    jpeg = make_image("JPEG", (300, 300), (220, 30, 30))
    truncated = jpeg[: len(jpeg) // 2]
    url_jpeg = make_image("JPEG", (160, 160), (30, 30, 220))
    session = FakeSession(
        [
            image_response(truncated, "image/jpeg"),
            image_response(url_jpeg, "image/jpeg"),
        ]
    )
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID, thumbnail_url=THUMB_URL)
    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    assert color_close(decode(art.data).getpixel((80, 80)), (30, 30, 220))


@pytest.mark.parametrize("status", [204, 301, 302, 307, 400, 403, 404, 429, 500, 503])
def test_caa_non_200_status_falls_back_to_thumbnail_file(tmp_path, status):
    staging = tmp_path / "thumb.webp"
    staging.write_bytes(make_image("WEBP", (240, 120), (180, 60, 20)))
    # Even a valid JPEG body is ignored when the status is not 200.
    session = FakeSession([image_response(make_image("JPEG", (64, 64)), "image/jpeg", status=status)])

    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID, thumbnail_path=staging)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (120, 120)
    assert color_close(decoded.getpixel((60, 60)), (180, 60, 20))
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "exc",
    [
        requests.Timeout("read timed out"),
        requests.ConnectionError("connection reset"),
        requests.exceptions.SSLError("bad certificate"),
        requests.RequestException("generic transport failure"),
        OSError("network down"),
        RuntimeError("unexpected session failure"),
    ],
)
def test_caa_transport_errors_never_raise_and_fall_back(tmp_path, exc):
    staging = tmp_path / "thumb.png"
    staging.write_bytes(make_image("PNG", (160, 80), (40, 120, 220)))
    session = RaisingSession(exc)

    art = resolver_for(session).resolve(
        mb_release_id=RELEASE_ID,
        thumbnail_path=staging,
        thumbnail_url=THUMB_URL,
    )

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (80, 80)
    assert [call[0] for call in session.calls] == [CAA_URL]  # URL thumbnail not needed


# ---------------------------------------------------------------------------
# YouTube thumbnail fallback: staging file
# ---------------------------------------------------------------------------


def test_staging_thumbnail_is_center_cropped_square_rgb_jpeg(tmp_path):
    # 300x100: red | green | blue vertical thirds.  The centre square is the
    # middle 100x100 slice, so every output pixel must be green.
    image = Image.new("RGB", (300, 100))
    image.paste((220, 20, 20), (0, 0, 100, 100))
    image.paste((20, 200, 20), (100, 0, 200, 100))
    image.paste((20, 20, 220), (200, 0, 300, 100))
    staging = tmp_path / "thumb.png"
    image.save(staging, format="PNG")
    session = FakeSession()

    art = resolver_for(session).resolve(thumbnail_path=staging)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    assert art.mime_type == "image/jpeg"
    decoded = decode(art.data)
    assert decoded.format == "JPEG"
    assert decoded.mode == "RGB"
    assert decoded.size == (100, 100)
    for point in [(0, 0), (50, 50), (99, 99), (10, 90), (99, 0)]:
        assert color_close(decoded.getpixel(point), (20, 200, 20), 30), point
    assert session.calls == []


@pytest.mark.parametrize(
    "size, expected_side",
    [
        ((320, 180), 180),  # landscape
        ((180, 320), 180),  # portrait
        ((300, 100), 100),
        ((100, 300), 100),
        ((128, 128), 128),  # already square
    ],
)
def test_thumbnail_square_dimensions(tmp_path, size, expected_side):
    staging = tmp_path / "thumb.jpg"
    staging.write_bytes(make_image("JPEG", size, (90, 140, 200)))
    art = resolver_for(FakeSession()).resolve(thumbnail_path=staging)
    assert art is not None
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB"
    assert decoded.size == (expected_side, expected_side)


def test_staging_thumbnail_vertical_center_crop(tmp_path):
    # 100x300: red | green | blue horizontal thirds -> centre square is green.
    image = Image.new("RGB", (100, 300))
    image.paste((220, 20, 20), (0, 0, 100, 100))
    image.paste((20, 200, 20), (0, 100, 100, 200))
    image.paste((20, 20, 220), (0, 200, 100, 300))
    staging = tmp_path / "tall.png"
    image.save(staging, format="PNG")
    art = resolver_for(FakeSession()).resolve(thumbnail_path=staging)
    assert art is not None
    decoded = decode(art.data)
    assert decoded.size == (100, 100)
    assert color_close(decoded.getpixel((50, 50)), (20, 200, 20), 30)


def test_staging_webp_and_png_thumbnails_are_supported(tmp_path):
    for index, fmt in enumerate(("WEBP", "PNG")):
        staging = tmp_path / f"thumb-{index}.{fmt.lower()}"
        staging.write_bytes(make_image(fmt, (240, 160), (50, 170, 90)))
        art = resolver_for(FakeSession()).resolve(thumbnail_path=staging)
        assert art is not None, fmt
        decoded = decode(art.data)
        assert decoded.format == "JPEG" and decoded.size == (160, 160), fmt
        assert color_close(decoded.getpixel((80, 80)), (50, 170, 90)), fmt


def test_staging_rgba_png_is_flattened_to_rgb_jpeg(tmp_path):
    # Fully transparent pixels become white when flattened for JPEG.
    staging = tmp_path / "alpha.png"
    make_alpha = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
    make_alpha.save(staging, format="PNG")
    art = resolver_for(FakeSession()).resolve(thumbnail_path=staging)
    assert art is not None
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB" and decoded.size == (80, 80)
    pixel = decoded.getpixel((40, 40))
    assert all(channel >= 245 for channel in pixel), pixel


def test_staging_thumbnail_preferred_over_thumbnail_url(tmp_path):
    staging = tmp_path / "thumb.jpg"
    staging.write_bytes(make_image("JPEG", (120, 120), (230, 30, 30)))
    session = FakeSession([image_response(make_image("JPEG", (120, 120), (30, 30, 230)), "image/jpeg")])
    art = resolver_for(session).resolve(thumbnail_path=staging, thumbnail_url=THUMB_URL)
    assert art is not None
    assert color_close(decode(art.data).getpixel((60, 60)), (230, 30, 30))
    assert session.calls == []


@pytest.mark.parametrize("kind", ["missing", "corrupt", "empty", "directory"])
def test_unusable_staging_thumbnail_falls_back_to_url(tmp_path, kind):
    staging = tmp_path / ("missing.webp" if kind == "missing" else f"bad-{kind}")
    if kind == "corrupt":
        staging.write_bytes(b"this is not an image")
    elif kind == "empty":
        staging.write_bytes(b"")
    elif kind == "directory":
        staging.mkdir()
    url_jpeg = make_image("JPEG", (200, 100), (30, 170, 220))
    session = FakeSession([image_response(url_jpeg, "image/jpeg")])

    art = resolver_for(session).resolve(thumbnail_path=staging, thumbnail_url=THUMB_URL)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (100, 100)
    assert color_close(decoded.getpixel((50, 50)), (30, 170, 220))
    assert [call[0] for call in session.calls] == [THUMB_URL]


# ---------------------------------------------------------------------------
# YouTube thumbnail fallback: URL
# ---------------------------------------------------------------------------


def test_thumbnail_url_fetch_is_cropped_to_square_jpeg_with_timeout_and_ua():
    url_jpeg = make_image("JPEG", (320, 180), (200, 90, 40))
    session = FakeSession([image_response(url_jpeg, "image/jpeg")])
    resolver = resolver_for(session, timeout=3.25)

    art = resolver.resolve(thumbnail_url=THUMB_URL)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    assert art.mime_type == "image/jpeg"
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB" and decoded.size == (180, 180)
    assert color_close(decoded.getpixel((90, 90)), (200, 90, 40))
    assert len(session.calls) == 1
    url, kwargs = session.calls[0]
    assert url == THUMB_URL
    assert kwargs["timeout"] == 3.25
    assert kwargs["allow_redirects"] is True
    assert kwargs["headers"]["User-Agent"] == UA


def test_thumbnail_url_accepts_webp_and_rgba_png_and_converts_to_jpeg():
    webp = make_image("WEBP", (320, 180), (40, 160, 80))
    session = FakeSession([image_response(webp, "image/webp")])
    art = resolver_for(session).resolve(thumbnail_url=THUMB_URL)
    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE and art.mime_type == "image/jpeg"
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (180, 180)
    assert color_close(decoded.getpixel((90, 90)), (40, 160, 80))

    rgba = Image.new("RGBA", (200, 100), (20, 60, 200, 255))
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG")
    session = FakeSession([image_response(buffer.getvalue(), "image/png")])
    art = resolver_for(session).resolve(thumbnail_url=THUMB_URL)
    assert art is not None
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB" and decoded.size == (100, 100)
    assert color_close(decoded.getpixel((50, 50)), (20, 60, 200))


def test_caa_failure_then_thumbnail_url_success():
    url_jpeg = make_image("JPEG", (160, 90), (180, 120, 30))
    session = FakeSession(
        [
            image_response(b"not found", "text/html", status=404),
            image_response(url_jpeg, "image/jpeg"),
        ]
    )
    art = resolver_for(session).resolve(mb_release_id=RELEASE_ID, thumbnail_url=THUMB_URL)
    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    decoded = decode(art.data)
    assert decoded.size == (90, 90)
    assert color_close(decoded.getpixel((45, 45)), (180, 120, 30))
    assert [call[0] for call in session.calls] == [CAA_URL, THUMB_URL]
    assert all(call[1]["timeout"] == 7.5 for call in session.calls)


@pytest.mark.parametrize("status", [204, 301, 403, 404, 500, 503])
def test_thumbnail_url_non_200_returns_none(status):
    session = FakeSession([image_response(make_image("JPEG", (64, 64)), "image/jpeg", status=status)])
    art = resolver_for(session).resolve(thumbnail_url=THUMB_URL)
    assert art is None
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "body, content_type",
    [
        (b"<html>not an image</html>", "text/html"),
        (b"<html>not an image</html>", "image/jpeg"),  # masquerading
        (b"", "image/jpeg"),
        (b"\xff\xd8\xff\xe0 truncated", "image/jpeg"),
    ],
)
def test_thumbnail_url_unusable_payload_returns_none(body, content_type):
    session = FakeSession([image_response(body, content_type)])
    assert resolver_for(session).resolve(thumbnail_url=THUMB_URL) is None


@pytest.mark.parametrize(
    "exc",
    [
        requests.Timeout("slow"),
        requests.ConnectionError("refused"),
        requests.RequestException("boom"),
        OSError("network down"),
    ],
)
def test_thumbnail_url_transport_error_returns_none_without_raising(exc):
    session = RaisingSession(exc)
    art = resolver_for(session).resolve(thumbnail_url=THUMB_URL)
    assert art is None
    assert len(session.calls) == 1


@pytest.mark.parametrize("url", ["", "   ", None, "file:///etc/passwd", "C:\\thumb.jpg", "ftp://host/x.jpg"])
def test_non_http_thumbnail_urls_are_ignored(url):
    session = FakeSession()
    art = resolver_for(session).resolve(thumbnail_url=url)
    assert art is None
    assert session.calls == []


# ---------------------------------------------------------------------------
# Everything unusable / never raises
# ---------------------------------------------------------------------------


def test_no_sources_returns_none_without_any_request():
    session = FakeSession()
    resolver = resolver_for(session)
    assert resolver.resolve() is None
    assert resolver.resolve(mb_release_id="   ", thumbnail_url="  ") is None
    assert session.calls == []


def test_default_session_construction_makes_no_network_call():
    # No sources: the resolver must not touch the network (or raise) even
    # when constructed without an injected session.
    resolver = ArtworkResolver()
    assert resolver.resolve() is None
    assert resolver.resolve(mb_release_id="", thumbnail_url="", thumbnail_path=None) is None


def test_default_requests_get_is_used_when_no_session_is_injected(monkeypatch):
    # Team convention: with session=None the module-level requests.get is
    # called, so tests can monkeypatch it instead of injecting a fake session.
    jpeg = make_image("JPEG", (160, 160), (10, 20, 30))
    calls: list[tuple[str, dict]] = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return image_response(jpeg, "image/jpeg")

    monkeypatch.setattr(artwork_mod.requests, "get", fake_get)
    art = ArtworkResolver(timeout=4.5, user_agent=UA).resolve(mb_release_id=RELEASE_ID)

    assert art is not None
    assert art.source == ARTWORK_SOURCE_COVER_ART_ARCHIVE and art.mime_type == "image/jpeg"
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == CAA_URL
    assert kwargs["timeout"] == 4.5
    assert kwargs["allow_redirects"] is True
    assert kwargs["headers"]["User-Agent"] == UA


def test_all_sources_unusable_returns_none_and_tries_caa_then_url(tmp_path):
    staging = tmp_path / "bad-thumb.bin"
    staging.write_bytes(b"garbage")
    html = b"<html><body>no art here</body></html>"
    session = FakeSession(
        [
            image_response(html, "image/jpeg"),  # CAA masquerading HTML
            image_response(html, "text/html"),  # thumbnail URL HTML
        ]
    )
    art = resolver_for(session).resolve(
        mb_release_id=RELEASE_ID,
        thumbnail_path=staging,
        thumbnail_url=THUMB_URL,
    )
    assert art is None
    assert [call[0] for call in session.calls] == [CAA_URL, THUMB_URL]


def test_caa_404_with_no_thumbnail_returns_none():
    session = FakeSession([FakeResponse(404, b"not found", {"Content-Type": "text/plain"})])
    assert resolver_for(session).resolve(mb_release_id=RELEASE_ID) is None
    assert len(session.calls) == 1


def test_session_raising_unexpected_error_on_every_call_returns_none(tmp_path):
    session = RaisingSession(RuntimeError("totally unexpected"))
    staging = tmp_path / "thumb.jpg"
    staging.write_bytes(make_image("JPEG", (64, 64)))
    art = resolver_for(session).resolve(
        mb_release_id=RELEASE_ID,
        thumbnail_path=tmp_path / "missing.jpg",
        thumbnail_url=THUMB_URL,
    )
    assert art is None
    assert [call[0] for call in session.calls] == [CAA_URL, THUMB_URL]


def test_release_id_is_url_quoted_and_whitespace_stripped():
    session = FakeSession([FakeResponse(404, b"", {"Content-Type": "text/plain"})])
    resolver_for(session).resolve(mb_release_id="  abc/def?x=1&y=2  ")
    assert len(session.calls) == 1
    assert session.calls[0][0] == f"{CAA_BASE}abc%2Fdef%3Fx%3D1%26y%3D2/front-500"


def test_whitespace_release_id_skips_caa_and_uses_thumbnail_url():
    url_jpeg = make_image("JPEG", (100, 100), (100, 180, 40))
    session = FakeSession([image_response(url_jpeg, "image/jpeg")])
    art = resolver_for(session).resolve(mb_release_id="   ", thumbnail_url=THUMB_URL)
    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE
    assert [call[0] for call in session.calls] == [THUMB_URL]


def test_unusual_input_types_return_none_instead_of_raising(tmp_path):
    session = FakeSession()
    resolver = resolver_for(session)
    assert resolver.resolve(mb_release_id=None, thumbnail_path=123, thumbnail_url=456) is None  # type: ignore[arg-type]
    assert resolver.resolve(thumbnail_path=tmp_path) is None  # directory
    assert session.calls == []


def test_artwork_error_is_an_exception_type():
    assert issubclass(ArtworkError, RuntimeError)
    assert artwork_mod.COVER_ART_ARCHIVE_FRONT_URL.startswith("https://coverartarchive.org/release/")


# ---------------------------------------------------------------------------
# Real requests.Session against a local HTTP server (no external network)
# ---------------------------------------------------------------------------


@pytest.fixture
def local_art_server():
    jpeg = make_image("JPEG", (320, 180), (200, 60, 40))
    webp = make_image("WEBP", (320, 180), (40, 60, 200))
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            seen.append({"path": self.path, "user_agent": self.headers.get("User-Agent")})
            if self.path == "/redirect.jpg":
                self.send_response(302)
                self.send_header("Location", "/thumb.jpg")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/thumb.jpg":
                body, content_type, status = jpeg, "image/jpeg", 200
            elif self.path == "/thumb.webp":
                body, content_type, status = webp, "image/webp", 200
            elif self.path == "/html":
                body, content_type, status = b"<html>not an image</html>", "text/html", 200
            else:
                body, content_type, status = b"missing", "text/plain", 404
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002 - silence test server
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            base_url=f"http://127.0.0.1:{server.server_address[1]}",
            seen=seen,
            jpeg=jpeg,
            webp=webp,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_requests_get_follows_redirects_and_sends_timeout_and_user_agent(local_art_server):
    # No injected session: the resolver's default module-level requests.get is
    # used against a local HTTP server, proving redirects/headers/timeout kwargs
    # are accepted by requests for the YouTube-thumbnail fallback.
    resolver = ArtworkResolver(timeout=5.0, user_agent=UA)

    art = resolver.resolve(thumbnail_url=f"{local_art_server.base_url}/redirect.jpg")

    assert art is not None
    assert art.source == ARTWORK_SOURCE_YOUTUBE and art.mime_type == "image/jpeg"
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB" and decoded.size == (180, 180)
    assert color_close(decoded.getpixel((90, 90)), (200, 60, 40))
    assert [entry["path"] for entry in local_art_server.seen] == ["/redirect.jpg", "/thumb.jpg"]
    assert all(entry["user_agent"] == UA for entry in local_art_server.seen)


def test_real_requests_get_handles_webp_and_http_errors(local_art_server):
    resolver = ArtworkResolver(timeout=5.0, user_agent=UA)

    art = resolver.resolve(thumbnail_url=f"{local_art_server.base_url}/thumb.webp")
    assert art is not None
    decoded = decode(art.data)
    assert decoded.format == "JPEG" and decoded.size == (180, 180)
    assert color_close(decoded.getpixel((90, 90)), (40, 60, 200))

    assert resolver.resolve(thumbnail_url=f"{local_art_server.base_url}/missing") is None
    assert resolver.resolve(thumbnail_url=f"{local_art_server.base_url}/html") is None
    assert [entry["path"] for entry in local_art_server.seen] == ["/thumb.webp", "/missing", "/html"]
    assert all(entry["user_agent"] == UA for entry in local_art_server.seen)
