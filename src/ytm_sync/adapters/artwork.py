"""Cover art resolution: Cover Art Archive first, cropped YouTube thumbnail fallback.

``ArtworkResolver.resolve`` never raises into the publish pipeline: a track
without usable artwork still saves.  Network errors, non-200 responses,
non-image declared content types, HTML masquerading as an image and
undecodable bytes are all treated as "this source is unusable" and the next
source is tried.

Precedence
----------
1. Cover Art Archive ``front-500`` for the selected MusicBrainz release id:
   HTTP 200, declared ``image/*`` content type, and the actual bytes must
   decode with Pillow.  JPEG/PNG bytes are returned unchanged with their
   *actual* detected MIME type; other decodable formats are re-encoded to JPEG.
2. YouTube thumbnail from the staging file (``thumbnail_path``), if readable.
3. YouTube thumbnail fetched from ``thumbnail_url``.
4. ``None``.

Thumbnails are always center-cropped to a square, converted to RGB and saved
as JPEG (quality 90), with source ``youtube_thumbnail``.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from PIL import Image

from ..models import ARTWORK_SOURCE_COVER_ART_ARCHIVE, ARTWORK_SOURCE_YOUTUBE, Artwork

__all__ = ["ArtworkError", "ArtworkResolver", "COVER_ART_ARCHIVE_FRONT_URL"]

logger = logging.getLogger(__name__)

COVER_ART_ARCHIVE_FRONT_URL = "https://coverartarchive.org/release/{release_id}/front-500"
_CAA_ACCEPT = "image/jpeg,image/png,image/webp,image/*;q=0.8"
_CAA_JPEG_QUALITY = 90
_THUMBNAIL_JPEG_QUALITY = 90


class ArtworkError(RuntimeError):
    """Internal signal that a candidate image is unusable.

    Raised by the validation/crop helpers and always caught inside
    :meth:`ArtworkResolver.resolve`; callers of the resolver never see it.
    """


# ---------------------------------------------------------------------------
# HTTP helpers (all failures become ``None`` / ``ArtworkError``, never raise)
# ---------------------------------------------------------------------------


def _header(response: Any, name: str) -> str:
    """Case-insensitive response header lookup that works with any fake object."""

    headers = getattr(response, "headers", None)
    if not headers:
        return ""
    try:
        value = headers.get(name)
    except Exception:
        value = None
    if value is not None:
        return str(value)
    try:
        items = list(headers.items())
    except Exception:
        return ""
    wanted = name.lower()
    for key, item_value in items:
        if str(key).lower() == wanted:
            return "" if item_value is None else str(item_value)
    return ""


def _status_code(response: Any) -> int | None:
    try:
        return int(getattr(response, "status_code"))
    except (TypeError, ValueError, AttributeError):
        return None


def _body_bytes(response: Any) -> bytes:
    raw = getattr(response, "content", None)
    if raw is None:
        return b""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    try:
        return bytes(raw)
    except Exception:
        return b""


# ---------------------------------------------------------------------------
# Pillow helpers
# ---------------------------------------------------------------------------


def _decode_image(data: bytes) -> tuple[Image.Image, str]:
    """Fully decode image bytes; return the image and its Pillow format name."""

    if not data:
        raise ArtworkError("empty image payload")
    try:
        image = Image.open(io.BytesIO(data))
        fmt = (image.format or "").upper()
        image.load()  # force a real decode, not just a header check
    except Exception as exc:
        raise ArtworkError(f"payload is not a decodable image: {exc}") from exc
    try:
        width, height = image.size
    except Exception as exc:  # pragma: no cover - defensive
        raise ArtworkError(f"image has no usable dimensions: {exc}") from exc
    if width < 1 or height < 1:
        raise ArtworkError("image has empty dimensions")
    return image, fmt


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert any decoded image to RGB, compositing transparency onto white."""

    try:
        if image.mode == "RGB":
            return image.copy()
        has_alpha = image.mode in ("RGBA", "LA", "PA") or (
            image.mode == "P" and "transparency" in image.info
        )
        if has_alpha:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            background.alpha_composite(rgba)
            return background.convert("RGB")
        return image.convert("RGB")
    except Exception as exc:
        raise ArtworkError(f"could not convert image to RGB: {exc}") from exc


def _encode_jpeg(image: Image.Image, *, quality: int) -> bytes:
    rgb = _to_rgb(image)
    output = io.BytesIO()
    try:
        rgb.save(output, format="JPEG", quality=quality)
    except Exception as exc:
        raise ArtworkError(f"could not encode JPEG: {exc}") from exc
    data = output.getvalue()
    if not data:
        raise ArtworkError("JPEG encoder produced no data")
    return data


def _validated_caa_image(data: bytes) -> tuple[bytes, str]:
    """Validate CAA bytes with Pillow and return ``(bytes, actual_mime)``.

    JPEG and PNG are passed through untouched with their detected MIME type.
    Any other decodable format (WebP, GIF, BMP, ...) is converted to RGB JPEG.
    """

    image, fmt = _decode_image(data)
    if fmt == "JPEG":
        return data, "image/jpeg"
    if fmt == "PNG":
        return data, "image/png"
    converted = _encode_jpeg(image, quality=_CAA_JPEG_QUALITY)
    return converted, "image/jpeg"


def _square_thumbnail_jpeg(data: bytes) -> bytes:
    """Center-crop decoded thumbnail bytes to a square RGB JPEG (quality 90)."""

    image, _fmt = _decode_image(data)
    rgb = _to_rgb(image)
    width, height = rgb.size
    side = min(width, height)
    if side < 1:  # pragma: no cover - _decode_image already guards this
        raise ArtworkError("image has empty dimensions")
    left = (width - side) // 2
    top = (height - side) // 2
    square = rgb.crop((left, top, left + side, top + side))
    return _encode_jpeg(square, quality=_THUMBNAIL_JPEG_QUALITY)


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


class ArtworkResolver:
    """Resolve cover art for one track (CAA -> staging thumbnail -> URL -> None)."""

    def __init__(
        self,
        *,
        timeout: float = 10.0,
        user_agent: str = "ytm-sync/0.1.0",
        session: Any | None = None,
        logger: Any | None = None,
    ) -> None:
        self._timeout = timeout
        self._user_agent = user_agent
        # When no session is injected, use ``requests.get`` directly so tests
        # (and callers) can monkeypatch the module-level helper as well.
        self._session = session
        self._log = logger if logger is not None else logging.getLogger(__name__)

    # -- HTTP ---------------------------------------------------------------

    def _get(self, url: str, *, accept: str = "") -> Any | None:
        """GET ``url`` with timeout/User-Agent; any transport failure -> None."""

        headers = {"User-Agent": self._user_agent}
        if accept:
            headers["Accept"] = accept
        getter = self._session.get if self._session is not None else requests.get
        try:
            return getter(
                url,
                headers=headers,
                timeout=self._timeout,
                allow_redirects=True,
            )
        except Exception as exc:
            self._log.debug("artwork GET failed for %s: %s", url, exc)
            return None

    # -- Cover Art Archive ----------------------------------------------------

    def _from_cover_art_archive(self, release_id: str) -> Artwork | None:
        url = COVER_ART_ARCHIVE_FRONT_URL.format(release_id=quote(release_id, safe=""))
        response = self._get(url, accept=_CAA_ACCEPT)
        if response is None:
            return None
        status = _status_code(response)
        if status != 200:
            self._log.debug("Cover Art Archive returned HTTP %s for release %s", status, release_id)
            return None
        declared = _header(response, "Content-Type").strip().lower()
        if not declared.startswith("image/"):
            self._log.debug(
                "Cover Art Archive returned non-image content type %r for release %s",
                declared or "<missing>",
                release_id,
            )
            return None
        body = _body_bytes(response)
        try:
            data, mime = _validated_caa_image(body)
        except ArtworkError as exc:
            self._log.debug("Cover Art Archive payload rejected for release %s: %s", release_id, exc)
            return None
        return Artwork(data=data, mime_type=mime, source=ARTWORK_SOURCE_COVER_ART_ARCHIVE)

    # -- YouTube thumbnails ---------------------------------------------------

    def _from_thumbnail_file(self, thumbnail_path: Any) -> bytes | None:
        try:
            path = Path(thumbnail_path)
            if not path.is_file():
                return None
            raw = path.read_bytes()
        except (OSError, TypeError, ValueError):
            return None
        try:
            return _square_thumbnail_jpeg(raw)
        except ArtworkError as exc:
            self._log.debug("staging thumbnail %s unusable: %s", thumbnail_path, exc)
            return None

    def _from_thumbnail_url(self, thumbnail_url: Any) -> bytes | None:
        if not isinstance(thumbnail_url, str):
            return None
        target = thumbnail_url.strip()
        if not target:
            return None
        if target.startswith("//"):
            target = "https:" + target
        if not target.lower().startswith(("http://", "https://")):
            return None
        response = self._get(target)
        if response is None:
            return None
        status = _status_code(response)
        if status != 200:
            self._log.debug("thumbnail URL returned HTTP %s", status)
            return None
        try:
            return _square_thumbnail_jpeg(_body_bytes(response))
        except ArtworkError as exc:
            self._log.debug("thumbnail URL payload unusable: %s", exc)
            return None

    # -- Public API -----------------------------------------------------------

    def resolve(
        self,
        *,
        thumbnail_path: Path | None = None,
        thumbnail_url: str | None = None,
        mb_release_id: str = "",
    ) -> Artwork | None:
        """Return the best available artwork, or ``None`` if nothing is usable.

        Never raises for network/HTTP/decoding/input errors: a track is always
        allowed to save without artwork.
        """

        release_id = str(mb_release_id or "").strip()
        if release_id:
            try:
                cover = self._from_cover_art_archive(release_id)
            except Exception:  # pragma: no cover - defensive; resolver never raises
                self._log.debug("unexpected error resolving Cover Art Archive art", exc_info=True)
                cover = None
            if cover is not None:
                return cover

        if thumbnail_path is not None:
            try:
                data = self._from_thumbnail_file(thumbnail_path)
            except Exception:  # pragma: no cover - defensive
                self._log.debug("unexpected error reading staging thumbnail", exc_info=True)
                data = None
            if data is not None:
                return Artwork(data=data, mime_type="image/jpeg", source=ARTWORK_SOURCE_YOUTUBE)

        if thumbnail_url:
            try:
                data = self._from_thumbnail_url(thumbnail_url)
            except Exception:  # pragma: no cover - defensive
                self._log.debug("unexpected error fetching thumbnail URL", exc_info=True)
                data = None
            if data is not None:
                return Artwork(data=data, mime_type="image/jpeg", source=ARTWORK_SOURCE_YOUTUBE)

        return None
