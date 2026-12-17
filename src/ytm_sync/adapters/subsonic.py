"""Navidrome / Subsonic REST client.

The client is deliberately strict about the response envelope: an HTTP 200 is
not success unless the JSON body is a ``subsonic-response`` object with
``status == "ok"``.  API and transport failures raise :class:`SubsonicError`
whose message never contains the configured password, salt, derived auth
token, request URL or query string.

Authentication follows the Subsonic token scheme: ``token = md5(password +
salt)`` as lowercase hex, sent as query parameters ``u``, ``t``, ``s``,
``v``, ``c`` and ``f=json``.

Playlist entries are identified by their *occurrence index* in a freshly
fetched snapshot (``SubsonicEntry.index``).  The public ``remove_*`` helpers
validate their inputs, refuse to mutate in read-only mode, and send repeated
``songIndexToRemove`` parameters in the caller-provided order (callers remove
descending indices from a fresh snapshot so earlier removals cannot shift the
identity of later ones).
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable as _IterableABC, Mapping as _MappingABC
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import requests

from ..config import NavidromeSettings
from ..errors import ReadOnlyViolation

__all__ = ["SubsonicClient", "SubsonicEntry", "SubsonicError", "SubsonicPlaylist"]


class SubsonicError(RuntimeError):
    """A Subsonic API-level or transport-level failure.

    ``code`` carries the numeric Subsonic error code when the server supplied
    one.  The message is safe to log: no credentials, token or URL query.
    """

    def __init__(self, message: str, *, code: int | str | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SubsonicEntry:
    """One occurrence in a Navidrome playlist snapshot.

    ``index`` is the zero-based position in the server's ``entry`` array at the
    time the snapshot was fetched; it is the identity used for positional
    removal.  ``playlist_entry_id`` is only present on servers that expose
    ``playlistEntryId``; real Navidrome usually sends just ``id`` (the song id)
    and ``path``.
    """

    index: int
    playlist_entry_id: str | None = None
    song_id: str | None = None
    path: str = ""
    title: str = ""
    artist: str = ""
    album: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class SubsonicPlaylist:
    """Typed playlist header plus its ordered entries (when fetched)."""

    id: str
    name: str = ""
    song_count: int = 0
    entries: tuple[SubsonicEntry, ...] = ()


def _as_text(value: Any) -> str:
    """Best-effort string for JSON scalars; anything else becomes ``""``."""

    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _as_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
    return None


class SubsonicClient:
    """Small typed client for the subset of the Subsonic API ytm-sync uses."""

    def __init__(
        self,
        settings: NavidromeSettings,
        *,
        session: Any = None,
        read_only: bool = False,
        logger: Any = None,
    ) -> None:
        self._settings = settings
        self._session = session
        self._read_only = read_only
        self._logger = logger if logger is not None else logging.getLogger(__name__)

    @property
    def read_only(self) -> bool:
        return self._read_only

    # ------------------------------------------------------------------ reads
    def get_playlists(self) -> list[SubsonicPlaylist]:
        """Return all playlist headers (entries are normally absent here)."""

        data = self._request("getPlaylists")
        container = data.get("playlists")
        if container is None:
            return []
        if not isinstance(container, _MappingABC):
            raise SubsonicError("Navidrome getPlaylists response has a malformed playlists object")
        raw_items = container.get("playlist")
        if raw_items is None:
            return []
        if isinstance(raw_items, _MappingABC):
            items: list[Any] = [raw_items]
        elif isinstance(raw_items, (list, tuple)):
            items = list(raw_items)
        else:
            raise SubsonicError("Navidrome getPlaylists response has a malformed playlist list")

        playlists: list[SubsonicPlaylist] = []
        for position, item in enumerate(items):
            if not isinstance(item, _MappingABC):
                raise SubsonicError(
                    f"Navidrome getPlaylists response has a malformed playlist at position {position}"
                )
            playlist = self._parse_playlist(item, fallback_id="", fallback_name="")
            if not playlist.id:
                raise SubsonicError(
                    f"Navidrome getPlaylists response has a playlist without an id at position {position}"
                )
            playlists.append(playlist)
        return playlists

    def get_playlist(self, playlist_id: str) -> SubsonicPlaylist:
        """Fetch one playlist with its ordered entries."""

        if not isinstance(playlist_id, str) or not playlist_id.strip():
            raise ValueError("playlist_id must be a non-empty string")
        data = self._request("getPlaylist", {"id": playlist_id})
        raw = data.get("playlist")
        if not isinstance(raw, _MappingABC):
            raise SubsonicError("Navidrome getPlaylist response did not contain a playlist object")
        return self._parse_playlist(raw, fallback_id=playlist_id, fallback_name="")

    # -------------------------------------------------------------- mutations
    def remove_entry(self, playlist_id: str, index: int) -> None:
        """Remove the entry at ``index`` from a fresh playlist snapshot."""

        self.remove_indices(playlist_id, [index])

    def remove_indices(self, playlist_id: str, indices: Sequence[int]) -> None:
        """Remove several entries by their snapshot indices in one API call.

        The indices must be unique nonnegative integers.  They are sent as
        repeated ``songIndexToRemove`` parameters in the given order; callers
        are responsible for passing descending indices from a freshly fetched
        snapshot (see the controls service).  An empty sequence is a no-op and
        issues no request.  Raises :class:`ReadOnlyViolation` in read-only
        mode before any validation or network access.
        """

        if self._read_only:
            raise ReadOnlyViolation("Navidrome playlist mutation is disabled in read-only mode")
        if not isinstance(playlist_id, str) or not playlist_id.strip():
            raise ValueError("playlist_id must be a non-empty string")
        if isinstance(indices, (str, bytes, bytearray)) or not isinstance(indices, _IterableABC):
            raise ValueError("indices must be a sequence of nonnegative integers")

        normalized: list[int] = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(f"playlist indices must be nonnegative integers, got {index!r}")
            normalized.append(index)
        if len(set(normalized)) != len(normalized):
            raise ValueError("playlist indices must be unique; removal is positional")
        if not normalized:
            return None

        params = {"playlistId": playlist_id, "songIndexToRemove": normalized}
        self._request("updatePlaylist", params)
        return None

    # ---------------------------------------------------------------- parsing
    def _parse_playlist(
        self,
        raw: Mapping[str, Any],
        *,
        fallback_id: str,
        fallback_name: str,
    ) -> SubsonicPlaylist:
        playlist_id = _as_text(raw.get("id")) or fallback_id
        name = _as_text(raw.get("name")) or fallback_name
        entries = self._parse_entries(raw.get("entry"))
        song_count = _as_int_or_none(raw.get("songCount"))
        if song_count is None or song_count < 0:
            song_count = len(entries)
        return SubsonicPlaylist(id=playlist_id, name=name, song_count=song_count, entries=entries)

    def _parse_entries(self, raw_entries: Any) -> tuple[SubsonicEntry, ...]:
        if raw_entries is None:
            return ()
        if isinstance(raw_entries, _MappingABC):
            items: list[Any] = [raw_entries]
        elif isinstance(raw_entries, (list, tuple)):
            items = list(raw_entries)
        else:
            raise SubsonicError("Navidrome playlist response has malformed entries")

        entries: list[SubsonicEntry] = []
        for index, item in enumerate(items):
            if not isinstance(item, _MappingABC):
                # Never skip a malformed slot: occurrence index is the removal
                # identity, so dropping one would shift every later index.
                raise SubsonicError(f"Navidrome playlist entry at index {index} is malformed")
            song_id = _as_text(item.get("songId")) or _as_text(item.get("id")) or None
            entries.append(
                SubsonicEntry(
                    index=index,
                    playlist_entry_id=_as_text(item.get("playlistEntryId")) or None,
                    song_id=song_id,
                    path=_as_text(item.get("path")),
                    title=_as_text(item.get("title")),
                    artist=_as_text(item.get("artist")),
                    album=_as_text(item.get("album")),
                    raw=dict(item),
                )
            )
        return tuple(entries)

    # ----------------------------------------------------------------- HTTP
    def _base_url(self) -> str:
        return (self._settings.url or "").strip().rstrip("/")

    def _auth_params(self) -> dict[str, str]:
        settings = self._settings
        # Raises ConfigError with a secret-free message when fields are missing
        # or NAVI_URL is not an http(s) URL.
        settings.require_ready()
        password = settings.password or ""
        salt = settings.salt or ""
        token = hashlib.md5((password + salt).encode("utf-8")).hexdigest()
        return {
            "u": settings.user or "",
            "t": token,
            "s": salt,
            "v": settings.api_version,
            "c": settings.client,
            "f": "json",
        }

    def _secrets(self) -> list[str]:
        settings = self._settings
        values: list[str] = []
        password = settings.password or ""
        salt = settings.salt or ""
        if password:
            values.append(password)
        if salt:
            values.append(salt)
        if password or salt:
            values.append(hashlib.md5((password + salt).encode("utf-8")).hexdigest())
        return sorted(set(values), key=len, reverse=True)

    def _redact(self, text: str) -> str:
        result = text
        for secret in self._secrets():
            if secret:
                result = result.replace(secret, "***")
        return result

    def _request(self, endpoint: str, extra_params: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        params = self._auth_params()
        if extra_params:
            params.update({key: value for key, value in extra_params.items()})
        url = f"{self._base_url()}/rest/{endpoint}"
        # Log only the endpoint and parameter names: auth params include the
        # salt/token and must never reach the console.
        self._logger.debug(
            "Navidrome request: %s (params: %s)",
            endpoint,
            ", ".join(sorted(params)),
        )

        try:
            getter = self._session.get if self._session is not None else requests.get
            response = getter(url, params=params, timeout=self._settings.timeout)
        except Exception as exc:  # noqa: BLE001 - never leak transport details / URL / query
            raise SubsonicError(self._transport_message(endpoint, exc)) from None

        status = getattr(response, "status_code", None)
        self._logger.debug("Navidrome response: %s HTTP %s", endpoint, status)
        if status != 200:
            raise SubsonicError(f"Navidrome {endpoint} request failed with HTTP status {status!r}")

        try:
            payload = response.json()
        except Exception:  # noqa: BLE001 - requests raises JSONDecodeError/ValueError; fakes may raise anything
            raise SubsonicError(f"Navidrome {endpoint} returned malformed JSON") from None
        if not isinstance(payload, _MappingABC):
            raise SubsonicError(f"Navidrome {endpoint} returned an unexpected JSON payload")

        data = payload.get("subsonic-response")
        if not isinstance(data, _MappingABC):
            raise SubsonicError(f"Navidrome {endpoint} response is missing the subsonic-response envelope")
        envelope_status = data.get("status")
        if envelope_status != "ok":
            raise self._api_error(endpoint, data)
        return data

    def _transport_message(self, endpoint: str, exc: BaseException) -> str:
        if isinstance(exc, (requests.Timeout, TimeoutError)):
            reason = "timed out"
        elif isinstance(exc, (requests.ConnectionError, ConnectionError)):
            reason = "connection error"
        elif isinstance(exc, requests.RequestException):
            reason = "request error"
        else:
            reason = type(exc).__name__
        return f"Navidrome {endpoint} request failed: {reason}"

    def _api_error(self, endpoint: str, data: Mapping[str, Any]) -> SubsonicError:
        status = data.get("status")
        error = data.get("error")
        code: int | str | None = None
        api_message = ""
        if isinstance(error, _MappingABC):
            raw_code = error.get("code")
            if isinstance(raw_code, (int, str)) and not isinstance(raw_code, bool):
                code = raw_code
            api_message = _as_text(error.get("message"))
        elif error is not None:
            api_message = _as_text(error)

        parts = [f"Subsonic API error during {endpoint}"]
        if code is not None:
            parts.append(f" (code {code})")
        if status is not None and status != "ok":
            parts.append(f" [status={status!r}]")
        message = "".join(parts)
        if api_message:
            message += f": {self._redact(api_message)}"
        return SubsonicError(message, code=code)

    # ---------------------------------------------------------------- helpers
    def _log(self, level: str, message: str) -> None:
        logger = self._logger
        if logger is None:
            return
        try:
            method = getattr(logger, level, None)
            if callable(method):
                method(message)
            elif callable(logger):
                logger(message)
        except Exception:  # noqa: BLE001 - logging must never affect the request
            pass
