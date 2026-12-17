"""ntfy notification adapter.

Notifications are reporting, never part of synchronization correctness.  A
failed delivery therefore logs a redacted warning and returns ``False``; it
never raises into the calling pipeline.

Wire contract (kept compatible with the legacy ``py/ntfy.py``):

* ``POST`` to the configured topic URL;
* notification title in the ``t`` header and the message as the raw body;
* optional HTTP basic auth when both username and password are configured;
* explicit timeout, and only a 2xx response counts as delivered.

The topic URL may itself be a secret (ntfy topic names are bearer-ish), so
none of the log lines include the URL, its path, or the password.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

import requests

from ..config import NtfySettings

__all__ = ["NtfyNotifier"]


class NtfyNotifier:
    """Best-effort ntfy publisher configured from :class:`NtfySettings`."""

    def __init__(self, settings: NtfySettings, *, session: Any = None, logger: Any = None) -> None:
        self._settings = settings
        # When no session is injected, use ``requests.post`` directly so that
        # tests (and callers) can monkeypatch the module-level helper too.
        self._session = session
        self._logger = logger if logger is not None else logging.getLogger(__name__)

    @property
    def enabled(self) -> bool:
        """True when a usable topic URL is configured."""

        url = self._settings.url
        return bool(url and url.strip())

    def send(self, title: str, message: str) -> bool:
        """Publish one notification; return True only on a 2xx response.

        Never raises: any transport error, timeout, unexpected status or
        malformed response is logged (without secrets) and reported as False.
        A disabled notifier returns False without issuing a request.
        """

        if not self.enabled:
            return False

        url = (self._settings.url or "").strip()
        headers = {"t": str(title)}
        data = str(message)
        auth: tuple[str, str] | None = None
        if self._settings.username and self._settings.password:
            auth = (self._settings.username, self._settings.password)

        try:
            poster = self._session.post if self._session is not None else requests.post
            response = poster(url, headers=headers, data=data, auth=auth, timeout=self._settings.timeout)
            status = getattr(response, "status_code", None)
            if isinstance(status, int) and 200 <= status < 300:
                self._log("debug", f"ntfy notification accepted (HTTP {status})")
                return True
            self._log("warning", f"ntfy notification failed: unexpected HTTP status {status!r}")
            return False
        except Exception as exc:  # noqa: BLE001 - notifications must never break the pipeline
            self._log(
                "warning",
                f"ntfy notification failed: {type(exc).__name__}: {self._safe_text(str(exc))}",
            )
            return False

    # ------------------------------------------------------------------ helpers
    def _safe_text(self, text: str) -> str:
        """Remove configured secrets and URL details from a log message."""

        url = (self._settings.url or "").strip()
        replacements: list[tuple[str, str]] = []
        password = self._settings.password
        if password:
            replacements.append((password, "***"))
        if url:
            replacements.append((url, "<ntfy-url>"))
            try:
                parts = urlsplit(url)
            except ValueError:
                parts = None
            if parts is not None:
                path = parts.path.rstrip("/")
                if len(path) > 1:
                    replacements.append((path, "/<redacted>"))
                if parts.netloc:
                    replacements.append((parts.netloc, "<ntfy-host>"))
        result = text
        # Longest first so the full URL is replaced before its host/path parts.
        for needle, replacement in sorted(replacements, key=lambda item: -len(item[0])):
            if needle:
                result = result.replace(needle, replacement)
        return result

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
        except Exception:  # noqa: BLE001 - a broken logger must not break send()
            pass
