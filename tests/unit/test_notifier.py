"""Tests for the ntfy notifier adapter (no live ntfy, no network)."""

from __future__ import annotations

import logging

import pytest
import requests

from ytm_sync.adapters.notifier import NtfyNotifier
from ytm_sync.config import NtfySettings


class FakeResponse:
    def __init__(self, status_code: int = 200, text: str = "ok") -> None:
        self.status_code = status_code
        self.text = text


class RecordingSession:
    """Fake requests session: records every POST and returns/raises as told."""

    def __init__(self, response: object | None = None, error: BaseException | None = None) -> None:
        self.response = response if response is not None else FakeResponse(200)
        self.error = error
        self.calls: list[dict] = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response


class ListLogger:
    def __init__(self, explode: bool = False) -> None:
        self.messages: list[tuple[str, str]] = []
        self.explode = explode

    def warning(self, message: str) -> None:
        self.messages.append(("warning", message))
        if self.explode:
            raise RuntimeError("logger is broken")

    def info(self, message: str) -> None:  # pragma: no cover - not used by send
        self.messages.append(("info", message))


URL = "https://ntfy.example.invalid/ytm-sync-secret-topic"


def _notifier(session=None, logger=None, **overrides):
    settings = NtfySettings(
        url=overrides.pop("url", URL),
        username=overrides.pop("username", None),
        password=overrides.pop("password", None),
        timeout=overrides.pop("timeout", 15.0),
    )
    return NtfyNotifier(settings, session=session, logger=logger), settings


# ---------------------------------------------------------------------------
# Disabled / enabled
# ---------------------------------------------------------------------------


def test_disabled_without_url_returns_false_without_request():
    session = RecordingSession(error=AssertionError("must not be called"))
    notifier, _ = _notifier(session=session, url=None)
    assert notifier.enabled is False
    assert notifier.send("Title", "Body") is False
    assert session.calls == []


@pytest.mark.parametrize("raw_url", ["", "   "])
def test_blank_url_is_disabled_and_sends_nothing(raw_url):
    session = RecordingSession(error=AssertionError("must not be called"))
    notifier, _ = _notifier(session=session, url=raw_url)
    assert notifier.enabled is False
    assert notifier.send("Title", "Body") is False
    assert session.calls == []


def test_enabled_with_url():
    notifier, _ = _notifier(session=RecordingSession())
    assert notifier.enabled is True


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------


def test_success_posts_title_header_raw_body_and_timeout():
    response = FakeResponse(200)
    session = RecordingSession(response=response)
    notifier, _ = _notifier(session=session, timeout=7.5)

    assert notifier.send("Downloaded 3 songs", "1. A – B\n2. C – D") is True

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == URL
    assert call["headers"] == {"t": "Downloaded 3 songs"}
    assert call["data"] == "1. A – B\n2. C – D"  # unicode body is forwarded unchanged
    assert call["auth"] is None
    assert call["timeout"] == 7.5
    assert set(call) == {"url", "headers", "data", "auth", "timeout"}


@pytest.mark.parametrize("status", [200, 201, 202, 204, 299])
def test_any_2xx_status_counts_as_delivered(status):
    session = RecordingSession(response=FakeResponse(status))
    notifier, _ = _notifier(session=session)
    assert notifier.send("T", "M") is True
    assert len(session.calls) == 1


def test_basic_auth_sent_when_username_and_password_configured():
    session = RecordingSession(response=FakeResponse(200))
    notifier, _ = _notifier(session=session, username="alice", password="s3cr3t-pw")
    assert notifier.send("T", "M") is True
    call = session.calls[0]
    assert call["auth"] == ("alice", "s3cr3t-pw")
    assert call["headers"] == {"t": "T"}
    assert call["data"] == "M"


@pytest.mark.parametrize(
    ("username", "password"),
    [(None, None), ("alice", None), (None, "s3cr3t-pw"), ("alice", "")],
)
def test_incomplete_credentials_send_without_auth(username, password):
    session = RecordingSession(response=FakeResponse(200))
    notifier, _ = _notifier(session=session, username=username, password=password)
    assert notifier.send("T", "M") is True
    assert session.calls[0]["auth"] is None


# ---------------------------------------------------------------------------
# Non-2xx responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [300, 301, 302, 400, 401, 403, 404, 429, 500, 502, 503])
def test_non_2xx_status_returns_false_and_logs(status):
    session = RecordingSession(response=FakeResponse(status))
    logger = ListLogger()
    notifier, _ = _notifier(session=session, logger=logger)
    assert notifier.send("T", "M") is False
    assert len(session.calls) == 1
    warnings = [msg for level, msg in logger.messages if level == "warning"]
    assert len(warnings) == 1
    assert str(status) in warnings[0]
    assert "s3cr3t-pw" not in warnings[0]
    assert "ytm-sync-secret-topic" not in warnings[0]


def test_missing_status_code_is_a_failure_not_an_exception():
    session = RecordingSession(response=object())
    logger = ListLogger()
    notifier, _ = _notifier(session=session, logger=logger)
    assert notifier.send("T", "M") is False
    assert any("warning" == level for level, _ in logger.messages)


# ---------------------------------------------------------------------------
# Transport failures: never raises, never logs secrets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError(
            "HTTPSConnectionPool(host='ntfy.example.invalid', port=443): Max retries exceeded "
            "with url: /ytm-sync-secret-topic (Caused by NewConnectionError)"
        ),
        requests.Timeout("HTTPSConnectionPool: Read timed out for https://ntfy.example.invalid/ytm-sync-secret-topic"),
        requests.RequestException(f"boom password=hunter2-pw at {URL}"),
        OSError("network unreachable"),
        RuntimeError("unexpected failure"),
        ValueError("bad header value"),
    ],
)
def test_session_exception_returns_false_and_redacts_log(error):
    session = RecordingSession(error=error)
    logger = ListLogger()
    notifier, _ = _notifier(session=session, logger=logger, username="alice", password="hunter2-pw")

    assert notifier.send("Downloaded 1 song", "1. X") is False

    assert len(session.calls) == 1
    warnings = [msg for level, msg in logger.messages if level == "warning"]
    assert len(warnings) == 1
    logged = warnings[0]
    assert "hunter2-pw" not in logged
    assert "ytm-sync-secret-topic" not in logged
    assert URL not in logged
    assert "ntfy notification failed" in logged
    # The exception type is kept for diagnostics even though the message is scrubbed.
    assert type(error).__name__ in logged


def test_broken_logger_never_makes_send_raise():
    session = RecordingSession(error=RuntimeError("down"))
    logger = ListLogger(explode=True)
    notifier, _ = _notifier(session=session, logger=logger)
    assert notifier.send("T", "M") is False

    ok_session = RecordingSession(response=FakeResponse(500))
    ok_notifier, _ = _notifier(session=ok_session, logger=ListLogger(explode=True))
    assert ok_notifier.send("T", "M") is False


def test_logger_with_only_callable_is_supported():
    seen: list[str] = []
    session = RecordingSession(error=RuntimeError("down"))
    notifier, _ = _notifier(session=session, logger=seen.append)
    assert notifier.send("T", "M") is False
    assert len(seen) == 1 and "ntfy notification failed" in seen[0]


def test_default_module_logger_is_used_when_none_given(caplog):
    session = RecordingSession(response=FakeResponse(500))
    notifier, _ = _notifier(session=session)
    with caplog.at_level(logging.WARNING, logger="ytm_sync.adapters.notifier"):
        assert notifier.send("T", "M") is False
    assert any("ntfy notification failed" in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------------------
# Default (non-injected) transport path uses requests.post
# ---------------------------------------------------------------------------


def test_default_path_calls_requests_post(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return FakeResponse(200)

    monkeypatch.setattr("ytm_sync.adapters.notifier.requests.post", fake_post)
    notifier, _ = _notifier(session=None, username="alice", password="pw")
    assert notifier.send("Hello", "World") is True
    assert calls == [
        {
            "url": URL,
            "headers": {"t": "Hello"},
            "data": "World",
            "auth": ("alice", "pw"),
            "timeout": 15.0,
        }
    ]


def test_default_path_transport_error_is_swallowed(monkeypatch):
    def fake_post(url, **kwargs):
        raise requests.ConnectionError(f"failed for {url}")

    monkeypatch.setattr("ytm_sync.adapters.notifier.requests.post", fake_post)
    logger = ListLogger()
    notifier, _ = _notifier(session=None, logger=logger)
    assert notifier.send("Hello", "World") is False
    assert all("ytm-sync-secret-topic" not in msg for _, msg in logger.messages)
