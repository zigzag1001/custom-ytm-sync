"""Table-driven tests for ytm_sync.domain.failures (pure, offline)."""

from __future__ import annotations

import pytest

from ytm_sync.domain.failures import FailureInfo, classify_download_error, is_permanent_availability
from ytm_sync.models import FailureCategory

PERMANENT = FailureCategory.PERMANENT
TRANSIENT = FailureCategory.TRANSIENT
LOCAL = FailureCategory.LOCAL


# ---------------------------------------------------------------------------
# is_permanent_availability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "private",
        "PRIVATE",
        "unavailable",
        "premium_only",
        "premium-only",
        "premium only",
        "subscriber_only",
        "members_only",
        "members-only",
        "needs_auth",
        "needs-auth",
        "age_restricted",
        "age-restricted",
        "removed",
        "deleted",
        "terminated",
        "geo_blocked",
        " geo-blocked ",
    ],
)
def test_permanent_availability_values(value: str) -> None:
    assert is_permanent_availability(value) is True


@pytest.mark.parametrize(
    "value",
    ["public", "unlisted", "Public", "UNLISTED", "", "   ", "unknown_value", "available", None, 0, 1, [], {"a": 1}],
)
def test_non_permanent_availability_values(value: object) -> None:
    assert is_permanent_availability(value) is False


# ---------------------------------------------------------------------------
# FailureInfo shape
# ---------------------------------------------------------------------------


def test_failure_info_is_frozen_with_documented_fields() -> None:
    info = FailureInfo(category=TRANSIENT, code="unknown", message="boom")
    assert info.category is TRANSIENT
    assert info.code == "unknown"
    assert info.message == "boom"
    assert info.permanent_reason is None
    with pytest.raises(Exception):
        info.code = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Permanent unavailability from messages
# ---------------------------------------------------------------------------

PERMANENT_MESSAGE_CASES = [
    ("ERROR: [youtube] abc: Video unavailable", "unavailable", "unavailable"),
    ("This video is not available", "unavailable", "unavailable"),
    ("This video is unavailable", "unavailable", "unavailable"),
    ("Video unavailable. This video is not available", "unavailable", "unavailable"),
    ("Sorry, this content isn't available anymore", "unavailable", "unavailable"),
    ("This video is no longer available", "unavailable", "unavailable"),
    ("This content is not available", "unavailable", "unavailable"),
    # private
    ("ERROR: Private video. Sign in if you've been granted access to this video", "unavailable_private", "private"),
    ("This video is private", "unavailable_private", "private"),
    ("ERROR: [youtube] x: This video has been made private", "unavailable_private", "private"),
    # removed / deleted
    ("This video has been removed by the uploader", "unavailable_removed", "removed"),
    ("This video was removed by YouTube", "unavailable_removed", "removed"),
    ("This video has been deleted", "unavailable_removed", "removed"),
    ("ERROR: [youtube] x: Video has been removed", "unavailable_removed", "removed"),
    # terminated account
    ("The YouTube account associated with this video has been terminated.", "unavailable_terminated", "terminated"),
    ("This channel has been terminated", "unavailable_terminated", "terminated"),
    # age restricted
    ("Sign in to confirm your age. This video may be inappropriate for some users.", "unavailable_age_restricted", "age_restricted"),
    ("This video is age-restricted", "unavailable_age_restricted", "age_restricted"),
    ("ERROR: [youtube] x: Age restricted video", "unavailable_age_restricted", "age_restricted"),
    # members only
    ("This video is available to this channel's members", "unavailable_members_only", "members_only"),
    ("Join this channel to get access to members-only content", "unavailable_members_only", "members_only"),
    ("Members-only video", "unavailable_members_only", "members_only"),
    ("ERROR: [youtube] x: This video is available to this channel's members. Join this channel", "unavailable_members_only", "members_only"),
    # premium only
    ("This video is available to YouTube Premium members only", "unavailable_premium_only", "premium_only"),
    ("This video requires YouTube Premium", "unavailable_premium_only", "premium_only"),
    ("ERROR: [youtube] x: Premium-only content", "unavailable_premium_only", "premium_only"),
    ("This video requires a paid subscription", "unavailable_premium_only", "premium_only"),
    # geo blocked
    ("This video is not available in your country", "unavailable_geo_blocked", "geo_blocked"),
    ("The uploader has not made this video available in your country.", "unavailable_geo_blocked", "geo_blocked"),
    ("This video is unavailable in your region", "unavailable_geo_blocked", "geo_blocked"),
    ("This video is geo-blocked", "unavailable_geo_blocked", "geo_blocked"),
    ("ERROR: [youtube] x: The video is not available in your country", "unavailable_geo_blocked", "geo_blocked"),
]


@pytest.mark.parametrize("message, expected_code, expected_reason", PERMANENT_MESSAGE_CASES)
def test_permanent_message_classification(message: str, expected_code: str, expected_reason: str) -> None:
    info = classify_download_error(message)
    assert info.category is PERMANENT
    assert info.code == expected_code
    assert info.permanent_reason == expected_reason
    assert info.message == message


# ---------------------------------------------------------------------------
# Permanent unavailability from the yt-dlp availability hint
# ---------------------------------------------------------------------------

AVAILABILITY_CASES = [
    ("premium_only", "unavailable_premium_only", "premium_only"),
    ("premium-only", "unavailable_premium_only", "premium_only"),
    (" Premium_Only ", "unavailable_premium_only", "premium_only"),
    ("subscriber_only", "unavailable_subscriber_only", "subscriber_only"),
    ("Subscriber Only", "unavailable_subscriber_only", "subscriber_only"),
    ("members_only", "unavailable_members_only", "members_only"),
    ("members-only", "unavailable_members_only", "members_only"),
    ("needs_auth", "unavailable_needs_auth", "needs_auth"),
    ("needs-auth", "unavailable_needs_auth", "needs_auth"),
    ("private", "unavailable_private", "private"),
    ("unavailable", "unavailable", "unavailable"),
    ("age_restricted", "unavailable_age_restricted", "age_restricted"),
    ("age-restricted", "unavailable_age_restricted", "age_restricted"),
    ("geo_blocked", "unavailable_geo_blocked", "geo_blocked"),
    ("removed", "unavailable_removed", "removed"),
    ("terminated", "unavailable_terminated", "terminated"),
]


@pytest.mark.parametrize("availability, expected_code, expected_reason", AVAILABILITY_CASES)
def test_permanent_availability_hint(availability: str, expected_code: str, expected_reason: str) -> None:
    info = classify_download_error("", availability=availability)
    assert info.category is PERMANENT
    assert info.code == expected_code
    assert info.permanent_reason == expected_reason
    assert info.message == ""


def test_availability_hint_beats_a_different_message_reason() -> None:
    info = classify_download_error("Video unavailable", availability="premium_only")
    assert info.category is PERMANENT
    assert info.permanent_reason == "premium_only"
    assert info.code == "unavailable_premium_only"
    # A non-permanent hint does not suppress permanent message classification.
    for hint in ("public", "unlisted", "available", ""):
        info = classify_download_error("Video unavailable", availability=hint)
        assert info.category is PERMANENT
        assert info.permanent_reason == "unavailable"


# ---------------------------------------------------------------------------
# Transient failures
# ---------------------------------------------------------------------------

TRANSIENT_CASES = [
    # rate limits
    ("HTTP Error 429: Too Many Requests", "rate_limited"),
    ("ERROR: Unable to download webpage: HTTP Error 429: Too Many Requests", "rate_limited"),
    ("The current session has been rate limited", "rate_limited"),
    ("Too Many Requests", "rate_limited"),
    ("ERROR: [youtube] x: Request was throttled", "rate_limited"),
    # 5xx / server errors
    ("HTTP Error 500: Internal Server Error", "server_error"),
    ("HTTP Error 502: Bad Gateway", "server_error"),
    ("HTTP Error 503: Service Unavailable", "server_error"),
    ("HTTP Error 504: Gateway Time-out", "server_error"),
    ("The service is temporarily unavailable", "server_error"),
    # timeouts
    ("Read timed out", "timeout"),
    ("ConnectTimeout: connection to host failed", "timeout"),
    ("Socket timeout while reading", "timeout"),
    ("ERROR: The read operation timed out", "timeout"),
    ("Deadline exceeded while waiting for headers", "timeout"),
    # connection / DNS / SSL
    ("Connection reset by peer", "network_error"),
    ("Connection refused", "network_error"),
    ("Failed to connect to musicbrainz.org", "network_error"),
    ("Temporary failure in name resolution", "network_error"),
    ("Name or service not known", "network_error"),
    ("Network is unreachable", "network_error"),
    ("SSL: CERTIFICATE_VERIFY_FAILED", "network_error"),
    ("Max retries exceeded with url: / (Caused by NewConnectionError('...'))", "network_error"),
    # bot checks / PO tokens / provider outages
    ("ERROR: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies for the authentication.", "bot_check"),
    ("Sign in to confirm you\u2019re not a bot", "bot_check"),
    ("Sign in to confirm you are not a bot", "bot_check"),
    ("ERROR: [youtube] x: A bot check is required", "bot_check"),
    ("Failed to fetch PO token from bgutil provider", "po_token_provider"),
    ("PO Token provider returned HTTP 500", "po_token_provider"),
    ("bgutil-provider is unreachable", "po_token_provider"),
    ("Failed to obtain GVS PO Token", "po_token_provider"),
    ("Timed out waiting for the PO Token provider", "po_token_provider"),
    # generic temporary messages
    ("Something went wrong; please try again later.", "temporary_error"),
    ("The operation was interrupted", "temporary_error"),
    # unknown -> transient
    ("ERROR: [youtube] x: Requested format is not available", "unknown"),
    ("Unable to extract initial player response", "unknown"),
    ("ERROR: [youtube] x: Unable to extract player response; please report this issue", "unknown"),
    ("something completely unexpected happened", "unknown"),
    ("", "unknown"),
]


@pytest.mark.parametrize("message, expected_code", TRANSIENT_CASES)
def test_transient_message_classification(message: str, expected_code: str) -> None:
    info = classify_download_error(message)
    assert info.category is TRANSIENT, (message, info)
    assert info.code == expected_code
    assert info.permanent_reason is None
    assert info.message == message


@pytest.mark.parametrize("hint", ["public", "unlisted", "available", "", "something_else"])
def test_non_permanent_availability_hint_falls_through_to_message_or_unknown(hint: str) -> None:
    rate = classify_download_error("HTTP Error 429: Too Many Requests", availability=hint)
    assert rate.category is TRANSIENT and rate.code == "rate_limited"
    unknown = classify_download_error("", availability=hint)
    assert unknown.category is TRANSIENT and unknown.code == "unknown"


# ---------------------------------------------------------------------------
# Local failures (checked before permanent unavailability)
# ---------------------------------------------------------------------------

LOCAL_CASES = [
    ("OSError: [Errno 28] No space left on device", "disk_full"),
    ("ERROR: Unable to write output file: No space left on device", "disk_full"),
    ("Disk full while writing staging file", "disk_full"),
    ("ENOSPC: no space left on device, write", "disk_full"),
    ("Not enough disk space to stage the track", "disk_full"),
    ("OSError: [Errno 30] Read-only file system: '/music/x.opus'", "read_only_filesystem"),
    ("Read-only file system", "read_only_filesystem"),
    ("Permission denied: '/music/staging/x.opus'", "permission_denied"),
    ("OSError: [Errno 13] Permission denied", "permission_denied"),
    ("Operation not permitted", "permission_denied"),
    ("OSError: [Errno 1] Operation not permitted", "permission_denied"),
    ("Input/output error", "local_os_error"),
    ("OSError: [Errno 5] Input/output error", "local_os_error"),
    ("No such file or directory: '/tmp/x'", "local_os_error"),
    ("File name too long", "local_os_error"),
    ("Failed to write /music/staging/out.opus", "local_os_error"),
    ("rename failed: [Errno 18] Invalid cross-device link", "local_os_error"),
    ("Tagging failed: unable to embed artwork", "local_os_error"),
]


@pytest.mark.parametrize("message, expected_code", LOCAL_CASES)
def test_local_message_classification(message: str, expected_code: str) -> None:
    info = classify_download_error(message)
    assert info.category is LOCAL, (message, info)
    assert info.code == expected_code
    assert info.permanent_reason is None
    assert info.message == message


def test_local_disk_failure_wins_over_unavailable_availability_and_message() -> None:
    # The same message with a permanent availability hint and message text that
    # mentions unavailability must still be local: retrying YouTube cannot fix a full disk.
    cases = [
        "Unable to write output file: No space left on device (video unavailable)",
        "No space left on device; this video is unavailable",
    ]
    for message in cases:
        for hint in ("unavailable", "premium_only", "private"):
            info = classify_download_error(message, availability=hint, exception_type="OSError")
            assert info.category is LOCAL, (message, hint, info)
            assert info.code == "disk_full"
            assert info.permanent_reason is None

    info = classify_download_error("Read-only file system; video unavailable", availability="unavailable")
    assert info.category is LOCAL
    assert info.code == "read_only_filesystem"


# ---------------------------------------------------------------------------
# exception_type handling
# ---------------------------------------------------------------------------

EXCEPTION_TYPE_CASES = [
    ("", "TimeoutError", TRANSIENT, "timeout"),
    ("operation timed out", "TimeoutError", TRANSIENT, "timeout"),
    ("ReadTimeout: read timed out", "ReadTimeout", TRANSIENT, "timeout"),
    ("", "requests.exceptions.ConnectTimeout", TRANSIENT, "timeout"),
    ("", "ConnectionError", TRANSIENT, "network_error"),
    ("Connection reset by peer", "ConnectionResetError", TRANSIENT, "network_error"),
    ("", "gaierror", TRANSIENT, "network_error"),
    ("", "SSLError", TRANSIENT, "network_error"),
    ("", "ProxyError", TRANSIENT, "network_error"),
    ("", "DownloadError", TRANSIENT, "unknown"),
    ("", "ExtractorError", TRANSIENT, "unknown"),
    # generic OSError with a DNS/network message is transient, not local
    ("Temporary failure in name resolution", "OSError", TRANSIENT, "network_error"),
    ("", "OSError", LOCAL, "local_os_error"),
    ("", "FileNotFoundError", LOCAL, "local_os_error"),
    ("", "AudioProcessingError", LOCAL, "local_os_error"),
    ("", "PermissionError", LOCAL, "permission_denied"),
    ("", "ReadOnlyViolation", LOCAL, "read_only_filesystem"),
    ("OSError: [Errno 28] No space left on device", "OSError", LOCAL, "disk_full"),
]


@pytest.mark.parametrize("message, exception_type, expected_category, expected_code", EXCEPTION_TYPE_CASES)
def test_exception_type_classification(
    message: str, exception_type: str, expected_category: FailureCategory, expected_code: str
) -> None:
    info = classify_download_error(message, exception_type=exception_type)
    assert info.category is expected_category, (exception_type, info)
    assert info.code == expected_code
    assert info.message == message
    if expected_category is not TRANSIENT:
        assert info.permanent_reason is None


def test_permanent_message_still_wins_over_a_download_exception_type() -> None:
    info = classify_download_error("ERROR: [youtube] abc: Video unavailable", exception_type="DownloadError")
    assert info.category is PERMANENT
    assert info.code == "unavailable"
    assert info.permanent_reason == "unavailable"


# ---------------------------------------------------------------------------
# Precedence: bot/PO-token transient before login-style availability hints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("availability", ["needs_auth", "private", "unavailable", "premium_only", "subscriber_only"])
def test_bot_check_is_transient_even_with_a_login_style_availability_hint(availability: str) -> None:
    info = classify_download_error(
        "Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies for the authentication.",
        availability=availability,
    )
    assert info.category is TRANSIENT
    assert info.code == "bot_check"
    assert info.permanent_reason is None


@pytest.mark.parametrize("availability", ["needs_auth", "unavailable", "premium_only"])
def test_po_token_provider_outage_is_transient_even_with_an_availability_hint(availability: str) -> None:
    info = classify_download_error("Failed to fetch PO token from bgutil provider", availability=availability)
    assert info.category is TRANSIENT
    assert info.code == "po_token_provider"
    assert info.permanent_reason is None


def test_sign_in_to_confirm_age_stays_permanent_not_bot_check() -> None:
    info = classify_download_error("Sign in to confirm your age", availability="needs_auth")
    assert info.category is PERMANENT
    assert info.permanent_reason == "age_restricted"


# ---------------------------------------------------------------------------
# Message preservation / general invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message, kwargs",
    [
        ("ERROR: [youtube] abc: Video unavailable", {}),
        ("HTTP Error 429: Too Many Requests", {}),
        ("No space left on device", {"exception_type": "OSError"}),
        ("", {"availability": "premium_only"}),
        ("weird 'quotes' and\nnewlines \u2014 preserved", {}),
        ("", {}),
    ],
)
def test_message_text_is_preserved_and_result_shape_is_stable(message: str, kwargs: dict) -> None:
    info = classify_download_error(message, **kwargs)
    assert info.message == message
    assert isinstance(info, FailureInfo)
    assert isinstance(info.category, FailureCategory)
    assert isinstance(info.code, str) and info.code
    if info.category is PERMANENT:
        assert info.permanent_reason and isinstance(info.permanent_reason, str)
        assert info.code.startswith("unavailable")
    else:
        assert info.permanent_reason is None


def test_unknown_errors_default_to_transient() -> None:
    info = classify_download_error("ERROR: some brand new extractor message")
    assert info.category is TRANSIENT
    assert info.code == "unknown"
    assert info.permanent_reason is None


def test_none_exception_type_and_unknown_exception_type_are_tolerated() -> None:
    assert classify_download_error("Video unavailable", exception_type=None).category is PERMANENT
    assert classify_download_error("mystery", exception_type="SomeBrandNewError").category is TRANSIENT
    assert classify_download_error("", exception_type="").category is TRANSIENT


def test_dotted_exception_type_names_are_normalised() -> None:
    assert classify_download_error("", exception_type="builtins.OSError").code == "local_os_error"
    assert classify_download_error("", exception_type="socket.timeout").code == "timeout"
    assert classify_download_error("", exception_type="socket.gaierror").code == "network_error"
