"""Failure classification for download / staging errors.

Pure: takes an error message plus optional yt-dlp ``availability`` hint and
exception type name, and returns a :class:`FailureInfo` with a category, a
stable machine code and (for permanent unavailability) a canonical
``permanent_reason`` token suitable for ``library_items.unavailable_reason``.

Classification order (deliberately explicit):

1. **Local** patterns first -- disk full, read-only filesystem, permission
   denied, local I/O/OSError.  A local disk problem wins even when the message
   also claims the video is unavailable, because retrying against YouTube can
   never fix it and the track must not be tombstoned/unavailable forever.
2. **Local exception types** (``OSError``, ``PermissionError``, ...).  The
   generic ``OSError`` type yields to an explicit timeout/network message
   (``socket.gaierror``-style messages), which is transient.
3. **Bot-check / PO-token / provider** messages are transient and are checked
   before the permanent availability hint: a bot challenge or provider outage
   is an access problem to retry, never a permanent video state.
4. **Permanent availability**: a permanent ``availability`` hint (e.g.
   ``private``, ``premium_only``, ``subscriber_only``, ``needs_auth``,
   ``unavailable``) wins over message text.
5. **Permanent message** patterns: private, terminated, removed, age
   restricted, members-only, premium-only, geo-blocked, generic unavailable.
6. **Transient** patterns: rate limit / HTTP 429, timeout, connection/DNS,
   HTTP 5xx / server errors, generic temporary messages.
7. **Transient exception types** (``TimeoutError`` -> timeout, connection
   types -> network_error).
8. Anything unrecognised is **transient** with code ``unknown``.

Stable codes
------------

Local: ``disk_full``, ``read_only_filesystem``, ``permission_denied``,
``local_os_error``.
Permanent: ``unavailable_private``, ``unavailable_terminated``,
``unavailable_removed``, ``unavailable_age_restricted``,
``unavailable_members_only``, ``unavailable_premium_only``,
``unavailable_geo_blocked``, ``unavailable_needs_auth``,
``unavailable_subscriber_only``, ``unavailable_copyright``,
``unavailable`` (generic).  ``permanent_reason`` is the canonical token:
``private``, ``terminated``, ``removed``, ``age_restricted``,
``members_only``, ``premium_only``, ``geo_blocked``, ``needs_auth``,
``subscriber_only``, ``copyright``, ``unavailable``.
Transient: ``rate_limited``, ``timeout``, ``network_error``,
``server_error``, ``bot_check``, ``po_token_provider``, ``temporary_error``,
``unknown``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..models import FailureCategory

__all__ = [
    "FailureInfo",
    "classify_download_error",
    "is_permanent_availability",
]

#: Canonical availability token -> (permanent_reason, code suffix).
#: ``subscriber_only`` is yt-dlp's members-only availability value; it keeps
#: its own token so a stored reason matches the value reported by flat
#: listings, while message patterns normalise to ``members_only``.
_AVAILABILITY_REASONS: dict[str, str] = {
    "needs_auth": "needs_auth",
    "premium_only": "premium_only",
    "premium": "premium_only",
    "subscriber_only": "subscriber_only",
    "subscriber": "subscriber_only",
    "members_only": "members_only",
    "members": "members_only",
    "member_only": "members_only",
    "private": "private",
    "unavailable": "unavailable",
    "age_restricted": "age_restricted",
    "age_gated": "age_restricted",
    "age_restriction": "age_restricted",
    "removed": "removed",
    "deleted": "removed",
    "terminated": "terminated",
    "geo_blocked": "geo_blocked",
    "geo_restricted": "geo_blocked",
    "geo_gated": "geo_blocked",
    "blocked": "geo_blocked",
    "copyright": "copyright",
}


@dataclass(frozen=True)
class FailureInfo:
    """Result of classifying a download failure."""

    category: FailureCategory  # permanent | transient | local
    code: str  # stable machine code
    message: str
    permanent_reason: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_availability(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[\s\-]+", "_", value.strip().lower()).strip("_")


def is_permanent_availability(value: Any) -> bool:
    """True when a yt-dlp ``availability`` value denotes permanent unavailability.

    Permanent values: ``private``, ``unavailable``, ``premium_only``,
    ``subscriber_only``, ``members_only``, ``needs_auth``, ``age_restricted``,
    ``removed``/``deleted``, ``terminated``, ``geo_blocked`` (hyphen/space
    variants accepted).  ``public``, ``unlisted``, empty/None and unknown
    values are not permanent.
    """

    token = _normalize_availability(value)
    return token in _AVAILABILITY_REASONS


def _normalize_message(message: Any) -> str:
    if message is None:
        return ""
    text = str(message).replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'").replace("`", "'")
    return text.casefold()


def _matches(low: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, low) is not None for pattern in patterns)


# ---------------------------------------------------------------------------
# Local patterns (checked first)
# ---------------------------------------------------------------------------

_DISK_FULL_PATTERNS: tuple[str, ...] = (
    r"no space left on device",
    r"\bdisk (?:is )?full\b",
    r"\bnot enough (?:disk |free )?space\b",
    r"\binsufficient (?:disk |free )?space\b",
    r"\bno space left\b",
    r"\bout of disk\b",
    r"\benospc\b",
    r"\berrno\s*[:=]?\s*28\b",
    r"\berrno\s*[:=]?\s*122\b",
    r"\bdisk quota exceeded\b",
    r"\bquota exceeded\b",
)
_READ_ONLY_PATTERNS: tuple[str, ...] = (
    r"read[-_ ]?only file ?system",
    r"\berofs\b",
    r"\berrno\s*[:=]?\s*30\b",
    r"\bread[-_ ]?only (?:filesystem|fs|directory|path|mount|volume|media)\b",
    r"\bwrite[-_ ]?protected\b",
)
_PERMISSION_PATTERNS: tuple[str, ...] = (
    r"permission denied",
    r"\beacces\b",
    r"\berrno\s*[:=]?\s*13\b",
    r"\boperation not permitted\b",
    r"\beperm\b",
    r"\baccess is denied\b",
    r"\binsufficient permissions?\b",
    r"\bpermissionerror\b",
)
_LOCAL_OS_PATTERNS: tuple[str, ...] = (
    r"\bi/o error\b",
    r"\binput/output error\b",
    r"\bno such file or directory\b",
    r"\bfile name too long\b",
    r"\btoo many open files\b",
    r"\bdevice or resource busy\b",
    r"\binvalid cross-device link\b",
    r"\boserror\b",
    r"\berrno\s*[:=]?\s*(?:5|6|9|12|18|20|24|36)\b",
    r"\b(?:failed|unable|cannot|could not|can't) to (?:write|create|rename|move|link|save|mkdir|make directory)\b",
    r"\b(?:failed|unable|cannot|could not|can't) to (?:write|create|rename|move|link|save|mkdir|make directory) (?:the )?(?:file|staging|output|destination|directory|tag)\b",
    r"\b(?:rename|write|staging|tagging|publish) (?:failed|failure|error)\b",
)

_LOCAL_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "oserror",
        "ioerror",
        "permissionerror",
        "filenotfounderror",
        "isadirectoryerror",
        "notadirectoryerror",
        "fileexistserror",
        "blockingioerror",
        "readonlyviolation",
        "audioprocessingerror",
        "publisherror",
        "replaygainerror",
        "storageerror",
        "diskfullerror",
    }
)


# ---------------------------------------------------------------------------
# Bot / PO-token / provider patterns (transient, checked before availability)
# ---------------------------------------------------------------------------

_BOT_PATTERNS: tuple[str, ...] = (
    r"\bnot a bot\b",
    r"\bbot check\b",
    r"\bbot detection\b",
    r"\bbot challenge\b",
    r"\bconfirm you(?:'re| are) (?:not a bot|human)\b",
    r"\bnot a robot\b",
    r"\bcaptcha\b",
    r"\bunusual traffic\b",
    r"\bsuspicious (?:activity|traffic)\b",
)
_PO_TOKEN_PATTERNS: tuple[str, ...] = (
    r"\bpo[-_ ]?token\b",
    r"\bpotoken\b",
    r"\bgvs\b",
    r"\bvisitor data\b",
    r"\bbgutil\b",
    r"\btoken provider\b",
    r"\bprovider (?:outage|error|unavailable|unreachable|refused|timed? ?out|failed|failure|exception|returned)\b",
    r"\b(?:fetch|get|obtain|request|retrieve)\w*\s+(?:a\s+|the\s+)?(?:po[-_ ]?token|token)\b",
    r"\bpo[-_ ]?token provider\b",
    r"\bprovider\b.{0,40}\b(?:unavailable|outage|failed|failure|timed? ?out|refused|unreachable|error)\b",
    r"\b(?:unavailable|outage|failed|failure|timed? ?out|refused|unreachable|error)\b.{0,40}\bprovider\b",
    r"\btoken[-_ ]provider\b",
)


# ---------------------------------------------------------------------------
# Permanent availability message patterns (reason, patterns), checked in order
# ---------------------------------------------------------------------------

_PERMANENT_MESSAGE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "private",
        (
            r"\bprivate video\b",
            r"\bthis video is private\b",
            r"\bvideo (?:is|has been|was) (?:made )?private\b",
            r"\bbecause (?:it's|it is|its) private\b",
            r"\bprivate video\. sign in\b",
        ),
    ),
    (
        "terminated",
        (
            r"account associated with this video",
            r"\b(?:account|channel|uploader|user)\b.{0,50}\bterminated\b",
            r"\bvideo\b.{0,30}\bterminated\b",
            r"\bterminated\b.{0,30}\baccount\b",
        ),
    ),
    (
        "removed",
        (
            r"\b(?:video|content|track|media|it)\b.{0,30}\b(?:has been|was|got|is)\s+(?:removed|deleted)\b",
            r"\bhas been removed by the uploader\b",
            r"\bremoved by the uploader\b",
            r"\bremoved by youtube\b",
            r"\bremoved for violating\b",
            r"\bdeleted video\b",
            r"\bvideo removed\b",
            r"\bthis video has been removed\b",
            r"\bthis video was removed\b",
            r"\bthis video is no longer available because\b.{0,60}\b(?:removed|deleted)\b",
        ),
    ),
    (
        "age_restricted",
        (
            r"\bage[-_ ]?restricted\b",
            r"\bage[-_ ]?gated?\b",
            r"\bsign in to confirm your age\b",
            r"\bconfirm your age\b",
            r"\bverify your age\b",
            r"\bage verification\b",
            r"\binappropriate for some users\b",
            r"\bnot (?:suitable|appropriate) for (?:some|all) (?:users|audiences)\b",
            r"\bthis video (?:is|may be) age\b",
        ),
    ),
    # premium_only is checked before members_only: "available to YouTube
    # Premium members only" is a premium restriction, not a channel-members
    # restriction.
    (
        "premium_only",
        (
            r"\bpremium[-_ ]only\b",
            r"\brequires? (?:a )?(?:youtube )?premium\b",
            r"\bavailable (?:only )?(?:to|with|for|on) (?:youtube )?premium\b",
            r"\bpremium (?:members?|subscription|subscribers?)\b",
            r"\bpaid (?:content|membership|subscription|video)\b",
            r"\brequires? (?:a )?(?:paid )?(?:subscription|purchase|payment)\b",
            r"\bpurchase (?:this|to (?:watch|view|access))\b",
            r"\byoutube premium (?:members?|subscription|required|only)\b",
            r"\bpremium[-_ ]?only\b.{0,20}\bmembers?\b",
        ),
    ),
    (
        "members_only",
        (
            r"\bmembers?[-_ ]only\b",
            r"\bavailable to (?:this channel'?s )?members\b",
            r"\bchannel'?s members\b",
            r"\bjoin this channel\b",
            r"\bmember[-_ ]?exclusive\b",
            r"\bsubscriber[-_ ]only\b",
            r"\bsponsors?[-_ ]only\b",
            r"\bthis video is available to this channel\b",
            r"\bmembership[-_ ]only\b",
        ),
    ),
    (
        "geo_blocked",
        (
            r"\bnot available in (?:your|this) (?:country|region|location|area)\b",
            r"\bunavailable in (?:your|this) (?:country|region|location|area)\b",
            r"\bavailable in your (?:country|region|location|area)\b",
            r"\bblocked (?:it |this video |the video )?in (?:your|this) (?:country|region|location|area)\b",
            r"\bgeo[-_ ]?(?:blocked|restricted|gated)\b",
            r"\bregion[-_ ]locked\b",
            r"\bcountry[-_ ]restricted\b",
            r"\bgeo[-_ ]?restriction\b",
        ),
    ),
    (
        "unavailable",
        (
            r"\bvideo unavailable\b",
            r"\bvideo (?:is )?unavailable\b",
            r"\bthis video (?:is )?(?:not|no longer|isn'?t|isnt) available\b",
            r"\bvideo (?:is )?(?:not|no longer|isn'?t|isnt) available\b",
            r"\bthis (?:content|item|track|media|song) (?:is )?(?:not|no longer|isn'?t|isnt) available\b",
            r"\b(?:content|media|track|song) (?:is )?(?:not|no longer|isn'?t|isnt) available\b",
            r"\b(?:this )?(?:content|media|track|song) (?:is )?unavailable\b",
            r"\bno longer available\b",
            r"\bisn'?t available anymore\b",
            r"\bnot available anymore\b",
            r"\bthis video is not available\b",
        ),
    ),
)

#: reason -> stable code.  Generic ``unavailable`` uses code ``unavailable``.
_PERMANENT_CODES: dict[str, str] = {
    "private": "unavailable_private",
    "terminated": "unavailable_terminated",
    "removed": "unavailable_removed",
    "age_restricted": "unavailable_age_restricted",
    "members_only": "unavailable_members_only",
    "premium_only": "unavailable_premium_only",
    "geo_blocked": "unavailable_geo_blocked",
    "needs_auth": "unavailable_needs_auth",
    "subscriber_only": "unavailable_subscriber_only",
    "copyright": "unavailable_copyright",
    "unavailable": "unavailable",
}


# ---------------------------------------------------------------------------
# Transient patterns
# ---------------------------------------------------------------------------

_RATE_LIMIT_PATTERNS: tuple[str, ...] = (
    r"\b429\b",
    r"\btoo many requests\b",
    r"\brate[-_ ]?limit(?:ed|ing|s)?\b",
    r"\bratelimit(?:ed|ing)?\b",
    r"\bthrottl(?:ed|ing|e)\b",
    r"\bslow down\b",
    r"\brequest was throttled\b",
    r"\bcurrent session has been rate limited\b",
)
_TIMEOUT_PATTERNS: tuple[str, ...] = (
    r"\btime[d]?\s*out\b",
    r"\btimeout\b",
    r"\b(?:connect|read|socket|request|connection)timeout(?:error)?\b",
    r"\bdeadline exceeded\b",
    r"\btook too long\b",
    r"\bexceeded (?:the )?(?:time limit|timeout|deadline)\b",
)
_NETWORK_PATTERNS: tuple[str, ...] = (
    r"\bconnection (?:reset|refused|aborted|error|broken|closed|timed? ?out|terminated)\b",
    r"\bconnectionerror\b",
    r"\bconnection(?:reset|refused|aborted|broken)error\b",
    r"\b(?:failed|unable|cannot|could not|can't) to connect\b",
    r"\b(?:network|connection) (?:is )?(?:unreachable|error|down|failure)\b",
    r"\bnetworkerror\b",
    r"\bno route to host\b",
    r"\b(?:temporary|temporarily) failure in name resolution\b",
    r"\bname or service not known\b",
    r"\bnodename nor servname\b",
    r"\bgetaddrinfo\b",
    r"\bname resolution\b",
    r"\bdns\b",
    r"\bfailed to resolve\b",
    r"\bresolving host\b",
    r"\bremote end closed connection\b",
    r"\bremotedisconnected\b",
    r"\bserver disconnected\b",
    r"\bproxyerror\b",
    r"\bproxy error\b",
    r"\bssl(?:error)?\b",
    r"\bsslerror\b",
    r"\btls(?: handshake)?\b",
    r"\bcertificate verify failed\b",
    r"\beof occurred in violation of protocol\b",
    r"\bincomplete read\b",
    r"\bchunkedencoding\b",
    r"\bmax retries exceeded\b",
    r"\bnewconnectionerror\b",
    r"\burlopen error\b",
    r"\bbad status line\b",
    r"\bunreachable\b",
    r"\b(?:connection|network) (?:interrupted|dropped|lost)\b",
    r"\bhttp error 52[0-9]\b",
    r"\bhttp error 530\b",
)
_SERVER_ERROR_PATTERNS: tuple[str, ...] = (
    r"\b5\d{2}\b",
    r"\binternal server error\b",
    r"\bbad gateway\b",
    r"\bservice (?:temporarily )?unavailable\b",
    r"\bserver error\b",
    r"\bserver_error\b",
    r"\bgateway time-?out\b",
    r"\btemporarily unavailable\b",
    r"\btemporary server error\b",
    r"\boverloaded\b",
    r"\bupstream (?:error|connect|request)\b",
)
_TEMPORARY_PATTERNS: tuple[str, ...] = (
    r"\btry again later\b",
    r"\bplease try again\b",
    r"\btemporarily\b",
    r"\btemporary (?:error|failure|issue|problem)\b",
    r"\bplease retry\b",
    r"\bretry later\b",
    r"\binterrupted\b",
    r"\bunexpected eof\b",
)

_TIMEOUT_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "timeouterror",
        "timeout",
        "timedout",
        "readtimeout",
        "readtimeouterror",
        "connecttimeout",
        "connecttimeouterror",
        "sockettimeout",
        "timeouterror?",
    }
)
_NETWORK_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {
        "connectionerror",
        "connectionreseterror",
        "connectionrefusederror",
        "connectionabortederror",
        "connectionbroken",
        "gaierror",
        "sslerror",
        "sslcertverificationerror",
        "urlerror",
        "proxyerror",
        "newconnectionerror",
        "maxretryerror",
        "remotedisconnected",
        "remotedisconnectederror",
        "serverdisconnectederror",
        "chunkedencodingerror",
        "incompleteread",
        "incompletereaderror",
        "clientconnectionerror",
        "clientpayloaderror",
        "contentdecodingerror",
        "requestsconnectionerror",
        "httperror",
        "badstatusline",
    }
)
_TRANSIENT_EXCEPTION_TYPES: frozenset[str] = frozenset(
    {"downloaderror", "extractorerror", "ytdlperror", "unexpectederror"}
)


def _transient_message_code(low: str) -> str | None:
    """Match transient message patterns (bot/provider, rate limit, ...).

    Returns the stable code or ``None``.  Bot/PO-token/provider patterns are
    included here so the same helper can decide whether a generic ``OSError``
    is really a network error message.
    """

    if _matches(low, _BOT_PATTERNS):
        return "bot_check"
    if _matches(low, _PO_TOKEN_PATTERNS):
        return "po_token_provider"
    if _matches(low, _RATE_LIMIT_PATTERNS):
        return "rate_limited"
    if _matches(low, _TIMEOUT_PATTERNS):
        return "timeout"
    if _matches(low, _NETWORK_PATTERNS):
        return "network_error"
    if _matches(low, _SERVER_ERROR_PATTERNS):
        return "server_error"
    if _matches(low, _TEMPORARY_PATTERNS):
        return "temporary_error"
    return None


# ---------------------------------------------------------------------------
# Public classifier
# ---------------------------------------------------------------------------


def classify_download_error(
    message: str,
    *,
    availability: str | None = None,
    exception_type: str | None = None,
) -> FailureInfo:
    """Classify a download/staging error into permanent, transient or local.

    ``message`` is the human error text (already redacted by the caller where
    needed); ``availability`` is an optional yt-dlp info ``availability``
    value (e.g. ``"premium_only"``); ``exception_type`` is the exception class
    name (e.g. ``"OSError"``, ``"TimeoutError"``).  The returned
    ``FailureInfo.message`` is the original message unchanged.
    """

    raw_message = "" if message is None else str(message)
    low = _normalize_message(raw_message)
    exc = ""
    if exception_type is not None:
        exc = re.sub(r"[\s_]+", "", str(exception_type).strip().casefold())
        # Strip module prefixes such as ``builtins.OSError``.
        exc = exc.rsplit(".", 1)[-1]

    # 1. Local message patterns first: a local disk problem is never a video
    #    problem, even when the message also mentions unavailability.
    if _matches(low, _DISK_FULL_PATTERNS):
        return FailureInfo(FailureCategory.LOCAL, "disk_full", raw_message)
    if _matches(low, _READ_ONLY_PATTERNS):
        return FailureInfo(FailureCategory.LOCAL, "read_only_filesystem", raw_message)
    if _matches(low, _PERMISSION_PATTERNS):
        return FailureInfo(FailureCategory.LOCAL, "permission_denied", raw_message)
    if _matches(low, _LOCAL_OS_PATTERNS):
        return FailureInfo(FailureCategory.LOCAL, "local_os_error", raw_message)

    # 2. Local exception types.  A generic OSError whose message is clearly a
    #    timeout/network error (e.g. ``socket.gaierror`` text) is transient.
    if exc in _LOCAL_EXCEPTION_TYPES:
        if exc == "oserror" and _transient_message_code(low) is not None:
            pass
        elif exc == "permissionerror":
            return FailureInfo(FailureCategory.LOCAL, "permission_denied", raw_message)
        elif exc == "readonlyviolation":
            return FailureInfo(FailureCategory.LOCAL, "read_only_filesystem", raw_message)
        else:
            return FailureInfo(FailureCategory.LOCAL, "local_os_error", raw_message)

    # 3. Bot checks / PO tokens / provider outages are transient even when a
    #    login-style availability hint accompanies them.
    if _matches(low, _BOT_PATTERNS):
        return FailureInfo(FailureCategory.TRANSIENT, "bot_check", raw_message)
    if _matches(low, _PO_TOKEN_PATTERNS):
        return FailureInfo(FailureCategory.TRANSIENT, "po_token_provider", raw_message)

    # 4. Permanent availability hint from the extractor.  The generic hints
    #    ``needs_auth`` (sign-in required) and ``unavailable`` say nothing
    #    about *why*, so a more specific permanent message reason (age
    #    restricted, members-only, premium, private, removed, ...) is
    #    preferred when one matches; specific hints (premium_only,
    #    subscriber_only, private, ...) always win.
    availability_token = _normalize_availability(availability)
    reason = _AVAILABILITY_REASONS.get(availability_token)
    if reason is not None:
        if reason in {"needs_auth", "unavailable"}:
            for specific_reason, patterns in _PERMANENT_MESSAGE_PATTERNS:
                if specific_reason == "unavailable":
                    continue
                if _matches(low, patterns):
                    code = _PERMANENT_CODES.get(specific_reason, f"unavailable_{specific_reason}")
                    return FailureInfo(
                        FailureCategory.PERMANENT, code, raw_message, permanent_reason=specific_reason
                    )
        code = _PERMANENT_CODES.get(reason, f"unavailable_{reason}")
        return FailureInfo(FailureCategory.PERMANENT, code, raw_message, permanent_reason=reason)

    # 5. Permanent availability message patterns.
    for permanent_reason, patterns in _PERMANENT_MESSAGE_PATTERNS:
        if _matches(low, patterns):
            code = _PERMANENT_CODES.get(permanent_reason, f"unavailable_{permanent_reason}")
            return FailureInfo(FailureCategory.PERMANENT, code, raw_message, permanent_reason=permanent_reason)

    # 6. Transient message patterns.
    transient_code = _transient_message_code(low)
    if transient_code is not None:
        return FailureInfo(FailureCategory.TRANSIENT, transient_code, raw_message)

    # 7. Transient exception types.
    if exc in _TIMEOUT_EXCEPTION_TYPES:
        return FailureInfo(FailureCategory.TRANSIENT, "timeout", raw_message)
    if exc in _NETWORK_EXCEPTION_TYPES:
        return FailureInfo(FailureCategory.TRANSIENT, "network_error", raw_message)
    if exc in _TRANSIENT_EXCEPTION_TYPES:
        return FailureInfo(FailureCategory.TRANSIENT, "unknown", raw_message)

    # 8. Unknown errors are transient: retry with backoff rather than
    #    permanently writing a video off.
    return FailureInfo(FailureCategory.TRANSIENT, "unknown", raw_message)
