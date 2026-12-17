"""Typed configuration parsed from environment variables / ``.env``.

Only this module (and the thin CLI bootstrap) reads environment variables.
The rest of the application receives an immutable :class:`Settings` object.
Legacy variable names are preserved, including the mixed-case ``NTFY_url``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping, Sequence

from .errors import ConfigError
from .models import UNAVAILABLE_SENTINEL, UNKNOWN_ALBUM, UNKNOWN_ARTIST, UNKNOWN_TITLE

DEFAULT_OUTPUT_DIR = "/music"
DEFAULT_BGUTIL_URL = "http://bgutil-provider:4416"
DEFAULT_MUSICBRAINZ_CONTACT = "ytm-sync@localhost"
DEFAULT_NAVI_VERSION = "1.16.1"
DEFAULT_NAVI_CLIENT = "ytm-sync"


def parse_bool(raw: str | None, *, default: bool = False) -> bool:
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", ""}:
        return False
    raise ConfigError(f"invalid boolean value {raw!r} (use 1/true/yes/on or 0/false/no/off)")


def _env(env: Mapping[str, str], *names: str, default: str | None = None) -> str | None:
    for name in names:
        if name in env and env[name] is not None:
            return env[name]
    return default


def _optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _parse_int(name: str, raw: str | None, *, default: int, minimum: int, maximum: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum or (maximum is not None and value > maximum):
        upper = f"..{maximum}" if maximum is not None else " or more"
        raise ConfigError(f"{name} must be {minimum}{upper}, got {value}")
    return value


def _parse_float(
    name: str,
    raw: str | None,
    *,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value != value or value in (float("inf"), float("-inf")):
        raise ConfigError(f"{name} must be finite, got {raw!r}")
    if minimum is not None:
        too_low = value <= minimum if exclusive_minimum else value < minimum
        if too_low:
            relation = ">" if exclusive_minimum else ">="
            raise ConfigError(f"{name} must be {relation} {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {value}")
    return value


def _validate_http_url(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if not re.match(r"^https?://[^\s/]+", value, re.IGNORECASE):
        raise ConfigError(f"{name} must be an http(s) URL, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class PathMapping:
    """Map a Navidrome-reported POSIX path prefix to a configured local root.

    Example: ``/music/org`` -> ``/music`` turns
    ``/music/org/Artist/Album/Track.opus`` into
    ``/music/Artist/Album/Track.opus``.
    """

    remote_prefix: str
    local_root: Path


@dataclass(frozen=True, slots=True)
class YouTubeSettings:
    cookies: Path | None = None
    po_token: str | None = None
    bgutil_url: str | None = DEFAULT_BGUTIL_URL
    socket_timeout: float = 30.0

    def __repr__(self) -> str:
        return (
            "YouTubeSettings(cookies="
            + ("<set>" if self.cookies else "None")
            + ", po_token="
            + ("<redacted>" if self.po_token else "None")
            + f", bgutil_url={self.bgutil_url!r}, socket_timeout={self.socket_timeout!r})"
        )


@dataclass(frozen=True, slots=True)
class MusicBrainzSettings:
    enabled: bool = True
    contact: str = DEFAULT_MUSICBRAINZ_CONTACT
    timeout: float = 10.0
    rate_limit_seconds: float = 1.0
    match_threshold: float = 82.0
    preferred_countries: tuple[str, ...] = ("XW", "US")


@dataclass(frozen=True, slots=True)
class NtfySettings:
    url: str | None = None
    username: str | None = None
    password: str | None = None
    timeout: float = 15.0

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def __repr__(self) -> str:
        return (
            f"NtfySettings(url={self.url!r}, username={self.username!r}, password="
            + ("<redacted>" if self.password else "None")
            + f", timeout={self.timeout!r})"
        )


@dataclass(frozen=True, slots=True)
class NavidromeSettings:
    url: str | None = None
    user: str | None = None
    password: str | None = None
    salt: str | None = None
    api_version: str = DEFAULT_NAVI_VERSION
    client: str = DEFAULT_NAVI_CLIENT
    timeout: float = 15.0
    path_mappings: tuple[PathMapping, ...] = ()

    def missing_fields(self) -> list[str]:
        missing: list[str] = []
        for label, value in (
            ("NAVI_URL", self.url),
            ("NAVI_USER", self.user),
            ("NAVI_PASS", self.password),
            ("SALT", self.salt),
        ):
            if not value:
                missing.append(label)
        return missing

    def require_ready(self) -> None:
        missing = self.missing_fields()
        if missing:
            raise ConfigError("Navidrome control requires: " + ", ".join(missing))
        if not self.url or not re.match(r"^https?://[^\s/]+", self.url, re.IGNORECASE):
            raise ConfigError(f"NAVI_URL must be an http(s) URL, got {self.url!r}")

    def __repr__(self) -> str:
        return (
            f"NavidromeSettings(url={self.url!r}, user={self.user!r}, password="
            + ("<redacted>" if self.password else "None")
            + ", salt="
            + ("<redacted>" if self.salt else "None")
            + f", api_version={self.api_version!r}, client={self.client!r}, timeout={self.timeout!r}, "
            + f"path_mappings={self.path_mappings!r})"
        )


@dataclass(frozen=True, slots=True)
class RetrySettings:
    max_attempts: int = 2
    base_seconds: float = 30.0
    max_seconds: float = 900.0
    jitter: float = 0.2
    unavailable_recheck_days: int = 0


@dataclass(frozen=True, slots=True)
class ToolSettings:
    ffmpeg: str = "ffmpeg"
    ffmpeg_timeout: float = 180.0
    rsgain: str = "rsgain"
    rsgain_timeout: float = 1800.0
    # incremental: only files new/changed since the per-root ReplayGain ledger
    # was last updated; full: rsgain easy -S over the whole root every pass;
    # full-force: rsgain easy without -S (rewrite existing ReplayGain tags);
    # off: never invoke rsgain.
    replaygain_mode: str = "incremental"
    replaygain_batch_size: int = 50
    # Directory-mtime discovery index: fast (skip statting files in unchanged
    # dirs; periodic audit catches in-place edits), safe (cache directory
    # listings but still stat every audio file), full (walk everything).
    replaygain_discovery: str = "fast"
    replaygain_audit_hours: float = 24.0
    # Hard wall-clock budget for mirroring the active DB into the in-library
    # cold copy (local SQLite snapshot + copy/fsync/rename on the library FS).
    cold_mirror_timeout_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class EssentiaSettings:
    """CPU Essentia content tagging for newly published tracks.

    Defaults mirror the manual tagger run (``--auto -gt 10 -w 1 -g 5``:
    5 genres, 10% genre threshold, tagger mood default 0.5%, parent-child
    format, confidence tags enabled).  ``overwrite`` defaults to True so
    Essentia's genre/mood tags replace metadata genre written earlier by the
    base tagger on the same new file; set it false to preserve an existing
    GENRE/MOOD tag (the tagger then skips that tag and its confidence tag).
    """

    enabled: bool = False
    # Empty = bundled vendored tagger script / current Python interpreter /
    # tagger default model directory (~/essentia_models).  Docker sets the
    # model dir to /app/essentia_models.
    script: str = ""
    python: str = ""
    model_dir: str = ""
    genres: int = 5
    genre_threshold: float = 10.0
    mood_threshold: float = 0.5
    genre_format: str = "parent_child"
    overwrite: bool = True
    timeout: float = 300.0
    max_duration: int = 300


@dataclass(frozen=True, slots=True)
class Settings:
    roots: tuple[Path, ...]
    read_only: bool = False
    #: When set, per-root SQLite state and lock files live under this local
    #: directory instead of ``<root>/.ytm-sync`` (see state_paths.py).  Useful
    #: when library roots are on SMB/NFS/mergerfs/FUSE mounts where SQLite WAL
    #: cannot lock reliably.
    state_dir: Path | None = None
    youtube: YouTubeSettings = field(default_factory=YouTubeSettings)
    musicbrainz: MusicBrainzSettings = field(default_factory=MusicBrainzSettings)
    ntfy: NtfySettings = field(default_factory=NtfySettings)
    navidrome: NavidromeSettings = field(default_factory=NavidromeSettings)
    retry: RetrySettings = field(default_factory=RetrySettings)
    tools: ToolSettings = field(default_factory=ToolSettings)
    essentia: EssentiaSettings = field(default_factory=EssentiaSettings)
    http_timeout: float = 15.0
    _secrets: tuple[str, ...] = field(default=(), repr=False, compare=False)

    def redact(self, text: object) -> str:
        result = str(text)
        for secret in self._secrets:
            if secret:
                result = result.replace(secret, "***")
        return result

    def without_read_only(self) -> "Settings":
        return replace(self, read_only=False)

    def __repr__(self) -> str:
        return (
            f"Settings(roots={self.roots!r}, read_only={self.read_only!r}, state_dir={self.state_dir!r}, "
            f"youtube={self.youtube!r}, "
            f"musicbrainz={self.musicbrainz!r}, ntfy={self.ntfy!r}, navidrome={self.navidrome!r}, "
            f"retry={self.retry!r}, tools={self.tools!r}, essentia={self.essentia!r}, "
            f"http_timeout={self.http_timeout!r})"
        )


def _resolve_roots(raw_output_dirs: str | None) -> tuple[Path, ...]:
    raw = raw_output_dirs if raw_output_dirs is not None else DEFAULT_OUTPUT_DIR
    parts = raw.split()
    if not parts:
        raise ConfigError("OUTPUT_DIRS is empty; configure at least one library root")
    roots: list[Path] = []
    seen: set[str] = set()
    for part in parts:
        if "\x00" in part:
            raise ConfigError("OUTPUT_DIRS contains a NUL byte")
        root = Path(os.path.expanduser(part))
        try:
            root = root.resolve(strict=False)
        except OSError as exc:
            raise ConfigError(f"invalid library root {part!r}: {exc}") from exc
        key = os.path.normcase(str(root))
        if key in seen:
            continue
        seen.add(key)
        roots.append(root)
    return tuple(roots)


def _parse_path_map(raw: str | None, roots: Sequence[Path]) -> tuple[PathMapping, ...]:
    if raw is None or not raw.strip():
        return ()
    root_keys = {os.path.normcase(str(root.resolve(strict=False))): root for root in roots}
    mappings: list[PathMapping] = []
    seen_remote: dict[str, Path] = {}
    # Semicolon or newline separated; each entry is REMOTE_PREFIX=LOCAL_ROOT.
    entries = [part.strip() for part in re.split(r"[;\r\n]+", raw) if part.strip()]
    for entry in entries:
        if "=" not in entry:
            raise ConfigError(
                f"invalid path map entry {entry!r}; expected REMOTE_PREFIX=LOCAL_ROOT"
            )
        remote_raw, local_raw = entry.split("=", 1)
        remote = remote_raw.strip()
        local_text = local_raw.strip()
        if not remote or not local_text:
            raise ConfigError(f"invalid path map entry {entry!r}; both sides are required")
        if "\x00" in remote or "\x00" in local_text:
            raise ConfigError("path map entry contains a NUL byte")
        if not remote.startswith("/"):
            raise ConfigError(
                f"path map remote prefix must be an absolute POSIX path starting with '/': {remote!r}"
            )
        if "\\" in remote:
            raise ConfigError(f"path map remote prefix must use forward slashes: {remote!r}")
        remote_norm = remote.rstrip("/")
        if not remote_norm:
            raise ConfigError("path map remote prefix cannot be '/'")
        if any(part == ".." for part in remote_norm.split("/")):
            raise ConfigError(f"path map remote prefix cannot contain '..': {remote!r}")
        local = Path(os.path.expanduser(local_text)).resolve(strict=False)
        local_key = os.path.normcase(str(local))
        if local_key not in root_keys:
            raise ConfigError(
                f"path map local root {local} must be one of OUTPUT_DIRS: "
                + ", ".join(str(r) for r in roots)
            )
        if remote_norm in seen_remote:
            if os.path.normcase(str(seen_remote[remote_norm])) != local_key:
                raise ConfigError(f"duplicate path map for remote prefix {remote_norm!r} with different local roots")
            continue
        seen_remote[remote_norm] = local
        mappings.append(PathMapping(remote_prefix=remote_norm, local_root=root_keys[local_key]))
    # Longest remote prefix first so /music/org wins over a shorter /music map.
    mappings.sort(key=lambda m: (-len(m.remote_prefix), m.remote_prefix))
    return tuple(mappings)


def parse_settings(
    env: Mapping[str, str] | None = None,
    *,
    root_overrides: Sequence[str | Path] | None = None,
    read_only_override: bool = False,
) -> Settings:
    """Parse and validate settings from an environment mapping.

    ``root_overrides`` corresponds to the CLI ``--root`` option.  When given,
    it replaces ``OUTPUT_DIRS`` entirely.
    """

    source: Mapping[str, str] = os.environ if env is None else env

    if root_overrides:
        roots: list[Path] = []
        seen: set[str] = set()
        for raw_root in root_overrides:
            text = os.fspath(raw_root)
            if not text.strip():
                raise ConfigError("--root cannot be empty")
            root = Path(os.path.expanduser(text)).resolve(strict=False)
            key = os.path.normcase(str(root))
            if key not in seen:
                seen.add(key)
                roots.append(root)
        root_tuple = tuple(roots)
    else:
        root_tuple = _resolve_roots(source.get("OUTPUT_DIRS"))

    try:
        env_read_only = parse_bool(source.get("YTM_SYNC_READ_ONLY"), default=False)
    except ConfigError as exc:
        raise ConfigError(f"YTM_SYNC_READ_ONLY: {exc}") from exc
    read_only = bool(read_only_override or env_read_only)

    raw_state_dir = _optional_text(source.get("YTM_SYNC_STATE_DIR"))
    state_dir: Path | None = None
    if raw_state_dir is not None:
        if "\x00" in raw_state_dir:
            raise ConfigError("YTM_SYNC_STATE_DIR contains a NUL byte")
        state_dir = Path(os.path.expanduser(raw_state_dir)).resolve(strict=False)
        if state_dir.exists() and not state_dir.is_dir():
            raise ConfigError(f"YTM_SYNC_STATE_DIR is not a directory: {state_dir}")

    try:
        no_mb = parse_bool(source.get("YTDL_NO_MUSICBRAINZ"), default=False)
    except ConfigError as exc:
        raise ConfigError(f"YTDL_NO_MUSICBRAINZ: {exc}") from exc
    contact = _optional_text(source.get("MUSICBRAINZ_CONTACT")) or DEFAULT_MUSICBRAINZ_CONTACT
    mb_timeout = _parse_float(
        "YTM_SYNC_MB_TIMEOUT", source.get("YTM_SYNC_MB_TIMEOUT"), default=10.0, minimum=0.1, maximum=600.0
    )
    mb_rate = _parse_float(
        "YTM_SYNC_MB_RATE_LIMIT",
        source.get("YTM_SYNC_MB_RATE_LIMIT"),
        default=1.0,
        minimum=1.0,
        maximum=60.0,
    )
    mb_threshold = _parse_float(
        "YTM_SYNC_MB_MATCH_THRESHOLD",
        source.get("YTM_SYNC_MB_MATCH_THRESHOLD"),
        default=82.0,
        minimum=0.0,
        maximum=100.0,
    )
    musicbrainz = MusicBrainzSettings(
        enabled=not no_mb,
        contact=contact,
        timeout=mb_timeout,
        rate_limit_seconds=mb_rate,
        match_threshold=mb_threshold,
    )

    cookies_raw = _optional_text(source.get("YTDL_COOKIES"))
    cookies: Path | None = None
    if cookies_raw:
        cookies = Path(os.path.expanduser(cookies_raw))
        try:
            cookies = cookies.resolve(strict=False)
        except OSError as exc:
            raise ConfigError(f"invalid YTDL_COOKIES path {cookies_raw!r}: {exc}") from exc
        if not cookies.is_file():
            raise ConfigError(f"YTDL_COOKIES file does not exist or is not a regular file: {cookies}")

    po_token = _optional_text(source.get("YTDL_PO_TOKEN"))
    bgutil_present = "YTDL_BGUTIL_URL" in source
    bgutil_raw = _optional_text(source.get("YTDL_BGUTIL_URL"))
    if bgutil_present:
        bgutil_url = _validate_http_url("YTDL_BGUTIL_URL", bgutil_raw)
    else:
        bgutil_url = DEFAULT_BGUTIL_URL
    ytdlp_socket_timeout = _parse_float(
        "YTM_SYNC_YTDLP_SOCKET_TIMEOUT",
        source.get("YTM_SYNC_YTDLP_SOCKET_TIMEOUT"),
        default=30.0,
        minimum=0.1,
        maximum=600.0,
    )
    youtube = YouTubeSettings(
        cookies=cookies,
        po_token=po_token,
        bgutil_url=bgutil_url,
        socket_timeout=ytdlp_socket_timeout,
    )

    http_timeout = _parse_float(
        "YTM_SYNC_HTTP_TIMEOUT",
        source.get("YTM_SYNC_HTTP_TIMEOUT"),
        default=15.0,
        minimum=0.1,
        maximum=600.0,
    )

    ntfy_url = _validate_http_url("NTFY_URL", _env(source, "NTFY_URL", "NTFY_url"))
    ntfy_user = _optional_text(source.get("NTFY_USER"))
    ntfy_password = _optional_text(source.get("NTFY_PASSWORD"))
    if (ntfy_user is None) != (ntfy_password is None):
        raise ConfigError("NTFY_USER and NTFY_PASSWORD must be set together (or both omitted)")
    ntfy = NtfySettings(url=ntfy_url, username=ntfy_user, password=ntfy_password, timeout=http_timeout)

    navi_url = _optional_text(_env(source, "NAVI_URL", "NAVI_url"))
    if navi_url and not navi_url.startswith(("http://", "https://")):
        # Legacy accepted a bare host:port; preserve compatibility.
        if re.match(r"^[^\s/:]+(?::\d+)?(?:/.*)?$", navi_url):
            navi_url = "http://" + navi_url
        else:
            raise ConfigError(f"NAVI_URL is not a valid host[:port] or http(s) URL: {navi_url!r}")
    if navi_url:
        navi_url = _validate_http_url("NAVI_URL", navi_url)
    navi_user = _optional_text(source.get("NAVI_USER"))
    navi_pass = _optional_text(source.get("NAVI_PASS"))
    navi_salt = _optional_text(source.get("SALT"))
    sub_ver = _optional_text(source.get("SUB_VER")) or DEFAULT_NAVI_VERSION
    sub_client = _optional_text(source.get("SUB_C")) or DEFAULT_NAVI_CLIENT
    if any(ch.isspace() for ch in sub_ver) or any(ch.isspace() for ch in sub_client):
        raise ConfigError("SUB_VER and SUB_C must not contain whitespace")
    raw_map = _env(source, "NAVI_PATH_MAP", "YTM_SYNC_PATH_MAP")
    path_mappings = _parse_path_map(raw_map, root_tuple)
    navidrome = NavidromeSettings(
        url=navi_url,
        user=navi_user,
        password=navi_pass,
        salt=navi_salt,
        api_version=sub_ver,
        client=sub_client,
        timeout=http_timeout,
        path_mappings=path_mappings,
    )

    max_attempts = _parse_int(
        "YTM_SYNC_RETRY_MAX_ATTEMPTS", source.get("YTM_SYNC_RETRY_MAX_ATTEMPTS"), default=2, minimum=1, maximum=10
    )
    base_seconds = _parse_float(
        "YTM_SYNC_RETRY_BASE_SECONDS",
        source.get("YTM_SYNC_RETRY_BASE_SECONDS"),
        default=30.0,
        minimum=0.0,
        maximum=86400.0,
    )
    max_seconds = _parse_float(
        "YTM_SYNC_RETRY_MAX_SECONDS",
        source.get("YTM_SYNC_RETRY_MAX_SECONDS"),
        default=900.0,
        minimum=0.0,
        maximum=604800.0,
    )
    if max_seconds < base_seconds:
        raise ConfigError("YTM_SYNC_RETRY_MAX_SECONDS must be >= YTM_SYNC_RETRY_BASE_SECONDS")
    jitter = _parse_float(
        "YTM_SYNC_RETRY_JITTER",
        source.get("YTM_SYNC_RETRY_JITTER"),
        default=0.2,
        minimum=0.0,
        maximum=1.0,
    )
    recheck_days = _parse_int(
        "YTM_SYNC_UNAVAILABLE_RECHECK_DAYS",
        source.get("YTM_SYNC_UNAVAILABLE_RECHECK_DAYS"),
        default=0,
        minimum=0,
        maximum=3650,
    )
    retry = RetrySettings(
        max_attempts=max_attempts,
        base_seconds=base_seconds,
        max_seconds=max_seconds,
        jitter=jitter,
        unavailable_recheck_days=recheck_days,
    )

    replaygain_mode = (_optional_text(source.get("YTM_SYNC_REPLAYGAIN_MODE")) or "incremental").lower()
    if replaygain_mode not in {"incremental", "full", "full-force", "off"}:
        raise ConfigError(
            "YTM_SYNC_REPLAYGAIN_MODE must be one of: incremental, full, full-force, off; "
            f"got {replaygain_mode!r}"
        )
    replaygain_batch_size = _parse_int(
        "YTM_SYNC_REPLAYGAIN_BATCH_SIZE",
        source.get("YTM_SYNC_REPLAYGAIN_BATCH_SIZE"),
        default=50,
        minimum=1,
        maximum=1000,
    )
    replaygain_discovery = (
        _optional_text(source.get("YTM_SYNC_REPLAYGAIN_DISCOVERY")) or "fast"
    ).lower()
    if replaygain_discovery not in {"fast", "safe", "full"}:
        raise ConfigError(
            "YTM_SYNC_REPLAYGAIN_DISCOVERY must be one of: fast, safe, full; "
            f"got {replaygain_discovery!r}"
        )
    replaygain_audit_hours = _parse_float(
        "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS",
        source.get("YTM_SYNC_REPLAYGAIN_AUDIT_HOURS"),
        default=24.0,
        minimum=0.0,
        maximum=87600.0,
    )
    cold_mirror_timeout_seconds = _parse_float(
        "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS",
        source.get("YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS"),
        default=60.0,
        minimum=1.0,
        maximum=3600.0,
    )
    tools = ToolSettings(
        ffmpeg=_optional_text(source.get("YTM_SYNC_FFMPEG")) or "ffmpeg",
        ffmpeg_timeout=_parse_float(
            "YTM_SYNC_FFMPEG_TIMEOUT", source.get("YTM_SYNC_FFMPEG_TIMEOUT"), default=180.0, minimum=1.0, maximum=3600.0
        ),
        rsgain=_optional_text(source.get("YTM_SYNC_RSGAIN")) or "rsgain",
        rsgain_timeout=_parse_float(
            "YTM_SYNC_RSGAIN_TIMEOUT",
            source.get("YTM_SYNC_RSGAIN_TIMEOUT"),
            default=1800.0,
            minimum=1.0,
            maximum=86400.0,
        ),
        replaygain_mode=replaygain_mode,
        replaygain_batch_size=replaygain_batch_size,
        replaygain_discovery=replaygain_discovery,
        replaygain_audit_hours=replaygain_audit_hours,
        cold_mirror_timeout_seconds=cold_mirror_timeout_seconds,
    )

    try:
        essentia_enabled = parse_bool(
            source.get("YTM_SYNC_ESSENTIA_ENABLED"), default=False
        )
    except ConfigError as exc:
        raise ConfigError(f"YTM_SYNC_ESSENTIA_ENABLED: {exc}") from exc
    essentia_genre_format = (
        _optional_text(source.get("YTM_SYNC_ESSENTIA_GENRE_FORMAT"))
        or "parent_child"
    ).lower()
    if essentia_genre_format not in {"parent_child", "child_parent", "child_only", "raw"}:
        raise ConfigError(
            "YTM_SYNC_ESSENTIA_GENRE_FORMAT must be one of: parent_child, "
            f"child_parent, child_only, raw; got {essentia_genre_format!r}"
        )
    try:
        essentia_overwrite = parse_bool(
            source.get("YTM_SYNC_ESSENTIA_OVERWRITE"), default=True
        )
    except ConfigError as exc:
        raise ConfigError(f"YTM_SYNC_ESSENTIA_OVERWRITE: {exc}") from exc
    essentia = EssentiaSettings(
        enabled=essentia_enabled,
        script=_optional_text(source.get("YTM_SYNC_ESSENTIA_SCRIPT")) or "",
        python=_optional_text(source.get("YTM_SYNC_ESSENTIA_PYTHON")) or "",
        model_dir=_optional_text(source.get("YTM_SYNC_ESSENTIA_MODEL_DIR")) or "",
        genres=_parse_int(
            "YTM_SYNC_ESSENTIA_GENRES",
            source.get("YTM_SYNC_ESSENTIA_GENRES"),
            default=5,
            minimum=1,
            maximum=10,
        ),
        genre_threshold=_parse_float(
            "YTM_SYNC_ESSENTIA_GENRE_THRESHOLD",
            source.get("YTM_SYNC_ESSENTIA_GENRE_THRESHOLD"),
            default=10.0,
            minimum=0.0,
            maximum=100.0,
        ),
        mood_threshold=_parse_float(
            "YTM_SYNC_ESSENTIA_MOOD_THRESHOLD",
            source.get("YTM_SYNC_ESSENTIA_MOOD_THRESHOLD"),
            default=0.5,
            minimum=0.0,
            maximum=100.0,
        ),
        genre_format=essentia_genre_format,
        overwrite=essentia_overwrite,
        timeout=_parse_float(
            "YTM_SYNC_ESSENTIA_TIMEOUT",
            source.get("YTM_SYNC_ESSENTIA_TIMEOUT"),
            default=300.0,
            minimum=10.0,
            maximum=7200.0,
        ),
        max_duration=_parse_int(
            "YTM_SYNC_ESSENTIA_MAX_DURATION",
            source.get("YTM_SYNC_ESSENTIA_MAX_DURATION"),
            default=300,
            minimum=0,
            maximum=3600,
        ),
    )

    # Redaction is a defensive net for logs/error strings, not a substitute
    # for never putting secrets into messages.  Very short values (e.g. a
    # one-character test password) would corrupt ordinary words if replaced
    # as substrings, so only values of at least 4 characters are redacted.
    secrets: list[str] = []
    candidates: list[str | None] = [po_token, ntfy_password, navi_pass, navi_salt]
    if navi_pass and navi_salt:
        import hashlib as _hashlib

        candidates.append(_hashlib.md5((navi_pass + navi_salt).encode("utf-8")).hexdigest())
    for secret in candidates:
        if secret and len(secret) >= 4 and secret not in secrets:
            secrets.append(secret)

    return Settings(
        roots=root_tuple,
        read_only=read_only,
        state_dir=state_dir,
        youtube=youtube,
        musicbrainz=musicbrainz,
        ntfy=ntfy,
        navidrome=navidrome,
        retry=retry,
        tools=tools,
        essentia=essentia,
        http_timeout=http_timeout,
        _secrets=tuple(secrets),
    )


def load_dotenv_file(path: str | Path | None = None) -> None:
    """Load a ``.env`` file into ``os.environ`` without overriding real env.

    Called only by the CLI bootstrap.  Missing files are ignored, matching
    python-dotenv's behaviour.  ``YTM_SYNC_ENV_FILE`` selects an explicit file;
    otherwise the current working directory is searched upwards for ``.env``
    (``usecwd=True``).  This matters when the package is installed outside the
    project directory: python-dotenv's default would search from this module's
    source location instead of the operator's working directory.
    """

    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise ConfigError("python-dotenv is required to read .env files") from exc

    explicit = path if path is not None else os.environ.get("YTM_SYNC_ENV_FILE")
    if explicit:
        load_dotenv(dotenv_path=Path(os.path.expanduser(os.fspath(explicit))), override=False)
    else:
        found = find_dotenv(usecwd=True)
        if found:
            load_dotenv(dotenv_path=found, override=False)


__all__ = [
    "DEFAULT_BGUTIL_URL",
    "DEFAULT_MUSICBRAINZ_CONTACT",
    "DEFAULT_OUTPUT_DIR",
    "EssentiaSettings",
    "MusicBrainzSettings",
    "NavidromeSettings",
    "NtfySettings",
    "PathMapping",
    "RetrySettings",
    "Settings",
    "ToolSettings",
    "UNKNOWN_ALBUM",
    "UNKNOWN_ARTIST",
    "UNKNOWN_TITLE",
    "UNAVAILABLE_SENTINEL",
    "YouTubeSettings",
    "load_dotenv_file",
    "parse_bool",
    "parse_settings",
]
