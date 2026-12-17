from __future__ import annotations

from pathlib import Path

import pytest

from ytm_sync.config import (
    DEFAULT_BGUTIL_URL,
    DEFAULT_MUSICBRAINZ_CONTACT,
    DEFAULT_OUTPUT_DIR,
    load_dotenv_file,
    parse_bool,
    parse_settings,
)
from ytm_sync.errors import ConfigError


def test_defaults_and_legacy_compatibility(tmp_path: Path) -> None:
    settings = parse_settings({})
    assert settings.roots == (Path(DEFAULT_OUTPUT_DIR).expanduser().resolve(),)
    assert settings.read_only is False
    assert settings.musicbrainz.enabled is True
    assert settings.musicbrainz.contact == DEFAULT_MUSICBRAINZ_CONTACT
    assert settings.youtube.bgutil_url == DEFAULT_BGUTIL_URL
    assert settings.ntfy.enabled is False
    assert settings.navidrome.path_mappings == ()


def test_output_dirs_ordered_deduped_and_overridden(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    c = tmp_path / "c"
    settings = parse_settings({"OUTPUT_DIRS": f" {b} {a} {b} "})
    assert settings.roots == (b.resolve(), a.resolve())
    overridden = parse_settings({"OUTPUT_DIRS": f"{a}"}, root_overrides=[c, c])
    assert overridden.roots == (c.resolve(),)
    with pytest.raises(ConfigError, match="at least one"):
        parse_settings({"OUTPUT_DIRS": "   "})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("off", False),
        ("", False),
    ],
)
def test_parse_bool(raw: str, expected: bool) -> None:
    assert parse_bool(raw, default=not expected) is expected


def test_read_only_env_and_cli_override(tmp_path: Path) -> None:
    assert parse_settings({"YTM_SYNC_READ_ONLY": "1"}).read_only is True
    assert parse_settings({"YTM_SYNC_READ_ONLY": "false"}).read_only is False
    assert (
        parse_settings({"YTM_SYNC_READ_ONLY": "0"}, read_only_override=True).read_only
        is True
    )
    with pytest.raises(ConfigError, match="YTM_SYNC_READ_ONLY"):
        parse_settings({"YTM_SYNC_READ_ONLY": "maybe"})
    # --read-only cannot be turned back off by an explicit "0"; env false + no override is false.
    assert parse_settings({"YTM_SYNC_READ_ONLY": "off"}, read_only_override=False).read_only is False


def test_musicbrainz_toggles_and_validation(tmp_path: Path) -> None:
    disabled = parse_settings(
        {
            "YTDL_NO_MUSICBRAINZ": "1",
            "MUSICBRAINZ_CONTACT": "ops@example.org",
            "OUTPUT_DIRS": str(tmp_path),
        }
    )
    assert disabled.musicbrainz.enabled is False
    assert disabled.musicbrainz.contact == "ops@example.org"
    with pytest.raises(ConfigError, match="YTM_SYNC_MB_MATCH_THRESHOLD|MATCH_THRESHOLD"):
        parse_settings({"YTM_SYNC_MB_MATCH_THRESHOLD": "101"})
    with pytest.raises(ConfigError, match="YTM_SYNC_MB_RATE_LIMIT"):
        parse_settings({"YTM_SYNC_MB_RATE_LIMIT": "0.1"})
    with pytest.raises(ConfigError, match="finite|number"):
        parse_settings({"YTM_SYNC_MB_TIMEOUT": "nan"})


def test_youtube_settings_and_cookie_validation(tmp_path: Path) -> None:
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    settings = parse_settings(
        {
            "OUTPUT_DIRS": str(tmp_path),
            "YTDL_COOKIES": str(cookies),
            "YTDL_PO_TOKEN": "super-secret-token",
            "YTDL_BGUTIL_URL": "http://provider:4416/",
        }
    )
    assert settings.youtube.cookies == cookies.resolve()
    assert settings.youtube.po_token == "super-secret-token"
    assert settings.youtube.bgutil_url == "http://provider:4416/"
    assert "super-secret-token" not in repr(settings.youtube)
    assert "super-secret-token" not in repr(settings)
    assert settings.redact("token super-secret-token ok") == "token *** ok"

    # Missing cookie path is a fatal config error (validated before work starts).
    with pytest.raises(ConfigError, match="YTDL_COOKIES"):
        parse_settings({"OUTPUT_DIRS": str(tmp_path), "YTDL_COOKIES": str(tmp_path / "nope.txt")})
    # Explicit empty bgutil URL disables the provider override.
    assert parse_settings({"YTDL_BGUTIL_URL": ""}).youtube.bgutil_url is None
    with pytest.raises(ConfigError, match="YTDL_BGUTIL_URL"):
        parse_settings({"YTDL_BGUTIL_URL": "ftp://not-http"})


def test_ntfy_legacy_lowercase_and_auth_pair(tmp_path: Path) -> None:
    settings = parse_settings(
        {
            "OUTPUT_DIRS": str(tmp_path),
            "NTFY_url": "https://ntfy.example/topic",
            "NTFY_USER": "alice",
            "NTFY_PASSWORD": "hunter2-secret",
        }
    )
    assert settings.ntfy.url == "https://ntfy.example/topic"
    assert settings.ntfy.username == "alice"
    assert settings.ntfy.password == "hunter2-secret"
    assert "hunter2-secret" not in repr(settings)
    assert "hunter2-secret" not in repr(settings.ntfy)
    assert settings.redact("pw=hunter2-secret") == "pw=***"
    # Uppercase wins over legacy mixed-case when both are set.
    assert (
        parse_settings({"NTFY_url": "https://old.example/x", "NTFY_URL": "https://new.example/y"}).ntfy.url
        == "https://new.example/y"
    )
    with pytest.raises(ConfigError, match="NTFY_USER and NTFY_PASSWORD"):
        parse_settings({"NTFY_URL": "https://ntfy.example/t", "NTFY_USER": "alice"})
    with pytest.raises(ConfigError, match="NTFY_URL"):
        parse_settings({"NTFY_URL": "not a url"})


def test_short_secrets_do_not_corrupt_redacted_words(tmp_path: Path) -> None:
    settings = parse_settings(
        {
            "OUTPUT_DIRS": str(tmp_path),
            "NAVI_URL": "http://navidrome",
            "NAVI_USER": "u",
            "NAVI_PASS": "p",
            "SALT": "s",
            "YTDL_PO_TOKEN": "tok",
        }
    )
    text = "Navidrome playlist removal failed: simulated API failure"
    assert settings.redact(text) == text


def test_dotenv_is_discovered_from_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .env in the operator's cwd must be loaded even when the package lives elsewhere."""

    lib = tmp_path / "lib"
    lib.mkdir()
    (tmp_path / ".env").write_text(
        f"OUTPUT_DIRS = {lib}\nYTM_SYNC_READ_ONLY = 1\nMUSICBRAINZ_CONTACT = dotenv@example.org\n",
        encoding="utf-8",
    )
    for key in (
        "OUTPUT_DIRS",
        "YTM_SYNC_READ_ONLY",
        "MUSICBRAINZ_CONTACT",
        "YTM_SYNC_ENV_FILE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    load_dotenv_file()
    settings = parse_settings()
    assert settings.roots == (lib.resolve(),)
    assert settings.read_only is True
    assert settings.musicbrainz.contact == "dotenv@example.org"


def test_explicit_env_file_and_real_env_take_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    env_file = tmp_path / "custom.env"
    env_file.write_text(
        f"OUTPUT_DIRS = {lib}\nYTM_SYNC_READ_ONLY = 1\nMUSICBRAINZ_CONTACT = file@example.org\n",
        encoding="utf-8",
    )
    for key in ("OUTPUT_DIRS", "YTM_SYNC_READ_ONLY", "MUSICBRAINZ_CONTACT", "YTM_SYNC_ENV_FILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MUSICBRAINZ_CONTACT", "real-env@example.org")
    monkeypatch.chdir(tmp_path)
    load_dotenv_file(env_file)
    settings = parse_settings()
    assert settings.roots == (lib.resolve(),)
    assert settings.read_only is True
    # Real environment variables override .env values.
    assert settings.musicbrainz.contact == "real-env@example.org"


def test_navidrome_url_and_path_mapping(tmp_path: Path) -> None:
    music = tmp_path / "music"
    emma = tmp_path / "emma_music"
    env = {
        "OUTPUT_DIRS": f"{music} {emma}",
        "NAVI_URL": "navidrome:4001",
        "NAVI_USER": "guest",
        "NAVI_PASS": "guest-secret",
        "SALT": "salt-secret",
        "NAVI_PATH_MAP": f"/music/org/={music}/;/music/emma/={emma}/",
    }
    settings = parse_settings(env)
    assert settings.navidrome.url == "http://navidrome:4001"
    assert settings.navidrome.password == "guest-secret"
    assert settings.navidrome.salt == "salt-secret"
    assert "guest-secret" not in repr(settings.navidrome)
    assert "salt-secret" not in repr(settings.navidrome)
    assert "guest-secret" not in repr(settings)
    assert settings.redact("guest-secret salt-secret") == "*** ***"
    assert {m.remote_prefix: m.local_root for m in settings.navidrome.path_mappings} == {
        "/music/org": music.resolve(),
        "/music/emma": emma.resolve(),
    }
    # Longest remote prefix is checked first.
    assert [m.remote_prefix for m in settings.navidrome.path_mappings] == [
        "/music/emma",
        "/music/org",
    ]
    settings.navidrome.require_ready()

    # Environment name aliases and missing required values.
    assert parse_settings({"NAVI_PATH_MAP": f"/x/={music}", "OUTPUT_DIRS": str(music)}).navidrome.path_mappings[0].local_root == music.resolve()
    assert "NAVI_PASS" in parse_settings({"OUTPUT_DIRS": str(tmp_path)}).navidrome.missing_fields()
    with pytest.raises(ConfigError, match="Navidrome control requires"):
        parse_settings({"OUTPUT_DIRS": str(tmp_path)}).navidrome.require_ready()
    with pytest.raises(ConfigError, match="NAVI_URL"):
        parse_settings({"OUTPUT_DIRS": str(tmp_path), "NAVI_URL": "ftp://bad"})


@pytest.mark.parametrize(
    "raw_map",
    [
        "no-equals",
        "=/music",
        "/music/org=",
        "/music/org=/not/a/configured/root",
        "music/org=/music",
        "/music/../org=/music",
        "/music\\org=/music",
    ],
)
def test_invalid_path_maps_are_fatal(tmp_path: Path, raw_map: str) -> None:
    env = {"OUTPUT_DIRS": str(tmp_path), "NAVI_PATH_MAP": raw_map}
    with pytest.raises(ConfigError):
        parse_settings(env)


def test_path_map_must_target_configured_root_even_with_overrides(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    env = {"OUTPUT_DIRS": str(a), "NAVI_PATH_MAP": f"/music/org/={a}/"}
    assert parse_settings(env).navidrome.path_mappings[0].local_root == a.resolve()
    with pytest.raises(ConfigError, match="OUTPUT_DIRS"):
        parse_settings(env, root_overrides=[b])


def test_path_map_conflicting_duplicate_remote_rejected(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    env = {
        "OUTPUT_DIRS": f"{a} {b}",
        "NAVI_PATH_MAP": f"/music/org/={a}/;/music/org/={b}/",
    }
    with pytest.raises(ConfigError, match="duplicate path map"):
        parse_settings(env)


def test_retry_and_tool_settings_validation(tmp_path: Path) -> None:
    env = {
        "OUTPUT_DIRS": str(tmp_path),
        "YTM_SYNC_RETRY_MAX_ATTEMPTS": "4",
        "YTM_SYNC_RETRY_BASE_SECONDS": "2.5",
        "YTM_SYNC_RETRY_MAX_SECONDS": "10",
        "YTM_SYNC_RETRY_JITTER": "0.1",
        "YTM_SYNC_UNAVAILABLE_RECHECK_DAYS": "30",
        "YTM_SYNC_FFMPEG": "/opt/ffmpeg",
        "YTM_SYNC_RSGAIN": "/opt/rsgain",
        "YTM_SYNC_REPLAYGAIN_MODE": "full",
        "YTM_SYNC_REPLAYGAIN_BATCH_SIZE": "25",
        "YTM_SYNC_REPLAYGAIN_DISCOVERY": "safe",
        "YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "12.5",
        "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS": "45",
    }
    s = parse_settings(env)
    assert s.retry.max_attempts == 4
    assert s.retry.base_seconds == 2.5
    assert s.retry.max_seconds == 10
    assert s.retry.jitter == 0.1
    assert s.retry.unavailable_recheck_days == 30
    assert s.tools.ffmpeg == "/opt/ffmpeg"
    assert s.tools.rsgain == "/opt/rsgain"
    assert s.tools.replaygain_mode == "full"
    assert s.tools.replaygain_batch_size == 25
    assert s.tools.replaygain_discovery == "safe"
    assert s.tools.replaygain_audit_hours == 12.5
    assert s.tools.cold_mirror_timeout_seconds == 45.0
    assert parse_settings({"OUTPUT_DIRS": str(tmp_path)}).tools.cold_mirror_timeout_seconds == 60.0
    with pytest.raises(ConfigError, match="YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS"):
        parse_settings({"OUTPUT_DIRS": str(tmp_path), "YTM_SYNC_COLD_MIRROR_TIMEOUT_SECONDS": "0"})
    # Incremental ReplayGain is the default; values are case-insensitive.
    assert parse_settings({"OUTPUT_DIRS": str(tmp_path)}).tools.replaygain_mode == "incremental"
    assert parse_settings({"OUTPUT_DIRS": str(tmp_path)}).tools.replaygain_batch_size == 50
    assert parse_settings({"YTM_SYNC_REPLAYGAIN_MODE": "OFF"}).tools.replaygain_mode == "off"
    assert parse_settings({"YTM_SYNC_REPLAYGAIN_MODE": "full-force"}).tools.replaygain_mode == "full-force"


def test_essentia_settings_defaults_match_manual_tagger_run(tmp_path: Path) -> None:
    s = parse_settings({"OUTPUT_DIRS": str(tmp_path)})
    e = s.essentia
    assert e.enabled is False
    assert e.script == "" and e.python == "" and e.model_dir == ""
    assert e.genres == 5
    assert e.genre_threshold == 10.0
    assert e.mood_threshold == 0.5
    assert e.genre_format == "parent_child"
    assert e.overwrite is True
    assert e.timeout == 300.0
    assert e.max_duration == 300


def test_essentia_settings_env_overrides(tmp_path: Path) -> None:
    s = parse_settings(
        {
            "OUTPUT_DIRS": str(tmp_path),
            "YTM_SYNC_ESSENTIA_ENABLED": "1",
            "YTM_SYNC_ESSENTIA_SCRIPT": "/opt/tagger/tag_music.py",
            "YTM_SYNC_ESSENTIA_PYTHON": "/opt/tagger/venv/bin/python",
            "YTM_SYNC_ESSENTIA_MODEL_DIR": "/opt/models",
            "YTM_SYNC_ESSENTIA_GENRES": "8",
            "YTM_SYNC_ESSENTIA_GENRE_THRESHOLD": "12.5",
            "YTM_SYNC_ESSENTIA_MOOD_THRESHOLD": "1.25",
            "YTM_SYNC_ESSENTIA_GENRE_FORMAT": "CHILD_ONLY",
            "YTM_SYNC_ESSENTIA_OVERWRITE": "0",
            "YTM_SYNC_ESSENTIA_TIMEOUT": "420",
            "YTM_SYNC_ESSENTIA_MAX_DURATION": "0",
        }
    )
    e = s.essentia
    assert e.enabled is True
    assert e.script == "/opt/tagger/tag_music.py"
    assert e.python == "/opt/tagger/venv/bin/python"
    assert e.model_dir == "/opt/models"
    assert e.genres == 8
    assert e.genre_threshold == 12.5
    assert e.mood_threshold == 1.25
    assert e.genre_format == "child_only"
    assert e.overwrite is False
    assert e.timeout == 420.0
    assert e.max_duration == 0
    assert parse_settings(
        {"OUTPUT_DIRS": str(tmp_path), "YTM_SYNC_ESSENTIA_ENABLED": "0"}
    ).essentia.enabled is False


@pytest.mark.parametrize(
    ("name", "value", "needle"),
    [
        ("YTM_SYNC_ESSENTIA_ENABLED", "loud", "YTM_SYNC_ESSENTIA_ENABLED"),
        ("YTM_SYNC_ESSENTIA_GENRES", "0", "YTM_SYNC_ESSENTIA_GENRES"),
        ("YTM_SYNC_ESSENTIA_GENRES", "11", "YTM_SYNC_ESSENTIA_GENRES"),
        ("YTM_SYNC_ESSENTIA_GENRES", "five", "YTM_SYNC_ESSENTIA_GENRES"),
        ("YTM_SYNC_ESSENTIA_GENRE_THRESHOLD", "-1", "YTM_SYNC_ESSENTIA_GENRE_THRESHOLD"),
        ("YTM_SYNC_ESSENTIA_GENRE_THRESHOLD", "101", "YTM_SYNC_ESSENTIA_GENRE_THRESHOLD"),
        ("YTM_SYNC_ESSENTIA_MOOD_THRESHOLD", "101", "YTM_SYNC_ESSENTIA_MOOD_THRESHOLD"),
        ("YTM_SYNC_ESSENTIA_GENRE_FORMAT", "parent", "YTM_SYNC_ESSENTIA_GENRE_FORMAT"),
        ("YTM_SYNC_ESSENTIA_OVERWRITE", "maybe", "YTM_SYNC_ESSENTIA_OVERWRITE"),
        ("YTM_SYNC_ESSENTIA_TIMEOUT", "9", "YTM_SYNC_ESSENTIA_TIMEOUT"),
        ("YTM_SYNC_ESSENTIA_TIMEOUT", "7201", "YTM_SYNC_ESSENTIA_TIMEOUT"),
        ("YTM_SYNC_ESSENTIA_MAX_DURATION", "-1", "YTM_SYNC_ESSENTIA_MAX_DURATION"),
        ("YTM_SYNC_ESSENTIA_MAX_DURATION", "3601", "YTM_SYNC_ESSENTIA_MAX_DURATION"),
    ],
)
def test_essentia_settings_validation(
    tmp_path: Path, name: str, value: str, needle: str
) -> None:
    with pytest.raises(ConfigError) as excinfo:
        parse_settings({"OUTPUT_DIRS": str(tmp_path), name: value})
    assert needle in str(excinfo.value)
    defaults = parse_settings({"OUTPUT_DIRS": str(tmp_path)})
    assert defaults.tools.replaygain_discovery == "fast"
    assert defaults.tools.replaygain_audit_hours == 24.0
    assert parse_settings({"YTM_SYNC_REPLAYGAIN_DISCOVERY": "FULL"}).tools.replaygain_discovery == "full"
    assert parse_settings({"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "0"}).tools.replaygain_audit_hours == 0.0
    for bad in (
        {"YTM_SYNC_RETRY_MAX_ATTEMPTS": "0"},
        {"YTM_SYNC_RETRY_BASE_SECONDS": "20", "YTM_SYNC_RETRY_MAX_SECONDS": "10"},
        {"YTM_SYNC_RETRY_JITTER": "2"},
        {"YTM_SYNC_UNAVAILABLE_RECHECK_DAYS": "-1"},
        {"YTM_SYNC_RETRY_MAX_ATTEMPTS": "abc"},
        {"YTM_SYNC_REPLAYGAIN_MODE": "sometimes"},
        {"YTM_SYNC_REPLAYGAIN_BATCH_SIZE": "0"},
        {"YTM_SYNC_REPLAYGAIN_BATCH_SIZE": "1001"},
        {"YTM_SYNC_REPLAYGAIN_DISCOVERY": "turbo"},
        {"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "-1"},
        {"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "nan"},
        {"YTM_SYNC_REPLAYGAIN_AUDIT_HOURS": "abc"},
    ):
        with pytest.raises(ConfigError):
            parse_settings({"OUTPUT_DIRS": str(tmp_path), **bad})
