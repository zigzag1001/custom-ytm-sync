"""Unit tests for CLI console logging configuration and verbosity flags."""

from __future__ import annotations

import io
import logging
import re

import pytest

from ytm_sync.cli import build_parser
from ytm_sync.console import (
    LOGGER_NAME,
    configure_console_logging,
    console_progress,
    log_level_name,
    restore_console_logging,
    resolve_console_level,
    snapshot_console_logging,
)
from ytm_sync.errors import ConfigError


def test_default_console_level_is_info() -> None:
    assert resolve_console_level(env={}) == logging.INFO
    assert resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": "  "}) == logging.INFO
    assert resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": "info"}) == logging.INFO
    assert resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": "INFO"}) == logging.INFO


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("debug", logging.DEBUG),
        ("verbose", logging.DEBUG),
        ("warning", logging.WARNING),
        ("warn", logging.WARNING),
        ("quiet", logging.WARNING),
        ("error", logging.ERROR),
        ("off", logging.CRITICAL + 10),
        ("silent", logging.CRITICAL + 10),
        ("none", logging.CRITICAL + 10),
    ],
)
def test_env_level_aliases(value: str, expected: int) -> None:
    assert resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": value}) == expected
    assert resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": value.upper()}) == expected


def test_flags_override_env() -> None:
    env = {"YTM_SYNC_LOG_LEVEL": "off"}
    assert resolve_console_level(verbose=True, env=env) == logging.DEBUG
    assert resolve_console_level(quiet=True, env={"YTM_SYNC_LOG_LEVEL": "debug"}) == logging.WARNING
    with pytest.raises(ConfigError, match="--verbose and --quiet cannot be combined"):
        resolve_console_level(verbose=True, quiet=True, env=env)


def test_invalid_env_value_is_a_config_error() -> None:
    # Invalid env is rejected even when a valid override flag supplies the
    # level for this run (flags override valid env, they do not mask mistakes).
    for kwargs in ({}, {"verbose": True}, {"quiet": True}):
        with pytest.raises(ConfigError) as excinfo:
            resolve_console_level(env={"YTM_SYNC_LOG_LEVEL": "loud"}, **kwargs)
        message = str(excinfo.value)
        assert "YTM_SYNC_LOG_LEVEL" in message
        assert "loud" in message
        assert "debug, info, warning, error, off" in message


def test_level_names() -> None:
    assert log_level_name(logging.INFO) == "info"
    assert log_level_name(logging.DEBUG) == "debug"
    assert log_level_name(logging.WARNING) == "warning"
    assert log_level_name(logging.CRITICAL + 10) == "off"


def test_info_logs_reach_the_configured_stream_with_timestamp_and_level() -> None:
    stream = io.StringIO()
    logger = configure_console_logging(env={}, stream=stream)
    try:
        logger.info("hello info")
        logging.getLogger("ytm_sync.services.sync").debug("hidden debug")
        logging.getLogger("ytm_sync.services.sync").warning("visible warning")
        console_progress("Processing root /music ...")
    finally:
        configure_console_logging(env={"YTM_SYNC_LOG_LEVEL": "off"}, stream=io.StringIO())
    text = stream.getvalue()
    lines = text.splitlines()
    assert len(lines) == 3, text
    for line in lines:
        assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (INFO|WARNING)\s", line), line
    assert "INFO    hello info" in lines[0]
    assert "WARNING visible warning" in lines[1]
    assert "INFO    Processing root /music ..." in lines[2]
    assert "hidden debug" not in text


def test_verbose_enables_debug_and_quiet_suppresses_info() -> None:
    debug_stream = io.StringIO()
    configure_console_logging(verbose=True, env={}, stream=debug_stream)
    logging.getLogger("ytm_sync.sync").debug("deep detail")
    assert "DEBUG   deep detail" in debug_stream.getvalue()

    quiet_stream = io.StringIO()
    configure_console_logging(quiet=True, env={}, stream=quiet_stream)
    logging.getLogger("ytm_sync.sync").info("not shown")
    logging.getLogger("ytm_sync.sync").debug("not shown either")
    logging.getLogger("ytm_sync.sync").warning("shown warning")
    text = quiet_stream.getvalue()
    assert "not shown" not in text
    assert "WARNING shown warning" in text

    off_stream = io.StringIO()
    configure_console_logging(env={"YTM_SYNC_LOG_LEVEL": "off"}, stream=off_stream)
    logging.getLogger("ytm_sync.sync").warning("not shown off")
    logging.getLogger("ytm_sync.sync").error("not shown off")
    assert off_stream.getvalue() == ""

    # Leave the global logger silent for other tests.
    configure_console_logging(env={"YTM_SYNC_LOG_LEVEL": "off"}, stream=io.StringIO())


def test_repeated_configuration_replaces_the_handler_without_duplicates() -> None:
    first = io.StringIO()
    second = io.StringIO()
    configure_console_logging(env={}, stream=first)
    configure_console_logging(env={}, stream=second)
    try:
        logging.getLogger("ytm_sync").info("once only")
    finally:
        configure_console_logging(env={"YTM_SYNC_LOG_LEVEL": "off"}, stream=io.StringIO())
    assert first.getvalue() == ""
    assert second.getvalue().count("once only") == 1
    logger = logging.getLogger(LOGGER_NAME)
    assert sum(1 for h in logger.handlers if getattr(h, "_ytm_sync_console_handler", False)) == 1
    assert logger.propagate is False


def test_snapshot_and_restore_put_the_logger_back() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    before_handlers = list(logger.handlers)
    before_level = logger.level
    before_propagate = logger.propagate
    snapshot = snapshot_console_logging()
    stream = io.StringIO()
    configure_console_logging(env={}, stream=stream)
    try:
        logger.info("captured by cli handler")
        assert "captured by cli handler" in stream.getvalue()
    finally:
        restore_console_logging(snapshot)
    assert list(logger.handlers) == before_handlers
    assert logger.level == before_level
    assert logger.propagate == before_propagate


def test_cli_accepts_verbose_and_quiet_before_or_after_subcommand() -> None:
    parser = build_parser()
    default = parser.parse_args(["sync"])
    assert default.verbose is False and default.quiet is False
    before = parser.parse_args(["-v", "sync"])
    assert before.verbose is True and before.quiet is False
    after = parser.parse_args(["sync", "--verbose"])
    assert after.verbose is True
    quiet = parser.parse_args(["inventory", "--quiet"])
    assert quiet.quiet is True and quiet.verbose is False
    combined = parser.parse_args(["control", "-v", "-q"])
    assert combined.verbose is True and combined.quiet is True
    # Other global flags still work on both sides.
    both = parser.parse_args(["--read-only", "-v", "sync", "--root", "/tmp/a"])
    assert both.verbose is True and both.read_only is True and both.roots == ["/tmp/a"]


def test_cli_help_documents_logging_flags() -> None:
    help_text = build_parser().format_help()
    assert "--verbose" in help_text
    assert "--quiet" in help_text
    assert "YTM_SYNC_LOG_LEVEL" in help_text
