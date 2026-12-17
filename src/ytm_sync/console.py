"""Console logging configuration for the CLI.

The default console level is ``info``: operational milestones (root start,
source refresh, planning, per-track pipeline stages, ReplayGain batches,
quarantine/mirror actions) are printed in real time.  ``-v/--verbose`` switches
to ``debug`` for finer details; ``-q/--quiet`` limits the console to warnings
and errors.  ``YTM_SYNC_LOG_LEVEL`` (env/``.env``) can set the default level
for cron/Docker deployments: ``debug``, ``info`` (default), ``warning``
(``quiet``), ``error``, or ``off``.

The CLI sends run-command logs to stdout alongside the final summaries
(fatal errors still go to stderr).  ``inventory`` logs to stderr so its text or
``--json`` report on stdout is never contaminated.

Only the CLI configures handlers; library/service calls without the CLI stay
silent for info/debug and keep the standard Python logging behaviour for
warnings.  Log lines are single-line timestamped ``YYYY-MM-DD HH:MM:SS LEVEL
message`` records.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Mapping, TextIO

from .errors import ConfigError

LOGGER_NAME = "ytm_sync"
CONSOLE_LOGGER_NAME = "ytm_sync.console"
DEFAULT_LOG_LEVEL = "info"

_LEVELS: dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "off": logging.CRITICAL + 10,
}
_ALIASES = {
    "warn": "warning",
    "quiet": "warning",
    "verbose": "debug",
    "none": "off",
    "silent": "off",
    "disabled": "off",
}

_HANDLER_MARKER = "_ytm_sync_console_handler"


@dataclass
class ConsoleLoggingState:
    """Snapshot of the ``ytm_sync`` logger before a CLI run configured it."""

    handlers: list[logging.Handler]
    level: int
    propagate: bool


def resolve_console_level(
    *,
    verbose: bool = False,
    quiet: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve the console log level from flags/env (flags take precedence)."""

    if verbose and quiet:
        raise ConfigError("--verbose and --quiet cannot be combined")
    source = os.environ if env is None else env
    raw = source.get("YTM_SYNC_LOG_LEVEL")
    env_level = _LEVELS[DEFAULT_LOG_LEVEL]
    if raw is not None and raw.strip():
        value = raw.strip().lower()
        value = _ALIASES.get(value, value)
        if value not in _LEVELS:
            allowed = ", ".join(("debug", "info", "warning", "error", "off"))
            raise ConfigError(
                f"YTM_SYNC_LOG_LEVEL must be one of: {allowed}; got {raw!r}"
            )
        env_level = _LEVELS[value]
    # A bad env value is always a configuration error, even when a CLI flag
    # supplies the level for this run; a valid env value is simply overridden.
    if verbose:
        return logging.DEBUG
    if quiet:
        return logging.WARNING
    return env_level


def configure_console_logging(
    *,
    verbose: bool = False,
    quiet: bool = False,
    env: Mapping[str, str] | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Install one console handler on the ``ytm_sync`` logger hierarchy.

    Safe to call repeatedly in the same process (in-process CLI tests): older
    CLI console handlers are replaced, never duplicated.
    """

    level = resolve_console_level(verbose=verbose, quiet=quiet, env=env)
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
    target = stream if stream is not None else sys.stderr
    handler = logging.StreamHandler(target)
    setattr(handler, _HANDLER_MARKER, True)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    # Keep ytm-sync logs out of any root handler (pytest, embedding apps) when
    # the CLI has explicitly installed its console handler.
    logger.propagate = False
    return logger


def snapshot_console_logging() -> ConsoleLoggingState:
    """Capture the current logger configuration so a CLI run can restore it."""

    logger = logging.getLogger(LOGGER_NAME)
    return ConsoleLoggingState(
        handlers=list(logger.handlers),
        level=logger.level,
        propagate=logger.propagate,
    )


def restore_console_logging(state: ConsoleLoggingState) -> None:
    """Restore a snapshot (used when ``cli.main`` is called in-process)."""

    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
    logger.handlers[:] = state.handlers
    logger.setLevel(state.level)
    logger.propagate = state.propagate


def console_progress(message: str) -> None:
    """Progress callback for services: log at INFO to the console logger."""

    logging.getLogger(CONSOLE_LOGGER_NAME).info("%s", message)


def log_level_name(level: int) -> str:
    for name, value in _LEVELS.items():
        if value == level:
            return name
    return str(level)


__all__ = [
    "CONSOLE_LOGGER_NAME",
    "DEFAULT_LOG_LEVEL",
    "LOGGER_NAME",
    "configure_console_logging",
    "console_progress",
    "log_level_name",
    "restore_console_logging",
    "resolve_console_level",
    "snapshot_console_logging",
]
