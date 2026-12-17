"""Command-line entry points.

Commands:
    ytm-sync sync             scheduled downloader / maintenance pass
    ytm-sync control          Navidrome spoticheck/del control job
    ytm-sync inventory        always read-only local audit / migration preview
    ytm-sync requeue ID...    explicit clear of tombstone/unavailable/failure

Global flags (accepted before or after the subcommand):
    --read-only               disable ALL file creation/modification/deletion
    --root DIR                override OUTPUT_DIRS (repeatable)
    -v / --verbose            debug-level console logging
    -q / --quiet              only warnings/errors and final summaries
                              (YTM_SYNC_LOG_LEVEL sets the default: info)
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import __version__
from .config import Settings, load_dotenv_file, parse_settings
from .errors import ConfigError, ReadOnlyViolation
from .exit_codes import (
    EXIT_CONFIG_ERROR,
    EXIT_OK,
    EXIT_READ_ONLY_REFUSED,
    EXIT_ROOT_FAILURE,
    describe_exit_code,
)


class _Parser(argparse.ArgumentParser):
    """ArgumentParser whose usage errors use our fatal-config exit code."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(EXIT_CONFIG_ERROR, f"{self.prog}: error: {message}\n")


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    # Defaults are SUPPRESS on subparsers so a flag given before the
    # subcommand is not overwritten by a subparser default.
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=argparse.SUPPRESS,
        help="disable all file creation/modification/deletion (also YTM_SYNC_READ_ONLY=1)",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=argparse.SUPPRESS,
        metavar="DIR",
        help="library root override (repeatable; replaces OUTPUT_DIRS)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="debug-level console logging (overrides YTM_SYNC_LOG_LEVEL)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=argparse.SUPPRESS,
        help="only warnings/errors and final summaries on the console",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="ytm-sync",
        description="Reliable YouTube Music -> self-hosted library synchronizer.",
    )
    parser.add_argument("--version", action="version", version=f"ytm-sync {__version__}")
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=False,
        help="disable all file creation/modification/deletion (also YTM_SYNC_READ_ONLY=1)",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=None,
        metavar="DIR",
        help="library root override (repeatable; replaces OUTPUT_DIRS)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="debug-level console logging (overrides YTM_SYNC_LOG_LEVEL)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="only warnings/errors and final summaries on the console",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    p_sync = sub.add_parser("sync", help="run a downloader / maintenance pass for every root")
    _add_common_options(p_sync)
    replaygain_override = p_sync.add_mutually_exclusive_group()
    replaygain_override.add_argument(
        "--full-replaygain",
        action="store_true",
        default=False,
        help="override the ReplayGain mode for this pass with a full-root rsgain easy sweep "
        "(equivalent to YTM_SYNC_REPLAYGAIN_MODE=full)",
    )
    replaygain_override.add_argument(
        "--force-replaygain",
        action="store_true",
        default=False,
        help="override the ReplayGain mode for this pass with a full-root rsgain easy sweep "
        "WITHOUT -S, force-recomputing and rewriting existing ReplayGain tags "
        "(equivalent to YTM_SYNC_REPLAYGAIN_MODE=full-force)",
    )

    p_control = sub.add_parser("control", help="run the Navidrome control job")
    _add_common_options(p_control)
    p_control.add_argument(
        "--forcesync",
        action="store_true",
        default=False,
        help="run the downloader immediately (coalesces with a spoticheck trigger)",
    )

    p_inventory = sub.add_parser(
        "inventory",
        aliases=["audit"],
        help="always read-only inventory / old-vs-new planner comparison",
    )
    _add_common_options(p_inventory)
    p_inventory.add_argument("--json", action="store_true", default=False, help="emit JSON")

    p_requeue = sub.add_parser(
        "requeue",
        help="explicitly clear tombstone/unavailable/legacy/failure state for video ids",
    )
    _add_common_options(p_requeue)
    p_requeue.add_argument("video_ids", nargs="+", metavar="VIDEO_ID")

    return parser


def _configure_streams() -> None:
    # Windows consoles often default to cp1252; track metadata is Unicode.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_error(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)


def _banner_read_only(stream: Any = None) -> None:
    target = stream if stream is not None else sys.stdout
    print(
        "READ-ONLY MODE: no files will be created, modified or deleted "
        "(state is an in-memory preview; no external mutations are sent).",
        file=target,
        flush=True,
    )


def _configure_console_logging(args: argparse.Namespace, *, stream: Any) -> None:
    from .console import configure_console_logging

    configure_console_logging(
        verbose=bool(getattr(args, "verbose", False)),
        quiet=bool(getattr(args, "quiet", False)),
        stream=stream,
    )


def _settings_from_args(args: argparse.Namespace) -> Settings:
    load_dotenv_file()
    read_only_override = bool(getattr(args, "read_only", False))
    return parse_settings(
        root_overrides=getattr(args, "roots", None),
        read_only_override=read_only_override,
    )


def _cmd_sync(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    _configure_console_logging(args, stream=sys.stdout)
    replaygain_override = ""
    if bool(getattr(args, "full_replaygain", False)):
        replaygain_override = "full"
    elif bool(getattr(args, "force_replaygain", False)):
        replaygain_override = "full-force"
    if replaygain_override:
        from dataclasses import replace as _replace

        settings = _replace(
            settings,
            tools=_replace(settings.tools, replaygain_mode=replaygain_override),
        )
    from .adapters.fs import ReadOnlyAuditGuard
    from .console import console_progress
    from .services.reporting import render_root_summary
    from .services.sync import run_sync

    if settings.read_only:
        _banner_read_only()
    guard = ReadOnlyAuditGuard() if settings.read_only else None
    try:
        result = run_sync(
            settings,
            progress=console_progress,
        )
    finally:
        if guard is not None:
            guard.deactivate()
    for root_result in result.roots:
        print(render_root_summary(root_result))
    print(
        f"Done. exit={result.exit_code} ({describe_exit_code(result.exit_code)})"
        + (" [read-only]" if settings.read_only else "")
    )
    return result.exit_code


def _cmd_control(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    _configure_console_logging(args, stream=sys.stdout)
    settings.navidrome.require_ready()
    from .adapters.fs import ReadOnlyAuditGuard
    from .console import console_progress
    from .services.controls import render_control_summary, run_control

    if settings.read_only:
        _banner_read_only()
    guard = ReadOnlyAuditGuard() if settings.read_only else None
    try:
        result = run_control(
            settings,
            force_sync=bool(getattr(args, "forcesync", False)),
            progress=console_progress,
        )
    finally:
        if guard is not None:
            guard.deactivate()
    print(render_control_summary(result))
    print(
        f"Done. exit={result.exit_code} ({describe_exit_code(result.exit_code)})"
        + (" [read-only]" if settings.read_only else "")
    )
    return result.exit_code


def _cmd_inventory(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    # Inventory's report owns stdout (text or --json); its logs go to stderr.
    _configure_console_logging(args, stream=sys.stderr)
    from .adapters.fs import ReadOnlyAuditGuard
    from .services.inventory import (
        build_inventory,
        inventory_to_dict,
        render_inventory_text,
    )

    # inventory is ALWAYS read-only, independent of YTM_SYNC_READ_ONLY.
    with ReadOnlyAuditGuard():
        report = build_inventory(settings)
        if bool(getattr(args, "json", False)):
            text = json.dumps(inventory_to_dict(report), ensure_ascii=False, indent=2, sort_keys=True)
        else:
            text = render_inventory_text(report)
    print(text)
    return EXIT_OK if getattr(report, "ok", True) else EXIT_ROOT_FAILURE


def _cmd_requeue(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    _configure_console_logging(args, stream=sys.stdout)
    from .adapters.fs import ReadOnlyAuditGuard
    from .services.requeue import render_requeue_summary, run_requeue

    guard = ReadOnlyAuditGuard() if settings.read_only else None
    try:
        result = run_requeue(settings, list(args.video_ids))
    finally:
        if guard is not None:
            guard.deactivate()
    print(render_requeue_summary(result))
    print(
        f"Done. exit={result.exit_code} ({describe_exit_code(result.exit_code)})"
        + (" [read-only]" if settings.read_only else "")
    )
    return result.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    _configure_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = args.command
    from .console import restore_console_logging, snapshot_console_logging

    previous_logging = snapshot_console_logging()
    try:
        if command == "sync":
            return _cmd_sync(args)
        if command == "control":
            return _cmd_control(args)
        if command in {"inventory", "audit"}:
            return _cmd_inventory(args)
        if command == "requeue":
            return _cmd_requeue(args)
        parser.error(f"unknown command: {command!r}")
        return EXIT_CONFIG_ERROR
    except ConfigError as exc:
        _print_error(str(exc))
        return EXIT_CONFIG_ERROR
    except ReadOnlyViolation as exc:
        _print_error(
            "read-only safety guard blocked a filesystem mutation attempt: "
            f"{exc}. This is a bug in a write path or a third-party adapter; "
            "no file was changed by the blocked operation."
        )
        return EXIT_READ_ONLY_REFUSED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        _print_error(f"unexpected fatal error: {type(exc).__name__}: {exc}")
        return EXIT_CONFIG_ERROR
    finally:
        # In-process callers/tests get their logger configuration back; a
        # normal CLI process exits immediately after the logs were flushed.
        restore_console_logging(previous_logging)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
