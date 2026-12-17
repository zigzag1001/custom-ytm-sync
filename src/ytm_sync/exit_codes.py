"""Process exit codes.

These are intentionally distinct from argparse's usage exit code (2) so cron
monitoring can tell a partial track failure from a maintenance failure and
from a fatal configuration problem.
"""

from __future__ import annotations

EXIT_OK = 0
EXIT_PARTIAL_FAILURE = 10
EXIT_MAINTENANCE_FAILURE = 11
EXIT_CONFIG_ERROR = 12
EXIT_ROOT_FAILURE = 13
EXIT_CONTROL_FAILURE = 14
EXIT_READ_ONLY_REFUSED = 15

EXIT_DESCRIPTIONS: dict[int, str] = {
    EXIT_OK: "success",
    EXIT_PARTIAL_FAILURE: "one or more tracks or sources could not be processed",
    EXIT_MAINTENANCE_FAILURE: "ReplayGain, integrity or playlist maintenance failed",
    EXIT_CONFIG_ERROR: "invalid or incomplete configuration",
    EXIT_ROOT_FAILURE: "one or more library roots could not be processed",
    EXIT_CONTROL_FAILURE: "Navidrome control work failed",
    EXIT_READ_ONLY_REFUSED: "command requires write access but read-only mode is active",
}


def describe_exit_code(code: int) -> str:
    return EXIT_DESCRIPTIONS.get(code, f"unknown exit code {code}")
