#!/usr/bin/env bash
# Host-side cron helper. Both jobs use the same Compose file and the same
# ytm-sync service; only the subcommand differs:
#
#   ./forcron.sh sync      # downloader / maintenance pass
#   ./forcron.sh control   # Navidrome spoticheck/del job
#
# Arguments after the job name are forwarded to ytm-sync unchanged, e.g.:
#   ./forcron.sh sync -v                 # debug-level console logging
#   ./forcron.sh control --quiet         # warnings/errors + summaries only
#   ./forcron.sh sync --read-only        # dry-run plan, no writes
#   ./forcron.sh sync --root /music      # override OUTPUT_DIRS for this run
#
# Override the Compose file location with YTM_SYNC_COMPOSE_FILE if the config
# directory differs from the host path below.
set -euo pipefail

COMMAND="${1:-sync}"
if [ "$#" -gt 0 ]; then
  shift
fi
case "$COMMAND" in
  sync|control) ;;
  *)
    echo "usage: $0 [sync|control] [ytm-sync options...]" >&2
    exit 2
    ;;
esac

COMPOSE_FILE="${YTM_SYNC_COMPOSE_FILE:-/home/debian/mele_config/containers/custom-ytm-sync/docker-compose.yml}"
# Compose bind-mounts ./state (next to the compose file) as the host-local
# working state directory.  Ensure it exists and is writable by the worker UID.
COMPOSE_DIR="$(cd "$(dirname "$COMPOSE_FILE")" && pwd -P)"
STATE_HOST_DIR="${YTM_SYNC_HOST_STATE_DIR:-$COMPOSE_DIR/state}"
sudo mkdir -p "$STATE_HOST_DIR"
sudo chown 1000:1000 "$STATE_HOST_DIR"
sudo docker compose -f "$COMPOSE_FILE" run --rm ytm-sync "$COMMAND" "$@"
