#!/usr/bin/env bash
# Host-side cron helper. Both jobs use the same Compose file and the same
# ytm-sync service; only the subcommand differs:
#
#   ./forcron.sh sync      # downloader / maintenance pass
#   ./forcron.sh control   # Navidrome spoticheck/del job
#
# Override the Compose file location with YTM_SYNC_COMPOSE_FILE if the config
# directory differs from the host path below.
set -euo pipefail

COMMAND="${1:-sync}"
case "$COMMAND" in
  sync|control) ;;
  *)
    echo "usage: $0 [sync|control]" >&2
    exit 2
    ;;
esac

COMPOSE_FILE="${YTM_SYNC_COMPOSE_FILE:-/home/debian/mele_config/containers/custom-ytm-sync/docker-compose.yml}"
sudo docker compose -f "$COMPOSE_FILE" run --rm ytm-sync "$COMMAND"
