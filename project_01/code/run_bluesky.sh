#!/usr/bin/env bash
# Called by cron every 5 minutes:
#   */5 * * * * $HOME/team-06/project_01/code/run_bluesky.sh
# flock -n skips this run if the previous one is still going (no overlap).
set -euo pipefail

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${COLLECTOR_LOG_DIR:-$HOME/collector_logs}"
mkdir -p "$LOG_DIR"

cd "$CODE_DIR"
exec flock -n "$LOG_DIR/bluesky.lock" \
    "$CODE_DIR/.venv/bin/python" "$CODE_DIR/collect_bluesky.py" "$@" \
    >> "$LOG_DIR/bluesky_cron.out" 2>&1
