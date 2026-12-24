#!/usr/bin/env bash
# Called by cron every 10 minutes:
#   */10 * * * * $HOME/team-06/project_01/code/run_4chan.sh
# flock -n skips this run if the previous one is still going (no overlap).
set -euo pipefail

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${COLLECTOR_LOG_DIR:-$HOME/collector_logs}"
mkdir -p "$LOG_DIR"

cd "$CODE_DIR"
exec flock -n "$LOG_DIR/4chan.lock" \
    "$CODE_DIR/.venv/bin/python" "$CODE_DIR/collect_4chan.py" \
    >> "$LOG_DIR/4chan_cron.out" 2>&1
