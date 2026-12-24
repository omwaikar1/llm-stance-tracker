#!/usr/bin/env bash
set -euo pipefail

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${COLLECTOR_LOG_DIR:-$HOME/collector_logs}"
mkdir -p "$LOG_DIR"

cd "$CODE_DIR"
exec flock -n "$LOG_DIR/youtube.lock" \
    "$HOME/.local/bin/uv" run --no-project \
    --with requests --with python-dotenv -- \
    python3 "$CODE_DIR/collect_youtube.py" "$@" \
    >> "$LOG_DIR/youtube_cron.out" 2>&1
