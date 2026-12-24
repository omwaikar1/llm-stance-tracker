#!/usr/bin/env bash
# Daily pipeline, run by cron every 3 hours (plan step 2.9):
#   transform -> select -> classify, for every finished UTC day not done yet,
#   then rebuild the live snapshot the P3 tool reads.
#   30 */3 * * * $HOME/team-06/project_02/code/run_daily.sh >> $HOME/p2_data/logs/daily_cron.out 2>&1
# Each day is ready soon after midnight UTC; the later runs only retry batches
# that failed (e.g. the provider was overloaded) and cost nothing otherwise.
# Each stage skips days it has already done, so a missed night is caught up
# by the next one. flock skips this run if the previous one is still going.
#
# Sources come from P2_SOURCES (default: all three). classify.py labels the
# days from DAILY_START (config.py) to yesterday; earlier days are the backlog.
set -uo pipefail

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${P2_DATA_DIR:-$HOME/p2_data}/logs"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
mkdir -p "$LOG_DIR"

exec 9>"$LOG_DIR/daily.lock"
flock -n 9 || exit 0

run() { "$UV" run --quiet --project "$CODE_DIR" python "$CODE_DIR/$1" "${@:2}"; }

status=0
for source in ${P2_SOURCES:-bluesky 4chan youtube}; do
    run transform.py --source "$source" \
        && run select_posts.py --source "$source" \
        && run classify.py --source "$source" \
        || status=1  # one source failing must not stop the others
done

# P3 tool: rebuild ~/p2_data/snapshot_live up to the newest fully labelled day.
# Runs even if a source failed above: it only uses days that are complete, and a
# failed build leaves the previous live snapshot in place.
run snapshot.py --live > /dev/null || status=1
exit "$status"
