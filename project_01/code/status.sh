#!/usr/bin/env bash
# Quick health check for the collectors. Run any time: ./status.sh
DATA_DIR="${COLLECTOR_DATA_DIR:-$HOME/collector_data}"
LOG_DIR="${COLLECTOR_LOG_DIR:-$HOME/collector_logs}"

echo "== Time now (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"

for src_dir in "$DATA_DIR"/*/; do
    [[ -d "$src_dir" ]] || continue
    src="$(basename "$src_dir")"
    echo
    echo "== $src"
    echo "-- last 3 log lines:"
    tail -n 3 "$LOG_DIR/$src.log" 2>/dev/null || echo "   (no log yet)"
    echo "-- records per day:"
    for f in "$src_dir"*.jsonl; do
        [[ -f "$f" ]] && printf '   %-40s %8s records\n' "$(basename "$f")" "$(wc -l < "$f" | tr -d ' ')"
    done
    [[ -f "$src_dir/seen_ids.txt" ]] && echo "-- seen IDs total: $(wc -l < "$src_dir/seen_ids.txt" | tr -d ' ')"
    echo "-- size on disk: $(du -sh "$src_dir" | cut -f1)"
done

echo
echo "== Errors in the last 200 log lines:"
errs="$(cat "$LOG_DIR"/*.log 2>/dev/null | tail -n 200 | grep -E "WARNING|ERROR|FAILED" | tail -n 5)"
echo "${errs:-   none}"

echo
echo "== Disk (shared by the whole team):"
df -h "$HOME" | tail -n 1
