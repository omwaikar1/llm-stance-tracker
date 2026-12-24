"""Plot Bluesky posts collected per hour, one line per lab.

Reads every posts_*.jsonl (live collection, not backfill_*.jsonl) and bins posts by fetched_at
(the time we collected them), in UTC. Partial first/last hours are dropped so
they don't look like dips.

Usage:
  python plot_bluesky.py                                  # ~/collector_data/bluesky
  python plot_bluesky.py --data ~/bluesky-vm-backup --out plots/
  python plot_bluesky.py --until 2026-10-06T15:45:00Z    # Figure 1 of the report
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

KEYWORDS = ("OpenAI", "Anthropic")  # one line per lab
# search term -> lab it belongs to (terms 3-6 were added on 2026-10-05)
LAB_OF = {"OpenAI": "OpenAI", "ChatGPT": "OpenAI", "Sam Altman": "OpenAI",
          "Anthropic": "Anthropic", "Claude": "Anthropic", "Dario Amodei": "Anthropic"}
COLORS = {"OpenAI": "#2a78d6", "Anthropic": "#eb6834"}  # validated categorical pair
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def hourly_counts(data_dir, until=None):
    counts = {k: Counter() for k in KEYWORDS}
    first = last = expanded = None
    for path in sorted(Path(data_dir).expanduser().glob("posts_*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = datetime.fromisoformat(r["fetched_at"])
                if until and t >= until:
                    continue
                hour = t.replace(minute=0, second=0, microsecond=0)
                counts[LAB_OF[r["keyword"]]][hour] += 1
                if r["keyword"] not in KEYWORDS and (expanded is None or t < expanded):
                    expanded = t
                first = t if first is None or t < first else first
                last = t if last is None or t > last else last
    # keep only complete hours
    start = first.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = last.replace(minute=0, second=0, microsecond=0)
    hours = []
    h = start
    while h < end:
        hours.append(h)
        h += timedelta(hours=1)
    return hours, {k: [counts[k][h] for h in hours] for k in KEYWORDS}, expanded


def plot(hours, series, out_dir, expanded=None):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED})
    fig, ax = plt.subplots(figsize=(3.4, 2.1))  # one ACM sigconf column
    span_h = (hours[-1] - hours[0]).total_seconds() / 3600
    for k in KEYWORDS:
        ax.plot(hours, series[k], color=COLORS[k], linewidth=1.6 if span_h <= 36 else 1.1,
                label=k, solid_capstyle="round")
        # direct label at the end of each line, in text ink (color stays on the mark)
        ax.annotate(k, (hours[-1], series[k][-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    if expanded:
        ax.axvline(expanded, color=INK_MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.annotate("2 \u2192 6 terms", (expanded, 1), xycoords=("data", "axes fraction"),
                    xytext=(3, -2), textcoords="offset points", va="top", fontsize=6.5,
                    color=INK_MUTED)
    ax.set_ylabel("Posts collected per hour")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if span_h <= 36:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    else:
        # about four labelled days across one column, a minor tick on every day
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, round(span_h / 24 / 4))))
        ax.xaxis.set_minor_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(frameon=False, fontsize=7, loc="upper center")
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.subplots_adjust(right=0.84)  # room for the direct labels

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"bluesky_posts_per_hour.{ext}", dpi=300)
    return out


def main():
    parser = argparse.ArgumentParser(description="Plot Bluesky posts per hour.")
    parser.add_argument("--data", default="~/collector_data/bluesky")
    parser.add_argument("--out", default="plots")
    parser.add_argument("--until", default=None, help="ISO UTC cutoff (default: all data)")
    args = parser.parse_args()
    until = datetime.fromisoformat(args.until.replace("Z", "+00:00")) if args.until else None
    hours, series, expanded = hourly_counts(args.data, until)
    out = plot(hours, series, args.out, expanded)
    print(f"{len(hours)} full hours, {sum(map(sum, series.values()))} posts -> {out}/bluesky_posts_per_hour.pdf/.png")


if __name__ == "__main__":
    main()
