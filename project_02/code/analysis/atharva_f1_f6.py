"""F1 posts collected per day and F6 activity concentration (report figures).

Reads the clean files written by transform.py (one JSONL per source per UTC
collection day) and needs no classifier labels.

- F1: x = collection day, y = posts stored that day (log scale), one line per source.
  F1 shows every collected day up to the snapshot's last day (so 4chan's first days and
  its archive dump are in it); use --f1-first to start later.
- F6: x = share of accounts (4chan: threads) ranked from most to least active,
  y = cumulative share of posts, one curve per source. Accounts are Bluesky DIDs
  and YouTube display names; 4chan /g/ is anonymous, so its unit is the thread.

Writes, next to the PNGs, the numbers behind them (F1_posts_per_day.csv,
F6_concentration_summary.csv) so the Results text can quote them.

  uv run analysis/atharva_f1_f6.py                      # ~/p2_data/clean -> ../report/figures
  uv run analysis/atharva_f1_f6.py --clean-dir DIR --output-dir DIR
"""

import argparse
import csv
import json
import os
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

SOURCES = ("bluesky", "4chan", "youtube")
LABEL = {"bluesky": "Bluesky", "4chan": "4chan /g/", "youtube": "YouTube"}
COLOR = {"bluesky": "#2a78d6", "4chan": "#eb6834", "youtube": "#2f9e6b"}
MARKER = {"bluesky": "o", "4chan": "s", "youtube": "^"}
HERE = Path(__file__).resolve().parent
DEFAULT_CLEAN = Path(os.environ.get("P2_DATA_DIR", Path.home() / "p2_data")) / "clean"
DEFAULT_OUT = HERE.parent.parent / "report" / "figures"
FIRST_DAY, LAST_DAY = "2026-09-28", "2026-11-10"  # the frozen snapshot's window (snapshot.py)


def unit_of(source, row):
    """The 'account' F6 counts for a post: the thread on 4chan, else the author."""
    return row.get("thread") if source == "4chan" else row.get("author")


def scan(clean_dir, first=None, last=None):
    """One pass over the clean files: posts per day and posts per account, per source.

    Only days from first to last (YYYY-MM-DD, inclusive) are read, so the figures cover the
    same window as the frozen snapshot (and leave out the 4chan archive dump before it)."""
    per_day = {s: {} for s in SOURCES}
    per_unit = {s: Counter() for s in SOURCES}
    for source in SOURCES:
        for path in sorted((Path(clean_dir) / source).glob("*.jsonl")):
            if (first and path.stem < first) or (last and path.stem > last):
                continue
            n = 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    n += 1
                    unit = unit_of(source, row)
                    if unit:  # posts without an author (e.g. deleted) count for F1 only
                        per_unit[source][unit] += 1
            per_day[source][path.stem] = n
    return per_day, per_unit


def concentration_curve(counts):
    """(x, y): x = share of accounts from the most active, y = their cumulative share of posts."""
    ranked = np.sort(np.fromiter(counts.values(), dtype=float))[::-1]
    if ranked.size == 0:
        return np.array([0.0]), np.array([0.0])
    x = np.concatenate([[0.0], np.arange(1, ranked.size + 1) / ranked.size])
    y = np.concatenate([[0.0], np.cumsum(ranked) / ranked.sum()])
    return x, y


def share_of_top(counts, fraction=None, k=None):
    """Share of posts from the top `fraction` of accounts, or the top `k` accounts."""
    ranked = sorted(counts.values(), reverse=True)
    if not ranked:
        return float("nan")
    k = k if k is not None else max(1, round(fraction * len(ranked)))
    return sum(ranked[:k]) / sum(ranked)


def summarize(per_day, per_unit):
    rows = []
    for source in SOURCES:
        counts = per_unit[source]
        rows.append({
            "source": source,
            "unit": "thread" if source == "4chan" else "author",
            "posts_with_unit": sum(counts.values()),
            "units": len(counts),
            "days": len(per_day[source]),
            "mean_posts_per_day": (sum(per_day[source].values()) / len(per_day[source])
                                   if per_day[source] else float("nan")),
            "top10_units_share": share_of_top(counts, k=10),
            "top1pct_units_share": share_of_top(counts, fraction=0.01),
            "top10pct_units_share": share_of_top(counts, fraction=0.10),
        })
    return rows


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def style(ax):
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_f1(per_day, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for source in SOURCES:
        days = sorted(per_day[source])
        if not days:
            continue
        ax.plot([date.fromisoformat(d) for d in days], [per_day[source][d] for d in days],
                color=COLOR[source], marker=MARKER[source], ms=2.5, lw=1.2, label=LABEL[source])
    ax.set_yscale("log")
    ax.set_ylabel("Posts stored per day")
    ax.set_xlabel("Collection day (UTC)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_f6(per_unit, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=0.8, label="Equal activity")
    for source in SOURCES:
        if not per_unit[source]:
            continue
        x, y = concentration_curve(per_unit[source])
        unit = "threads" if source == "4chan" else "accounts"
        ax.plot(x, y, color=COLOR[source], lw=1.4,
                label=f"{LABEL[source]} ({len(per_unit[source]):,} {unit})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of accounts or threads, most active first", fontsize=7.5)
    ax.set_ylabel("Cumulative share of posts")
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    style(ax)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--first", default=FIRST_DAY, help="first UTC day (default: snapshot)")
    parser.add_argument("--last", default=LAST_DAY, help="last UTC day (default: snapshot)")
    parser.add_argument("--f1-first", default=None,
                        help="first UTC day in F1 (default: the first collected day)")
    args = parser.parse_args()

    per_day, per_unit = scan(args.clean_dir, args.first, args.last)  # F6 + summary
    f1_per_day, _ = scan(args.clean_dir, args.f1_first, args.last)  # F1: all collected days
    if not any(per_day.values()):
        raise SystemExit(f"No clean files under {args.clean_dir}: run transform.py first")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    days = sorted({d for s in SOURCES for d in f1_per_day[s]})
    write_csv(args.output_dir / "F1_posts_per_day.csv",
              [{"day": d, **{s: f1_per_day[s].get(d, "") for s in SOURCES}} for d in days],
              ["day", *SOURCES])
    summary = summarize(per_day, per_unit)
    write_csv(args.output_dir / "F6_concentration_summary.csv", summary, list(summary[0]))
    plot_f1(f1_per_day, args.output_dir / "F1_posts_per_day.png")
    plot_f6(per_unit, args.output_dir / "F6_activity_concentration.png")

    for row in summary:
        print(row)
    print("Saved F1 and F6 to:", args.output_dir)


if __name__ == "__main__":
    main()
