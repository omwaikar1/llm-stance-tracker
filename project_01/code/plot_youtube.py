"""Generate a YouTube collection and keyword-mention figure.

Example:
    python project_01/code/plot_youtube.py \
        --data-dir ~/collector_data/youtube \
        --start 2026-09-29 \
        --end 2026-10-05 \
        --output project_01/report/youtube_comments_per_day.png

Counts use the UTC collection timestamp, not the comment publication time.
"""

import argparse
import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PATTERNS = {
    "OpenAI": re.compile(
        r"\b(?:openai|chatgpt|sam\s+altman)\b", re.IGNORECASE
    ),
    "Anthropic": re.compile(
        r"\b(?:anthropic|claude|dario\s+amodei)\b", re.IGNORECASE
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot YouTube comments by UTC collection date."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "collector_data" / "youtube",
        help="Directory containing comments_*.jsonl files.",
    )
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        required=True,
        help="First UTC collection date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        required=True,
        help="Last UTC collection date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("youtube_comments_per_day.png"),
        help="Path for the generated PNG.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.start > args.end:
        raise SystemExit("Error: --start must be on or before --end.")

    files = sorted(args.data_dir.glob("comments_*.jsonl"))
    if not files:
        raise SystemExit(
            f"No comments_*.jsonl files found in {args.data_dir}"
        )

    counts = Counter()
    seen_ids = set()

    for path in files:
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                    fetched = datetime.fromisoformat(
                        row["fetched_at"].replace("Z", "+00:00")
                    )

                    if fetched.tzinfo is None:
                        raise ValueError("fetched_at has no timezone")

                    day = fetched.astimezone(timezone.utc).date()
                    if not args.start <= day <= args.end:
                        continue

                    comment_id = row["comment_id"]
                    if comment_id in seen_ids:
                        continue

                    snippet = row["raw"]["snippet"]["topLevelComment"]["snippet"]
                    text = snippet.get(
                        "textOriginal", snippet.get("textDisplay", "")
                    )

                except (KeyError, TypeError, ValueError) as error:
                    raise SystemExit(
                        f"Error reading {path}, line {line_number}: {error}"
                    ) from error

                seen_ids.add(comment_id)
                counts[(day, "All")] += 1

                for group, pattern in PATTERNS.items():
                    if pattern.search(text):
                        counts[(day, group)] += 1

    days = []
    current = args.start
    while current <= args.end:
        days.append(current)
        current += timedelta(days=1)

    print("Date | All comments | Anthropic | OpenAI")
    for day in days:
        print(
            f"{day} | {counts[(day, 'All')]} | "
            f"{counts[(day, 'Anthropic')]} | "
            f"{counts[(day, 'OpenAI')]}"
        )

    if not seen_ids:
        raise SystemExit("No comments found in the selected date range.")

    x = list(range(len(days)))
    total = [counts[(day, "All")] for day in days]
    anthropic = [counts[(day, "Anthropic")] for day in days]
    openai = [counts[(day, "OpenAI")] for day in days]

    plt.rcParams.update({"font.size": 10})
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(6, 4.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.2]},
    )

    top.bar(x, total, color="#9CA3AF", width=0.8)
    top.set_ylabel("All comments")

    bottom.plot(
        x, anthropic, color="#F06432", marker="o",
        linewidth=2, label="Anthropic"
    )
    bottom.plot(
        x, openai, color="#2878D4", marker="o",
        linewidth=2, label="OpenAI"
    )
    bottom.set_ylabel("Keyword-matching comments")
    bottom.legend(loc="upper left", frameon=False, ncol=2)
    bottom.set_xticks(x)
    bottom.set_xticklabels(
        [day.strftime("%b %d") for day in days],
        rotation=45 if len(days) > 10 else 0,
        ha="right" if len(days) > 10 else "center",
    )
    bottom.set_xlabel("Collection date (UTC)")

    for ax in (top, bottom):
        ax.grid(axis="y", color="#E2E5EA")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {args.output.resolve()}")


if __name__ == "__main__":
    main()
