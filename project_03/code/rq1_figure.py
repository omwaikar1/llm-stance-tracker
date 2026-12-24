"""Draw the RQ1 stance shares per platform and lab from results/rq1_results.csv."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLATFORMS = ("bluesky", "4chan", "youtube")
COLORS = {"positive": "#2a9d8f", "neutral": "#bdbdbd", "negative": "#c8553d"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rq1_results.csv")
    ap.add_argument("--out", default="../report/figures/rq1_shares.png")
    args = ap.parse_args(argv)
    df = pd.read_csv(args.results)
    df = df[(df["variant"] == "main") & (df["kind"] == "share")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7), sharey=True)
    for ax, lab in zip(axes, ("openai", "anthropic")):
        rows = df[df["lab"] == lab].set_index("group").loc[list(PLATFORMS)]
        left = pd.Series(0.0, index=rows.index)
        for stance in ("negative", "neutral", "positive"):
            share = rows[f"share_{stance}"]
            ax.barh(rows.index, share, left=left, color=COLORS[stance], label=stance)
            left += share
        ax.set_title({"openai": "OpenAI", "anthropic": "Anthropic"}[lab], fontsize=8)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=7)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.supxlabel("Share of posts about the lab", fontsize=7, y=0.12)
    fig.legend(handles, labels, fontsize=6, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
