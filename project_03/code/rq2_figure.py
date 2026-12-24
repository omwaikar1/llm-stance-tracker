"""Report figure for RQ2: each event's shift in net stance, per platform and lab, with its 95% interval.

Filled markers are the main analysis (merged events); open markers are the larger-spike check.
Reads rq2_shifts.csv written by rq2.py.

  uv run rq2_figure.py results/rq2_shifts.csv ../report/figures/rq2_shifts.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLATFORMS = ("bluesky", "4chan", "youtube")
PLATFORM_NAME = {"bluesky": "Bluesky", "4chan": "4chan /g/", "youtube": "YouTube"}
LAB_NAME = {"openai": "OpenAI", "anthropic": "Anthropic"}
LAB_COLOR = {"openai": "#2a78d6", "anthropic": "#eb6834"}  # as in the Project 2 figures
OFFSET = {("openai", "main"): -0.27, ("openai", "larger_spike"): -0.09,
          ("anthropic", "main"): 0.09, ("anthropic", "larger_spike"): 0.27}
TITLES = ("Oct 26 + Oct 30: Georgia data, S-1, extension hack", "Nov 19 + Nov 20: Anthropic IPO")


def plot(shifts, path):
    main_events = list(dict.fromkeys(shifts.loc[shifts["variant"] == "main", "event"]))
    larger_events = list(dict.fromkeys(shifts.loc[shifts["variant"] == "larger_spike", "event"]))
    fig, axes = plt.subplots(1, len(main_events), figsize=(7.0, 2.3), sharex=True, sharey=True)
    for k, ax in enumerate(axes):
        for variant, event in (("main", main_events[k]), ("larger_spike", larger_events[k])):
            rows = shifts[(shifts["variant"] == variant) & (shifts["event"] == event)]
            for row in rows.itertuples():
                y = PLATFORMS.index(row.platform) + OFFSET[(row.lab, variant)]
                color = LAB_COLOR[row.lab]
                ax.plot([100 * row.shift_lo, 100 * row.shift_hi], [y, y], color=color, lw=1.2)
                ax.plot(100 * row.shift, y, "o", ms=5, color=color,
                        mfc=color if variant == "main" else "white", mew=1.2)
        ax.axvline(0, color="#9ca3af", lw=0.7)
        ax.set_title(TITLES[k] if k < len(TITLES) else main_events[k], fontsize=7.5)
        ax.set_yticks(range(len(PLATFORMS)), [PLATFORM_NAME[p] for p in PLATFORMS], fontsize=7)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Shift in net stance, after - before (points)", fontsize=7)
    handles = [plt.Line2D([], [], color=LAB_COLOR[lab], marker="o", ms=5, mfc=mfc, label=label)
               for lab in LAB_NAME
               for mfc, label in ((LAB_COLOR[lab], f"{LAB_NAME[lab]}, merged event"),
                                  ("white", f"{LAB_NAME[lab]}, larger spike only"))]
    axes[0].invert_yaxis()  # shared y: Bluesky on top in every panel
    fig.legend(handles=handles, frameon=False, fontsize=6.5, ncol=4, loc="lower center")
    fig.tight_layout(pad=0.4, rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("shifts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    plot(pd.read_csv(args.shifts), args.out)


if __name__ == "__main__":
    main()
