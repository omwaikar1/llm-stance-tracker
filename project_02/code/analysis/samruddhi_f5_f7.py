
"""Generate F5 and F7 from the frozen labelled snapshot.

Run from project_02/code:
    python -m analysis.samruddhi_f5_f7 --output-dir ../report/figures
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.load import load_labelled, load_manifest
from config import LAB_NAME, LAB_OF_TERM, SOURCE_NAME, TERM_PATTERNS

SOURCES = ("bluesky", "4chan", "youtube")
LABS = ("openai", "anthropic")
TERMS = LAB_OF_TERM  # term -> lab, same six terms and order as config.TERMS
VALID_LABELS = {"positive", "negative", "neutral", "not_about"}


def matched_terms(value):
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return {str(item).casefold() for item in value}
    if isinstance(value, str):
        return {
            term.casefold()
            for term, pattern in TERM_PATTERNS.items()
            if pattern.search(value)
        }
    return set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../report/figures"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_labelled()
    manifest = load_manifest()

    expected = sum(
        source["labelled"]
        for source in manifest["sources"].values()
    )
    if len(df) != expected:
        raise ValueError(
            f"Snapshot mismatch: {len(df)} rows, expected {expected}"
        )

    for lab in LABS:
        invalid = ~df[lab].isin(VALID_LABELS)
        if invalid.any():
            raise ValueError(
                f"{invalid.sum()} invalid {lab} labels"
            )

    df["weight"] = pd.to_numeric(df["weight"], errors="raise")
    if df["weight"].isna().any() or (df["weight"] <= 0).any():
        raise ValueError("Invalid sampling weights")

    df["matched_set"] = df["matched_terms"].apply(matched_terms)

    days = pd.date_range(
        manifest["first_day"],
        manifest["last_day"],
        freq="D",
    )
    day_strings = days.strftime("%Y-%m-%d")

    # F5: daily weighted number of posts about each lab.
    fig, axes = plt.subplots(3, 1, figsize=(13, 11))

    for ax, source in zip(axes, SOURCES):
        part = df[df["source"] == source]

        for lab in LABS:
            about = part[part[lab] != "not_about"]
            daily = about.groupby("day")["weight"].sum()
            values = daily.reindex(day_strings, fill_value=0)

            # True logarithmic axes cannot display zero.
            # Show positive observations; leave zero days blank.
            plotted = values.replace(0, np.nan)

            ax.plot(
                days,
                plotted,
                marker=".",
                markersize=3,
                linewidth=1.5,
                label=LAB_NAME[lab],
            )

        ax.set_title(SOURCE_NAME[source])
        ax.set_yscale("log")
        ax.set_ylabel("Weighted posts about lab")
        ax.legend()
        ax.grid(alpha=0.2)
        ax.tick_params(axis="x", rotation=45)

    axes[-1].set_xlabel("Collection day (UTC)")
    fig.tight_layout()
    fig.savefig(
        args.output_dir / "F5_lab_attention.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # F7: share of keyword matches labelled not_about.
    results = []
    for source in SOURCES:
        part = df[df["source"] == source]

        for term, lab in TERMS.items():
            mask = part["matched_set"].apply(
                lambda matches, term=term: term.casefold() in matches
            )
            subset = part[mask]
            denominator = subset["weight"].sum()

            if denominator > 0:
                numerator = subset.loc[
                    subset[lab] == "not_about", "weight"
                ].sum()
                percent = 100 * numerator / denominator
            else:
                percent = float("nan")

            results.append({
                "Platform": source,
                "Term": term,
                "Matched posts": len(subset),
                "Weighted matched posts": round(denominator, 2),
                "Not-about (%)": round(percent, 2),
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        args.output_dir.parent / "F7_keyword_precision.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(TERMS))
    width = 0.25

    for i, source in enumerate(SOURCES):
        part = results_df[results_df["Platform"] == source]
        ax.bar(
            x + (i - 1) * width,
            part["Not-about (%)"].to_numpy(),
            width,
            label=SOURCE_NAME[source],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(TERMS), rotation=20, ha="right")
    ax.set_ylabel("Classified not-about (%)")
    ax.set_xlabel("Search term")
    # Fit the axis to the data (the rates are a few percent, not tens).
    top = np.nanmax(results_df["Not-about (%)"].to_numpy(dtype=float))
    ax.set_ylim(0, top * 1.15 if np.isfinite(top) and top > 0 else 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        args.output_dir / "F7_keyword_precision.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("Frozen snapshot:", manifest["built_at"])
    print("Labeled posts:", len(df))
    print("\nF7 results:")
    print(results_df.to_string(index=False))
    print("\nSaved F5 and F7 to:", args.output_dir)


if __name__ == "__main__":
    main()
