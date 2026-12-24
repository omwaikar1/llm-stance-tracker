
"""Generate T1 and F2 from the team's frozen labelled snapshot.

Run from project_02/code:
    uv run --python 3.12 python -m analysis.samruddhi_t1_f2 \
        --output-dir ../report
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.load import load_labelled, load_manifest
from config import SOURCE_NAME, TERM_PATTERNS, TERMS

SOURCES = ("bluesky", "4chan", "youtube")


def terms_for(value):
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return {str(v).casefold() for v in value}
    if isinstance(value, str):
        return {
            term.casefold()
            for term, pattern in TERM_PATTERNS.items()
            if pattern.search(value)
        }
    return set()


def percentage(mask, weights):
    denom = weights.sum()
    return 100 * weights[mask].sum() / denom if denom else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("../report")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = load_labelled()
    manifest = load_manifest()

    print("Frozen snapshot:", manifest["built_at"])
    print("Loaded rows:", len(df))
    assert len(df) == sum(
        s["labelled"] for s in manifest["sources"].values()
    ), "Snapshot count mismatch"

    df["matched_set"] = df["matched_terms"].apply(terms_for)
    df["has_term"] = df["matched_set"].apply(bool)
    df["weight"] = pd.to_numeric(df["weight"], errors="raise")
    assert df["weight"].notna().all()
    assert (df["weight"] > 0).all()

    summary = []
    frequencies = {}

    for source in SOURCES:
        part = df[df["source"] == source]
        weights = part["weight"]
        days = part["day"].nunique()

        english = part["lang"].eq("en")
        term_matching = part["has_term"]

        # Count identifiable authors only; 4chan is anonymous.
        authors = (
            part["author"].dropna().astype(str)
            .loc[lambda x: x.str.strip().ne("")]
            .nunique()
            if source != "4chan" else None
        )
        threads = (
            part["thread"].dropna().astype(str)
            .loc[lambda x: x.str.strip().ne("")]
            .nunique()
        )

        cleaned = manifest["sources"][source]["clean"]
        cleaned_en = manifest["sources"][source]["clean_en"]
        summary.append({
            "Platform": source,
            "Cleaned posts": cleaned,
            "Cleaned posts/day": round(cleaned / days, 2),
            "Cleaned English (%)": round(100 * cleaned_en / cleaned, 2),
            "Labelled posts": len(part),
            "Collection days": days,
            "Labelled posts/day": round(len(part) / days, 2),
            "English share (%)": round(percentage(english, weights), 2),
            "Term-matching share (%)": round(
                percentage(term_matching, weights), 2
            ),
            "Distinct authors": authors if authors is not None else "N/A",
            "Distinct threads": threads,
            "Weighted total": round(weights.sum(), 2),
        })

        # F2 denominator: all term-matching posts in this platform.
        matched_weights = weights[term_matching]
        denom = matched_weights.sum()

        frequencies[source] = [
            100 * weights[
                part["matched_set"].apply(
                    lambda matched, term=term: term.casefold() in matched
                )
            ].sum() / denom if denom else float("nan")
            for term in TERMS
        ]

    table = pd.DataFrame(summary)
    table.to_csv(args.output_dir / "T1_dataset_summary.csv", index=False)

    # Generate a LaTeX tabular for \input{t1_table}.
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        (r"Platform & Cleaned & Cleaned/day & English (\%) & Labeled & Labeled/day "
         r"& Term match (\%) \\"),
        r"\midrule",
    ]
    for row in summary:
        lines.append(
            f'{SOURCE_NAME[row["Platform"]]} & '
            f'{row["Cleaned posts"]:,} & '
            f'{row["Cleaned posts/day"]:,.0f} & '
            f'{row["Cleaned English (%)"]:.1f} & '
            f'{row["Labelled posts"]:,} & '
            f'{row["Labelled posts/day"]:,.0f} & '
            f'{row["Term-matching share (%)"]:.1f} '
            + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (args.output_dir / "t1_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    x = np.arange(len(TERMS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, source in enumerate(SOURCES):
        ax.bar(
            x + (i - 1) * width,
            frequencies[source],
            width,
            label=SOURCE_NAME[source],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(TERMS), rotation=20, ha="right")
    ax.set_ylabel("Share of term-matching posts (%)")
    ax.set_xlabel("Search term")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "F2_term_frequency.png", dpi=200)
    plt.close(fig)

    print("\nT1:")
    print(table.to_string(index=False))
    print("\nF2 (% of weighted term-matching posts):")
    print(pd.DataFrame(frequencies, index=TERMS).round(2))
    print("\nSaved T1 CSV, t1_table.tex and F2 figure.")


if __name__ == "__main__":
    main()
