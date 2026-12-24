"""RQ3: compare Anthropic minus OpenAI net stance across platforms."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from stance_data import LABS, P2_CODE, SOURCES, about, cap_per_group, load_posts

SEED = 515
DRAWS = 10_000


def lab_arrays(posts, lab):
    rows = about(posts, lab)
    platforms = pd.Categorical(rows["source"], categories=SOURCES).codes
    if (platforms < 0).any():
        raise ValueError("Unexpected platform in snapshot")
    return platforms, rows["value"].to_numpy(), rows["weight"].to_numpy()


def platform_means(platforms, values, weights):
    totals = np.bincount(platforms, weights=weights, minlength=len(SOURCES))
    sums = np.bincount(platforms, weights=weights * values, minlength=len(SOURCES))
    return np.divide(sums, totals, out=np.full(len(SOURCES), np.nan), where=totals > 0)


def permutation_test(posts, rng, draws=DRAWS):
    """Shuffle platform labels separately within each lab, keeping post weights attached."""
    if draws < 1:
        raise ValueError("At least one permutation is required")
    labs = [lab_arrays(posts, lab) for lab in LABS]
    openai, anthropic = (platform_means(*lab) for lab in labs)
    gaps = anthropic - openai
    summary = pd.DataFrame(
        {"source": SOURCES, "openai_net": openai, "anthropic_net": anthropic, "gap": gaps}
    )
    if np.isnan(gaps).any():
        return summary, {"spread": None, "p_value": None, "permutations": 0}

    observed = float(np.ptp(gaps))
    extreme = 0
    for _ in range(draws):
        shuffled_openai, shuffled_anthropic = (
            platform_means(rng.permutation(platforms), values, weights)
            for platforms, values, weights in labs
        )
        extreme += np.ptp(shuffled_anthropic - shuffled_openai) >= observed - 1e-12
    return summary, {
        "spread": observed,
        "p_value": float((extreme + 1) / (draws + 1)),
        "permutations": draws,
    }


def exact_sign_p(favors_openai, favors_anthropic):
    """Two-sided binomial tail with ties excluded."""
    total = favors_openai + favors_anthropic
    if not total:
        return None
    tail = min(favors_openai, favors_anthropic)
    if 2 * tail >= total - 1:
        return 1.0
    term = count = comb(total, tail)
    for k in range(tail, 0, -1):
        term = term * k // (total - k + 1)
        count += term
    return (2 * count) / (1 << total)


def paired_sign_tests(posts):
    values = {"positive": 1, "neutral": 0, "negative": -1}
    paired = posts[posts[list(LABS)].isin(list(values)).all(axis=1)]
    rows = []
    for source in SOURCES:
        platform = paired[paired["source"] == source]
        delta = (platform["anthropic"].map(values).astype("int64")
                 - platform["openai"].map(values).astype("int64"))
        openai = int((delta < 0).sum())
        anthropic = int((delta > 0).sum())
        rows.append({
            "source": source, "favors_openai": openai, "favors_anthropic": anthropic,
            "ties": int((delta == 0).sum()), "p_value": exact_sign_p(openai, anthropic),
        })
    return pd.DataFrame(rows)


def p2_direction_check(validation=P2_CODE / "validation"):
    """Weighted descriptive gaps on the original P2 human-labeled sample."""
    columns = ["item", "source", "weight"]
    key = pd.read_csv(validation / "validation_key.csv", usecols=columns)
    labels = pd.read_csv(validation / "agreed_labels.csv", usecols=["item", *LABS])
    posts = key.merge(labels, on="item", validate="one_to_one")
    if len(posts) != len(key):
        raise ValueError("P2 validation key has unresolved labels")
    openai, anthropic = (platform_means(*lab_arrays(posts, lab)) for lab in LABS)
    return pd.DataFrame({
        "source": SOURCES, "openai_net": openai, "anthropic_net": anthropic,
        "gap": anthropic - openai,
    })


def observed_intervals(posts, rng, draws=DRAWS):
    """Resample author/thread clusters jointly for both labs within each platform."""
    if draws < 1:
        raise ValueError("At least one bootstrap replicate is required")
    rows = []
    for source in SOURCES:
        platform = posts[posts["source"] == source]
        contributions = pd.DataFrame(index=platform.index)
        for lab in LABS:
            relevant = about(platform, lab)
            contributions[f"{lab}_sum"] = relevant["weight"] * relevant["value"]
            contributions[f"{lab}_total"] = relevant["weight"]
        groups = contributions.dropna(how="all").fillna(0).groupby(platform["group"]).sum()
        totals = groups.to_numpy(dtype=float)
        blocks = []
        if len(totals):
            probabilities = np.full(len(totals), 1 / len(totals))
            for start in range(0, draws, 64):
                counts = rng.multinomial(len(totals), probabilities, size=min(64, draws - start))
                osum, on, asum, an = (counts @ totals).T
                valid = (on > 0) & (an > 0)
                blocks.append(asum[valid] / an[valid] - osum[valid] / on[valid])
        gaps = np.concatenate(blocks) if blocks else np.array([])
        low, high = np.quantile(gaps, [0.025, 0.975]) if len(gaps) else (np.nan, np.nan)
        rows.append({"source": source, "observed_ci_low": low, "observed_ci_high": high,
                     "observed_valid_bootstraps": len(gaps)})
    return pd.DataFrame(rows)


def main():
    from rq3_bias import bias_check, read_annotations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--by", choices=("created", "collected"), default="created")
    parser.add_argument("--permutations", type=int, default=DRAWS)
    parser.add_argument("--bootstraps", type=int, default=DRAWS)
    parser.add_argument("--labels", type=Path, help="F.4 key and all three completed sheets")
    args = parser.parse_args()

    annotations = read_annotations(args.labels) if args.labels else None
    posts, first, last = load_posts(args.snapshot, by=args.by)
    capped = cap_per_group(posts, np.random.default_rng(SEED))
    summary, test = permutation_test(capped, np.random.default_rng(SEED), args.permutations)
    intervals = observed_intervals(capped, np.random.default_rng(SEED), args.bootstraps)
    summary = summary.merge(intervals, on="source", validate="one_to_one")
    paired = paired_sign_tests(capped)
    direction = p2_direction_check()
    tables = {"gaps": summary, "paired": paired, "p2_direction": direction}
    if annotations is not None:
        corrected, calibration = bias_check(
            capped, annotations, np.random.default_rng(SEED), args.bootstraps
        )
        tables["bias"] = summary.assign(gap_erasing_bias=summary["gap"]).merge(
            corrected, on="source", validate="one_to_one"
        )
        tables["calibration"] = calibration
    test.update({
        "first_day": str(first.date()), "last_day": str(last.date()), "by": args.by,
        "seed": SEED, "bias_check": annotations is not None,
        "observed_bootstraps": args.bootstraps,
        "bootstraps": args.bootstraps if annotations is not None else 0,
    })
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"rq3_{name}.csv", index=False)
    (args.out / "rq3_test.json").write_text(json.dumps(test, indent=2) + "\n")


if __name__ == "__main__":
    main()
