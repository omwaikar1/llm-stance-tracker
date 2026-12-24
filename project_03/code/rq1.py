"""RQ1: does the stance mix toward each lab differ across Bluesky, 4chan and YouTube?

Follows proposal section 2 (RQ1): for each lab, take labelled posts about it, build a
platform x stance (positive, negative, neutral) table, run a chi-square test of
independence, report Cramer's V, and repeat on term-matched 4chan posts alone.

Weighting decision
------------------
4chan random-stratum posts carry weights ~5-9 (Project 2), so weighted shares are right
for describing the platform. But a chi-square on raw weighted counts treats a post of
weight 9 as nine independent posts, inflating N and the statistic, so p-values come out
absurdly small. The main test therefore uses *Kish-rescaled* weights: each platform's
weights are multiplied by n_eff / sum(w), with n_eff = (sum w)^2 / sum(w^2). Stance
shares equal the weighted shares, but the table's total equals the effective sample
size, which accounts for the variance the weights add (a design-effect correction).
Variants: `matched_4chan` (4chan term-matched stratum only, weight 1, raw counts),
`raw_unweighted` (every post counts once), `capped` (main weighting, after capping
posts per author, or per thread when there is no author).
Remaining caveat: posts in a thread/author are not independent, which the cap probes.

    uv run python rq1.py [snapshot_dir]    # default: env P3_SNAPSHOT_DIR
"""

import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

PLATFORMS = ["bluesky", "4chan", "youtube"]
STANCES = ["positive", "negative", "neutral"]
LABS = ["openai", "anthropic"]
DEFAULT_CAP = 10
RESULTS_PATH = Path(__file__).parent / "results" / "rq1_results.csv"


def load_snapshot(snapshot_dir):
    frames = [
        pd.read_json(Path(snapshot_dir) / f"{s}.jsonl", lines=True, dtype=False)
        for s in PLATFORMS
    ]
    return pd.concat(frames, ignore_index=True)


def apply_cap(df, max_per_group, seed=0):
    """Keep at most max_per_group posts per author (per thread when author is missing).

    Groups are per platform. Random but reproducible given the seed.
    """
    key = df["source"].astype(str) + "|" + df["author"].where(
        df["author"].notna(), "thread:" + df["thread"].astype(str)
    ).astype(str)
    shuffled = df.sample(frac=1, random_state=seed)
    keep = shuffled.groupby(key.loc[shuffled.index], sort=False).head(max_per_group)
    return keep.loc[df.index.intersection(keep.index)]


def stance_counts(df, lab, weighting="kish"):
    """Platform x stance table for one lab, excluding not_about.

    weighting: 'raw' (each post 1), 'weighted' (sum of weights), or 'kish'
    (weights rescaled per platform so the row total is the effective sample size).
    """
    d = df[df[lab].isin(STANCES)]
    if weighting == "raw":
        w = pd.Series(1.0, index=d.index)
    else:
        w = d["weight"].astype(float)
    t = (
        pd.DataFrame({"source": d["source"], "stance": d[lab], "w": w})
        .pivot_table(index="source", columns="stance", values="w", aggfunc="sum", fill_value=0.0)
        .reindex(columns=STANCES, fill_value=0.0)
    )
    t = t.reindex([p for p in PLATFORMS if p in t.index])
    if weighting == "kish":
        s1 = w.groupby(d["source"]).sum()
        s2 = (w**2).groupby(d["source"]).sum()
        factor = (s1 / s2).reindex(t.index)  # n_eff / sum(w) = sum(w) / sum(w^2)
        t = t.mul(factor, axis=0)
    t.index.name = None
    t.columns.name = None
    return t


def chi2_test(counts):
    """Chi-square test of independence plus Cramer's V. Empty rows/columns are dropped."""
    c = counts.loc[counts.sum(axis=1) > 0, counts.sum(axis=0) > 0]
    nan = {"chi2": np.nan, "dof": 0, "p": np.nan, "cramers_v": np.nan, "n": float(c.values.sum())}
    if c.shape[0] < 2 or c.shape[1] < 2:
        return nan
    chi2, p, dof, _ = chi2_contingency(c.values, correction=False)
    n = c.values.sum()
    v = np.sqrt(chi2 / (n * (min(c.shape) - 1)))
    return {"chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": float(v),
            "n": float(n)}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def pairwise_tests(counts):
    """Chi-square for each pair of platforms, with Holm-adjusted p-values."""
    rows = []
    for a, b in combinations([p for p in PLATFORMS if p in counts.index], 2):
        r = chi2_test(counts.loc[[a, b]])
        rows.append({"pair": f"{a} vs {b}", **r})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].fillna(1.0))
    return out


def _variant_frames(df, seed, cap):
    matched = df[(df["source"] == "4chan") & (df["stratum"] == "matched")]
    return {
        "main": (df, "kish"),
        "matched_4chan": (pd.concat([df[df["source"] != "4chan"], matched]), "raw"),
        "raw_unweighted": (df, "raw"),
        "capped": (apply_cap(df, cap, seed=seed), "kish"),
    }


def run_rq1(df, seed=0, cap=DEFAULT_CAP):
    """All labs x variants: omnibus test, pairwise tests and platform shares, as long rows."""
    out = []
    for variant, (frame, weighting) in _variant_frames(df, seed, cap).items():
        for lab in LABS:
            counts = stance_counts(frame, lab, weighting)
            out.append({"lab": lab, "variant": variant, "kind": "omnibus",
                        "group": "all", **chi2_test(counts)})
            for _, r in pairwise_tests(counts).iterrows():
                out.append({"lab": lab, "variant": variant, "kind": "pair",
                            "group": r["pair"], **r.drop("pair").to_dict()})
            # shares always use real weights (4chan strata), not the Kish rescale (same shares)
            shares = counts.div(counts.sum(axis=1), axis=0)
            for plat, row in shares.iterrows():
                out.append({"lab": lab, "variant": variant, "kind": "share", "group": plat,
                            "n": float(counts.loc[plat].sum()),
                            **{f"share_{s}": float(row[s]) for s in STANCES}})
    cols = ["lab", "variant", "kind", "group", "chi2", "dof", "p", "p_holm", "cramers_v", "n",
            *[f"share_{s}" for s in STANCES]]
    return pd.DataFrame(out).reindex(columns=cols)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    snap = argv[0] if argv else os.environ.get("P3_SNAPSHOT_DIR")
    if not snap:
        raise SystemExit("usage: rq1.py SNAPSHOT_DIR (or set P3_SNAPSHOT_DIR)")
    df = load_snapshot(snap)
    res = run_rq1(df)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    res.to_csv(RESULTS_PATH, index=False)
    pd.set_option("display.width", 200)
    fmt = {"chi2": "{:.1f}".format, "p": "{:.2g}".format, "cramers_v": "{:.3f}".format,
           "n": "{:.0f}".format, "p_holm": "{:.2g}".format}
    om = res[res.kind == "omnibus"][["lab", "variant", "chi2", "dof", "p", "cramers_v", "n"]]
    print(om.to_string(index=False, formatters=fmt))
    sh = res[(res.kind == "share") & (res.variant == "main")]
    print(sh[["lab", "group", "n", *[f"share_{s}" for s in STANCES]]]
          .to_string(index=False, float_format="{:.3f}".format))
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
