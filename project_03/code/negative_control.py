"""Negative control: build (and later analyse) the word-shuffled and entity-swapped corpus.

Steps
  1. `python negative_control.py build --snapshot DIR` samples real posts evenly per platform
     and writes the shuffled and swapped copies to a CSV for the classifier. It never
     classifies anything and never touches the network. `--dry-run` is the default.
  2. After the same classifier labels that CSV, `python negative_control.py analyze
     --real real.csv --labeled labeled.csv` compares the stance distributions.

Entity swap term list (case-insensitive, whole words, both directions, longest first):
  OpenAI <-> Anthropic, ChatGPT <-> Claude, Sam Altman <-> Dario Amodei, Altman <-> Amodei.
Not swapped: model names (GPT-4, Sonnet, Opus ...), other people, product names beyond
ChatGPT/Claude. Those leftovers are a known limit of the control.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

PLATFORMS = ("bluesky", "4chan", "youtube")
STANCES = ("positive", "negative", "neutral", "not_about")
LABS = ("openai", "anthropic")
PER_PLATFORM = 500  # 3 platforms x 500 = 1,500 real posts, 3,000 synthetic posts

# (OpenAI-side term, Anthropic-side term); each is swapped in both directions.
SWAP_PAIRS = (
    ("OpenAI", "Anthropic"),
    ("ChatGPT", "Claude"),
    ("Sam Altman", "Dario Amodei"),
    ("Altman", "Amodei"),
)
_SWAP = {}
for _a, _b in SWAP_PAIRS:
    _SWAP[_a.lower()] = _b
    _SWAP[_b.lower()] = _a
_SWAP_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_SWAP, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _swap_one(match):
    word = match.group(0)
    new = _SWAP[word.lower()]
    if word.islower():
        return new.lower()
    if word.isupper() and len(word) > 1:
        return new.upper()
    return new


def swap_entities(text):
    """Exchange OpenAI/Anthropic names in one pass, so swapping twice restores the text."""
    return _SWAP_RE.sub(_swap_one, text)


def shuffle_words(text, seed):
    """Put the whitespace-separated words of a post in random (seeded) order."""
    words = text.split()
    random.Random(seed).shuffle(words)
    return " ".join(words)


def build_corpus(df, per_platform=PER_PLATFORM, seed=415):
    """Sample posts evenly per platform; return shuffled + swapped rows (2 per sampled post)."""
    rows = []
    for platform in PLATFORMS:
        sub = df[(df["source"] == platform) & df["text"].notna()]
        if sub.empty:
            continue
        pick = sub.sample(n=min(per_platform, len(sub)), random_state=seed)
        for rec in pick.itertuples():
            base = {"orig_post_id": rec.post_id, "source": platform,
                    "real_openai": getattr(rec, "openai", None),
                    "real_anthropic": getattr(rec, "anthropic", None)}
            post_seed = f"{seed}:{rec.post_id}"
            for version, text in (("shuffled", shuffle_words(rec.text, post_seed)),
                                  ("swapped", swap_entities(rec.text))):
                rows.append({"post_id": f"{rec.post_id}|{version}", "version": version,
                             "text": text, **base})
    return pd.DataFrame(rows)


def load_snapshot(path):
    """Read *.jsonl in a directory (or one file) into a DataFrame."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    keep = ("post_id", "source", "text", "weight", "openai", "anthropic")
    recs = []
    for f in files:
        with f.open() as fh:
            for line in fh:
                d = json.loads(line)
                recs.append({k: d.get(k) for k in keep})
    return pd.DataFrame(recs)


def net(sub, lab):
    """(pos - neg) / (pos + neg + neu) among posts about the lab; NaN if none."""
    about = sub[sub[lab] != "not_about"]
    if about.empty:
        return float("nan")
    return ((about[lab] == "positive").sum() - (about[lab] == "negative").sum()) / len(about)


def compare(df):
    """Compare stance distributions of version real / shuffled / swapped.

    df needs columns version, openai, anthropic (one row per labelled post).
    Returns dict: counts (version x lab x stance), net (version x lab), gap
    (net_openai - net_anthropic per version), chi2 (each non-real version vs real, per lab),
    bias_b = (gap_real + gap_swapped) / 2, the name bias from the proposal.
    """
    from scipy.stats import chi2_contingency

    versions = [v for v in ("real", "shuffled", "swapped") if v in set(df["version"])]
    counts = {}
    for v in versions:
        sub = df[df["version"] == v]
        for lab in LABS:
            counts[(v, lab)] = sub[lab].value_counts().reindex(STANCES, fill_value=0)
    counts_df = pd.DataFrame(counts).T
    counts_df.index.names = ["version", "lab"]
    net_df = pd.DataFrame(
        {lab: {v: net(df[df["version"] == v], lab) for v in versions} for lab in LABS}
    )
    gap = net_df["openai"] - net_df["anthropic"]
    chi_rows = {}
    if "real" in versions:
        for v in versions:
            if v == "real":
                continue
            for lab in LABS:
                table = counts_df.loc[[("real", lab), (v, lab)]]
                table = table.loc[:, table.sum() > 0]  # drop categories empty in both
                if table.shape[1] < 2:
                    chi_rows[(v, lab)] = {"chi2": 0.0, "p": 1.0, "dof": 0}
                    continue
                stat, p, dof, _ = chi2_contingency(table.to_numpy())
                chi_rows[(v, lab)] = {"chi2": stat, "p": p, "dof": dof}
    chi2 = pd.DataFrame(chi_rows).T
    bias = float("nan")
    if "real" in gap.index and "swapped" in gap.index:
        bias = (gap["real"] + gap["swapped"]) / 2
    return {"counts": counts_df, "net": net_df, "gap": gap, "chi2": chi2, "bias_b": bias}


def _cmd_build(args):
    df = load_snapshot(args.snapshot)
    corpus = build_corpus(df, args.per_platform, args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "negative_control_corpus.csv"
    corpus.to_csv(path, index=False)
    print(f"wrote {path}")
    print(corpus.groupby(["source", "version"]).size().to_string())
    print(f"total synthetic posts: {len(corpus)} (nothing classified, no network used)")
    if not args.dry_run:
        sys.exit("Classification is not implemented in this script; run the real classifier "
                 "on the CSV, then use `analyze`.")


def _cmd_analyze(args):
    real = load_snapshot(args.real) if Path(args.real).suffix == ".jsonl" else pd.read_csv(args.real)
    lab = pd.read_csv(args.labeled)
    ids = set(lab["orig_post_id"])
    real = real[real["post_id"].isin(ids)].assign(version="real")
    both = pd.concat([real[["version", "openai", "anthropic"]],
                      lab[["version", "openai", "anthropic"]]])
    res = compare(both)
    for key in ("counts", "net", "gap", "chi2"):
        print(f"\n{key}\n{res[key].to_string()}")
    print(f"\nname bias b = {res['bias_b']:+.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--snapshot", required=True, help="dir of *.jsonl labelled posts")
    b.add_argument("--out-dir", default="negative_control")
    b.add_argument("--per-platform", type=int, default=PER_PLATFORM)
    b.add_argument("--seed", type=int, default=415)
    b.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    b.set_defaults(func=_cmd_build)
    a = sub.add_parser("analyze")
    a.add_argument("--real", required=True, help="labelled real posts (jsonl or csv)")
    a.add_argument("--labeled", required=True, help="corpus CSV with openai/anthropic labels")
    a.set_defaults(func=_cmd_analyze)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
