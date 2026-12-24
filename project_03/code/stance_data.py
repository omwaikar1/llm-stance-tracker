"""Load the labelled posts for Project 3 and the pieces every RQ test shares.

Loading goes through the Project 2 loader (project_02/code/analysis/load.py), so P3 uses the
same posts and labels as the P2 report. On top of it:

- a post is kept once, even if a collector saved it again on a later day
- `date` is the UTC day a post belongs to: the day it was written ("created", default) or the
  day it was collected ("collected", the P2 `day` column). They differ: 4chan threads are saved
  when they are archived, and YouTube comments can be old when their video is first seen, so by
  collection day a comment written before an event could be counted as "after" it.
- cap_per_group keeps at most five posts per author (4chan: per thread), chosen at random
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

P2_CODE = Path(__file__).resolve().parents[2] / "project_02" / "code"
SOURCES = ("bluesky", "4chan", "youtube")
LABS = ("openai", "anthropic")
CAP = 5  # posts per author (Bluesky, YouTube) or thread (4chan), as in the proposal


def load_posts(snapshot, by="created"):
    """(posts, first day, last day) of a snapshot folder; posts get a `date` and a `group`."""
    if str(P2_CODE) not in sys.path:
        sys.path.append(str(P2_CODE))
    from analysis.load import load_labelled, load_manifest

    manifest = load_manifest(snapshot)
    df = add_date(load_labelled(snapshot_dir=snapshot), by)
    first, last = pd.Timestamp(manifest["first_day"]), pd.Timestamp(manifest["last_day"])
    return df[df["date"].between(first, last)].reset_index(drop=True), first, last


def add_date(df, by="created"):
    """Drop repeated posts and add `date` (midnight, no timezone) and `group`."""
    df = df.sort_values("day", kind="stable").drop_duplicates(["source", "post_id"]).copy()
    collected = pd.to_datetime(df["day"])
    created = df["created_at"].dt.tz_localize(None).dt.normalize()
    if by == "created":
        df["date"] = created
    elif by == "collected":
        df["date"] = collected
    else:
        raise ValueError(f"by must be 'created' or 'collected', not {by!r}")
    who = df["author"].where(df["source"] != "4chan", df["thread"])
    df["group"] = df["source"] + ":" + who.fillna(df["post_id"]).astype(str)
    df["weight"] = df["weight"].astype(float)
    return df


def about(df, lab):
    """Posts about a lab, with `value` = +1 positive, -1 negative, 0 neutral."""
    out = df[df[lab] != "not_about"].copy()
    out["value"] = out[lab].map({"positive": 1.0, "neutral": 0.0, "negative": -1.0})
    if out["value"].isna().any():
        raise ValueError(f"unknown {lab} label: {sorted(out.loc[out['value'].isna(), lab].unique())}")
    return out


def cap_per_group(df, rng, cap=CAP):
    """At most `cap` random posts per group. The choice does not look at labels or dates."""
    order = rng.permutation(len(df))
    shuffled = df.iloc[order]
    return shuffled[shuffled.groupby("group").cumcount() < cap].sort_index()


def net_stance(value, weight):
    """Weighted share positive minus share negative, or NaN without posts."""
    total = np.sum(weight)
    return float(np.sum(value * weight) / total) if total else float("nan")
