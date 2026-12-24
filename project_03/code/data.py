"""Snapshot loading for the Streamlit tool (pure functions, no streamlit import).

Logic mirrors project_02/code/analysis/load.py (load_labelled, load_manifest) but takes the
snapshot directory from P3_SNAPSHOT_DIR (default ~/p2_data/snapshot_live) and gives `day` as a date.
"""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

SOURCES = ("bluesky", "4chan", "youtube")
DEFAULT_DIR = Path(os.environ.get("P3_SNAPSHOT_DIR") or Path.home() / "p2_data" / "snapshot_live")


def manifest_sha(snapshot_dir=DEFAULT_DIR):
    """sha256 hex of MANIFEST.json bytes; changes whenever the snapshot is rebuilt."""
    return hashlib.sha256((Path(snapshot_dir) / "MANIFEST.json").read_bytes()).hexdigest()


def load_manifest(snapshot_dir=DEFAULT_DIR):
    return json.loads((Path(snapshot_dir) / "MANIFEST.json").read_text(encoding="utf-8"))


def load_labelled(snapshot_dir=DEFAULT_DIR, sources=SOURCES):
    """One row per labelled post; created_at is tz-aware UTC, day is a datetime.date."""
    frames = [pd.read_json(Path(snapshot_dir) / f"{s}.jsonl", lines=True, dtype=False)
              for s in sources]
    df = pd.concat(frames, ignore_index=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
    df["day"] = pd.to_datetime(df["day"]).dt.date
    return df


def net_stance(df, lab):
    """Net stance in percentage points: 100 * sum_w(positive - negative) / sum_w(about).

    Same definition as P2 (project_02/code/analysis/atharva_t2_f3_f4.py::net_stance, which
    returns the fraction; its callers multiply by 100). `about` = posts where `lab` is not
    "not_about", so neutral stays in the denominator. All sums use `weight`.
    NaN if no post is about the lab.
    """
    about = df[lab] != "not_about"
    w = df["weight"].astype(float)
    denom = w[about].sum()
    if not denom:
        return float("nan")
    num = w[df[lab] == "positive"].sum() - w[df[lab] == "negative"].sum()
    return float(100 * num / denom)
