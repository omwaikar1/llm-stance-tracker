"""Load the frozen snapshot (snapshot.py) into pandas.

Every table and figure script loads data through here, so all of them use the same
posts and the same labels.

    from analysis.load import load_labelled, load_manifest
    df = load_labelled()                 # all three sources, one row per labelled post
    df = load_labelled(["bluesky"])

Columns: post_id, source, day (UTC collection day), created_at, author, thread,
is_reply, text, context, matched_terms, lang, mode, stratum, weight (4chan random
stratum ~5-9, otherwise 1), openai, anthropic (positive/negative/neutral/not_about),
model, provider, prompt_version. Use `weight` for any 4chan share or mean.

Set P2_DATA_DIR to read another copy (default ~/p2_data; on the VM any teammate can
read /home/owaikar1/p2_data/snapshot).
"""

import json
from pathlib import Path

import pandas as pd

from config import P2_DIR

SNAPSHOT_DIR = P2_DIR / "snapshot"
SOURCES = ("bluesky", "4chan", "youtube")


def load_manifest(snapshot_dir=SNAPSHOT_DIR):
    return json.loads((Path(snapshot_dir) / "MANIFEST.json").read_text(encoding="utf-8"))


def load_labelled(sources=SOURCES, snapshot_dir=SNAPSHOT_DIR):
    frames = [pd.read_json(Path(snapshot_dir) / f"{s}.jsonl", lines=True, dtype=False)
              for s in sources]
    df = pd.concat(frames, ignore_index=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
    return df
