"""Freeze the labelled data every table and figure is built from.

Joins, for each source and each UTC day in the window, the selected posts (stratum,
weight) with their model labels and with the cleaned post (author, thread, time, text,
terms), and writes one file per source plus MANIFEST.json (window, counts, model,
prompt version, sha256 of each file). The window ends at a fixed day, so the numbers
in the report cannot move when the daily cron adds new days.

Only labels from the frozen model (config.MODEL) and the current prompt version
(prompt_v1.txt) are used; labels from a pilot model or an older prompt are ignored.
Fails if a selected post has no such label, or a post_id appears twice in a day.

  uv run snapshot.py                       # -> ~/p2_data/snapshot/
  uv run snapshot.py --out ~/snapshot_check   # rebuild a copy elsewhere to compare
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from classify import day_range, prompt_version
from config import (
    CLEAN_DIR,
    LABELS_DIR,
    MODEL,
    P2_DIR,
    PROMPT_FILE,
    SELECTED_DIR,
    read_jsonl,
    utc_now_iso,
)

SOURCES = ("bluesky", "4chan", "youtube")
FIRST_DAY = "2026-09-28"  # first day the classifier labels (the backlog starts here)
LAST_DAY = "2026-11-10"  # last full UTC day before the report deadline
SNAPSHOT_DIR = P2_DIR / "snapshot"
LIVE_DIR = P2_DIR / "snapshot_live"  # read by the P3 tool; rebuilt after each cron run
LABEL_FIELDS = ("openai", "anthropic", "model", "provider", "prompt_version")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_prompt_version(prompt_file=PROMPT_FILE):
    """The version classify.py stamps on labels made with prompt_file."""
    return prompt_version(prompt_file.stem.split("_")[-1], prompt_file.read_text(encoding="utf-8"))


def build_snapshot(clean_dir, selected_dir, labels_dir, out_dir, sources, first, last,
                   model, version):
    """Labels whose model or prompt_version differ from model / version are skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"built_at": utc_now_iso(), "first_day": first, "last_day": last,
                "model": model, "prompt_version": version, "sources": {}}
    models, versions = set(), set()
    for source in sources:
        counts = Counter()
        path = out_dir / f"{source}.jsonl"
        with open(path, "w", encoding="utf-8") as out:
            for day in day_range(first, last):
                clean = {r["post_id"]: r for r in read_jsonl(clean_dir / source / f"{day}.jsonl")
                         if r}
                labels = {}
                for r in read_jsonl(labels_dir / source / f"{day}.jsonl"):
                    if not r:
                        continue
                    if r.get("model") != model or r.get("prompt_version") != version:
                        counts["other_labels_skipped"] += 1
                        continue
                    if r["post_id"] not in labels:  # first label from this model + prompt
                        labels[r["post_id"]] = r
                counts["clean"] += len(clean)
                counts["clean_en"] += sum(1 for r in clean.values() if r.get("lang") == "en")
                seen = set()
                for sel in read_jsonl(selected_dir / source / f"{day}.jsonl"):
                    pid = sel["post_id"]
                    if pid in seen:
                        raise ValueError(f"{source} {day}: {pid} selected twice")
                    seen.add(pid)
                    counts["selected"] += 1
                    if pid not in labels:
                        raise ValueError(f"{source} {day}: {pid} has no label from "
                                         f"{model} {version}")
                    if pid not in clean:
                        raise ValueError(f"{source} {day}: {pid} is not in the clean data")
                    counts["labelled"] += 1
                    lab = labels[pid]
                    models.add(lab["model"])
                    versions.add(lab["prompt_version"])
                    row = {**clean[pid], "day": day, "stratum": sel.get("stratum", "all"),
                           "weight": sel.get("weight", 1.0),
                           **{k: lab[k] for k in LABEL_FIELDS}}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["sources"][source] = dict(counts) | {"sha256": sha256(path)}
    manifest["models"], manifest["prompt_versions"] = sorted(models), sorted(versions)
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--first", default=FIRST_DAY)
    parser.add_argument("--last", default=None, help=f"default {LAST_DAY}; with --live, yesterday")
    parser.add_argument("--live", action="store_true",
                        help=f"rebuild {LIVE_DIR} up to the newest fully labelled day")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt", type=Path, default=PROMPT_FILE)
    parser.add_argument("--out", type=Path, default=SNAPSHOT_DIR,
                        help="where to write the frozen snapshot (e.g. a copy to compare)")
    args = parser.parse_args()
    version = current_prompt_version(args.prompt)
    if args.live:
        yesterday = (datetime.now(UTC).date() - timedelta(days=1)).isoformat()
        m = publish_live(CLEAN_DIR, SELECTED_DIR, LABELS_DIR, LIVE_DIR, SOURCES,
                         args.first, args.last or yesterday, args.model, version)
    else:
        m = build_snapshot(CLEAN_DIR, SELECTED_DIR, LABELS_DIR, args.out, SOURCES,
                           args.first, args.last or LAST_DAY, args.model, version)
    print(json.dumps(m, indent=2))




def _day_complete(selected_dir, labels_dir, source, day, model, version):
    """True if every post selected for this day has a label from model + version
    (missing files count as not done)."""
    try:
        labelled = {r["post_id"] for r in read_jsonl(labels_dir / source / f"{day}.jsonl")
                    if r and r.get("model") == model and r.get("prompt_version") == version}
        return all(r["post_id"] in labelled
                   for r in read_jsonl(selected_dir / source / f"{day}.jsonl"))
    except FileNotFoundError:
        return False


def last_complete_day(selected_dir, labels_dir, sources, first, last, model, version):
    """Newest day in [first, last] that is fully labelled for every source, or None."""
    for day in reversed(list(day_range(first, last))):
        if all(_day_complete(selected_dir, labels_dir, s, day, model, version)
               for s in sources):
            return day
    return None


def publish_live(clean_dir, selected_dir, labels_dir, live, sources, first, last, model,
                 version):
    """Rebuild the live snapshot up to the newest complete day and swap it in atomically.

    `live` is a symlink to a versioned folder. The new version is built in its own folder,
    then the link is moved with os.replace (atomic), so readers see the old or the new
    snapshot, never a half-written one. A failed build leaves the old link untouched.
    The previous version is kept (a reader may still be using it); older ones are deleted.
    """
    end = last_complete_day(selected_dir, labels_dir, sources, first, last, model, version)
    if end is None:
        raise ValueError(f"no fully labelled day between {first} and {last}")
    live.parent.mkdir(parents=True, exist_ok=True)
    previous = live.resolve() if live.is_symlink() else None
    folder = Path(tempfile.mkdtemp(prefix=f"{live.name}.", dir=live.parent))
    folder.chmod(0o755)  # mkdtemp makes it owner-only; teammates read the snapshot too
    try:
        manifest = build_snapshot(clean_dir, selected_dir, labels_dir, folder, sources,
                                  first, end, model, version)
    except Exception:
        shutil.rmtree(folder)
        raise
    tmp_link = live.parent / f"{live.name}.link-tmp"
    tmp_link.unlink(missing_ok=True)
    tmp_link.symlink_to(folder.name)  # relative target: survives moving the parent folder
    os.replace(tmp_link, live)
    for old in live.parent.glob(f"{live.name}.*"):
        if not old.is_symlink() and old.resolve() not in (folder.resolve(), previous):
            shutil.rmtree(old)
    return manifest


if __name__ == "__main__":
    main()
