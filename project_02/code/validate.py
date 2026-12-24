"""Run the frozen model on the 150 validation posts.

Same call as the daily run (classify.label_batch: batches of 20, temperature 0,
reasoning off, pinned provider, frozen prompt). The model sees only each post's
text and context; this script never reads any human labels, so the model's
answers cannot depend on ours.

Output: validation/model_labels.jsonl (one row per post, with model, provider and
prompt version). Skipped when the file exists, so a rerun does not spend twice.

  uv run validate.py
"""

import argparse
import csv
import json
import os
from pathlib import Path

from classify import openrouter_sender, prompt_version
from config import MODEL, PROMPT_FILE, PROVIDER
from pilot import run_model

HERE = Path(__file__).resolve().parent
VALIDATION = HERE / "validation"


def load_blind(sheet, key):
    """Posts in item order with ONLY text and context (no label columns)."""
    with open(key, encoding="utf-8", newline="") as f:
        ids = {r["item"]: r for r in csv.DictReader(f)}
    with open(sheet, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    posts = [{"item": r["item"], "source": ids[r["item"]]["source"],
              "post_id": ids[r["item"]]["post_id"], "text": r["text"],
              "context": r["context"]} for r in rows]
    return sorted(posts, key=lambda p: int(p["item"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sheet", type=Path, default=VALIDATION / "validation_sheet_om.csv",
                        help="any annotator's sheet: only its text/context columns are read")
    parser.add_argument("--key", type=Path, default=VALIDATION / "validation_key.csv")
    parser.add_argument("--out", type=Path, default=VALIDATION / "model_labels.jsonl")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; delete it to relabel (this costs money)")

    from dotenv import load_dotenv

    load_dotenv(HERE / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("OPENROUTER_API_KEY is not set")
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    version = prompt_version(PROMPT_FILE.stem.split("_")[-1], prompt)
    posts = load_blind(args.sheet, args.key)
    rows, stats = run_model(posts, MODEL, PROVIDER, prompt, version, openrouter_sender(api_key))
    print(f"{len(rows)}/{len(posts)} labelled, {stats['failed_batches']} failed batches, "
          f"cost ${stats['cost']:.5f}, reasoning tokens {stats['reasoning_tokens']}, "
          f"prompt {version}")
    if stats["failed_batches"] or len(rows) != len(posts):
        raise SystemExit("incomplete: rerun after deleting nothing; no file written")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
