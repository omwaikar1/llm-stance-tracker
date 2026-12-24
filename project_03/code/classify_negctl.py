"""Classify negative_control_corpus.csv with P2's classifier code (same model/provider/prompt/temp).
usage: classify_negctl.py [--limit N]   (limit = dry run on first N rows, then extrapolates cost)
"""
import argparse
import json
import os
import sys
from pathlib import Path

CODE = Path.home() / "team-06" / "project_02" / "code"
sys.path.insert(0, str(CODE))
import classify as c
import pandas as pd
from config import MODEL, PROMPT_FILE, PROVIDER

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int)
args = ap.parse_args()
here = Path(__file__).resolve().parent
from dotenv import load_dotenv

load_dotenv(CODE / ".env")
key = os.environ.get("OPENROUTER_API_KEY")
if not key:
    sys.exit("no key")
prompt = PROMPT_FILE.read_text(encoding="utf-8")
version = c.prompt_version(PROMPT_FILE.stem.split("_")[-1], prompt)
print("model", MODEL, "provider", PROVIDER, "prompt", version)
send = c.openrouter_sender(key)
df = pd.read_csv(here / "negative_control_corpus.csv")
if args.limit:
    df = df.head(args.limit)
out = here / ("labels_dry.jsonl" if args.limit else "labels.jsonl")
done = {}
if out.exists():
    for line in out.open():
        r = json.loads(line); done[r["post_id"]] = r
spent = {"cost": 0.0, "reasoning_tokens": 0}
posts = [{"source": r.source, "post_id": r.post_id, "text": r.text, "context": ""}
         for r in df.itertuples() if r.post_id not in done]
failed = 0
for i in range(0, len(posts), 20):
    try:
        rows = c.label_batch(posts[i:i+20], MODEL, PROVIDER, prompt, version, send, spent)
    except Exception as e:  # noqa: BLE001  count the failed batch, stop after 3
        failed += 1; print("batch failed", i, e)
        if failed >= 3: break
        continue
    c.append_rows(out, rows)
    for r in rows: done[r["post_id"]] = r
    print(f"{len(done)} done, spend so far ${spent['cost']:.5f}", flush=True)
print(f"SPEND this run: ${spent['cost']:.5f}  reasoning_tokens={spent['reasoning_tokens']} failed_batches={failed}")
if args.limit:
    print(f"estimated full run (3000 rows): ${spent['cost']/max(len(posts),1)*3000:.4f}")
else:
    full = pd.read_csv(here / "negative_control_corpus.csv")
    lab = full.drop(columns=["real_openai", "real_anthropic"], errors="ignore").merge(
        pd.DataFrame(done.values())[["post_id", "openai", "anthropic"]], on="post_id", how="left")
    lab.to_csv(here / "negative_control_labeled.csv", index=False)
    print("unlabelled rows:", lab["openai"].isna().sum())
