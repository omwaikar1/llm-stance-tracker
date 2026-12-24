"""Compare the four candidate models on the 40 calibration posts.

Each model labels the posts in batches of 20 with the same prompt, exactly as
the daily run does (classify.label_batch). We keep the one with the highest
mean Cohen kappa against our agreed labels (near-ties broken by cost), then
freeze the model, provider, and prompt in config.py by hand.

Labels go to ~/p2_data/pilot/<prompt_version>/<model>.jsonl; a model that
already has a file there is not asked again (no double spend on reruns).

  uv run pilot.py                       # all four candidates
  uv run pilot.py --model google/gemma-4-31b-it
"""

import argparse
import csv
import json
import os
from pathlib import Path

from agreement import cohen_kappa
from classify import BATCH_SIZE, label_batch, openrouter_sender, prompt_version
from config import CANDIDATES, P2_DIR, PROMPT_FILE, read_jsonl

HERE = Path(__file__).resolve().parent
LABS = ("openai", "anthropic")


def load_calibration(sheet, key):
    """Our agreed labels joined with post ids, in item order."""
    with open(key, encoding="utf-8", newline="") as f:
        ids = {r["item"]: r for r in csv.DictReader(f)}
    with open(sheet, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    posts = [{"item": r["item"], "source": ids[r["item"]]["source"],
              "post_id": ids[r["item"]]["post_id"], "text": r["text"],
              "context": r["context"], "openai": r["openai"], "anthropic": r["anthropic"]}
             for r in rows]
    return sorted(posts, key=lambda p: int(p["item"]))


def run_model(posts, model, provider, prompt, version, send):
    """Model labels for the posts (batches of BATCH_SIZE) and what it cost."""
    stats = {"cost": 0.0, "reasoning_tokens": 0, "failed_batches": 0}
    rows = []
    for i in range(0, len(posts), BATCH_SIZE):
        batch = posts[i:i + BATCH_SIZE]
        try:
            labelled = label_batch(batch, model, provider, prompt, version, send, stats)
        except Exception:  # noqa: BLE001 - BatchFailed or HTTP error: count it, keep going
            stats["failed_batches"] += 1
            continue
        rows += [{**r, "item": p["item"]} for p, r in zip(batch, labelled, strict=True)]
    return rows, stats


def score(posts, rows):
    """Per-lab kappa and % agreement on the posts the model labelled."""
    model = {r["item"]: r for r in rows}
    done = [p for p in posts if p["item"] in model]
    out = {"labelled": len(done)}
    if not done:
        return out
    for lab in LABS:
        ours = [p[lab] for p in done]
        theirs = [model[p["item"]][lab] for p in done]
        out[f"{lab}_kappa"] = cohen_kappa(ours, theirs)
        out[f"{lab}_agree"] = sum(x == y for x, y in zip(ours, theirs, strict=True)) / len(done)
    out["mean_kappa"] = (out["openai_kappa"] + out["anthropic_kappa"]) / 2
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", action="append", help="one candidate (default: all four)")
    parser.add_argument("--sheet", type=Path, default=P2_DIR / "validation/calibration_sheet.csv")
    parser.add_argument("--key", type=Path, default=P2_DIR / "validation/calibration_key.csv")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(HERE / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("OPENROUTER_API_KEY is not set")
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    version = prompt_version(PROMPT_FILE.stem.split("_")[-1], prompt)
    posts = load_calibration(args.sheet, args.key)
    out_dir = P2_DIR / "pilot" / version
    out_dir.mkdir(parents=True, exist_ok=True)
    send = openrouter_sender(api_key)

    results = []
    for model in args.model or list(CANDIDATES):
        provider = CANDIDATES[model]
        path = out_dir / (model.replace("/", "__") + ".jsonl")
        if path.exists():  # labelled before: reuse, don't pay twice
            rows = [r for r in read_jsonl(path) if r]
            stats = {"cost": sum(r["cost"] or 0 for r in rows),
                     "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in rows),
                     "failed_batches": "?"}
        else:
            rows, stats = run_model(posts, model, provider, prompt, version, send)
            if rows:
                path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                encoding="utf-8")
        reported = sorted({str(r.get("provider")) for r in rows})
        results.append({"model": model, "provider": provider, "reported": reported,
                        **stats, **score(posts, rows)})

    print(f"prompt {version}, {len(posts)} posts\n")
    print(f"{'model':36} {'n':>3} {'k_OAI':>6} {'k_ANT':>6} {'mean':>6} "
          f"{'%OAI':>5} {'%ANT':>5} {'cost $':>8} {'reason':>6} {'fail':>4}  provider")
    for r in sorted(results, key=lambda r: -r.get("mean_kappa", -9)):
        print(f"{r['model']:36} {r['labelled']:>3} {r.get('openai_kappa', float('nan')):6.3f} "
              f"{r.get('anthropic_kappa', float('nan')):6.3f} {r.get('mean_kappa', float('nan')):6.3f} "
              f"{r.get('openai_agree', 0):5.0%} {r.get('anthropic_agree', 0):5.0%} "
              f"{r['cost']:8.5f} {r['reasoning_tokens']:>6} {r['failed_batches']!s:>4}  "
              f"{','.join(r['reported'])}")
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
