"""Label each selected post with its stance toward OpenAI and Anthropic.

Sends 20 posts per request to OpenRouter (temperature 0, reasoning off, one
pinned provider, no fallback) and checks the JSON answer; a malformed answer
is asked again once, then left for the next run. Posts that already have a
label from the same model and prompt version are skipped, so reruns are safe.

Each label is appended to ~/p2_data/labels/<source>/YYYY-MM-DD.jsonl with the
model (requested and reported), provider, prompt version, tokens, cost, and time.

  uv run classify.py --source bluesky                       # DAILY_START .. yesterday
  uv run classify.py --source bluesky --day 2026-10-20 --max-batches 1
  uv run classify.py --source bluesky --from 2026-09-28 --to 2026-10-05   # backlog

Needs OPENROUTER_API_KEY in the environment or in code/.env (never committed).
"""

import argparse
import hashlib
import json
import os
import re
import time
from datetime import date, timedelta
from pathlib import Path

from config import (
    DAILY_START,
    LABELS_DIR,
    MODEL,
    PROMPT_FILE,
    PROVIDER,
    SELECTED_DIR,
    get_logger,
    read_jsonl,
    utc_now_iso,
    utc_today,
)

API_URL = "https://openrouter.ai/api/v1/chat/completions"
LABELS = ("positive", "negative", "neutral", "not_about")
BATCH_SIZE = 20
ATTEMPTS = 2  # one retry for a malformed answer
HTTP_RETRIES = 6  # for rate limits and server errors: ~5 min of waiting in total
MAX_FAILED_IN_A_ROW = 3  # then stop the day; the next run picks up the rest
HERE = Path(__file__).resolve().parent


class BatchFailed(Exception):
    """The model never returned a usable answer for this batch."""


def retry_wait(attempt):
    """Seconds to wait before retry number attempt+1: 10, 20, 40, 80, then 120."""
    return min(10 * 2 ** attempt, 120)


def prompt_version(name, text):
    """'v1-<hash>': the hash changes whenever the prompt text changes."""
    return f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def build_request(posts, model, provider, prompt):
    items = [{"id": i + 1, "text": p["text"], "context": p["context"]}
             for i, p in enumerate(posts)]
    return {
        "model": model,
        "temperature": 0,
        "reasoning": {"enabled": False},
        "response_format": {"type": "json_object"},
        "provider": {"only": [provider], "allow_fallbacks": False},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps({"posts": items}, ensure_ascii=False)},
        ],
    }


def parse_labels(content, n):
    """[(openai, anthropic), ...] in post order, or ValueError if anything is off."""
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", (content or "").strip())
    try:
        items = json.loads(content)["labels"]
        by_id = {int(item["id"]): (item["openai"], item["anthropic"]) for item in items}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"unreadable answer: {e}") from e
    if sorted(by_id) != list(range(1, n + 1)):
        raise ValueError(f"expected ids 1..{n}, got {sorted(by_id)}")
    pairs = [by_id[i] for i in range(1, n + 1)]
    if any(label not in LABELS for pair in pairs for label in pair):
        raise ValueError(f"unknown label in {pairs}")
    return pairs


def openrouter_sender(api_key):
    """Return send(payload) -> response JSON, retrying rate limits, server errors and
    network timeouts / dropped connections, all with the same backoff (retry_wait)."""
    import requests

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}",
                            "X-Title": "BU CS415 team06 stance labelling"})
    return make_sender(session.post, (requests.Timeout, requests.ConnectionError))


def make_sender(post, network_errors, sleep=time.sleep):
    """send(payload) around post(url, json=, timeout=). Split out so tests need no network."""

    def send(payload):
        resp = None
        for attempt in range(HTTP_RETRIES):
            try:
                resp = post(API_URL, json=payload, timeout=120)
            except network_errors:
                if attempt == HTTP_RETRIES - 1:
                    raise
                sleep(retry_wait(attempt))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < HTTP_RETRIES - 1:
                    sleep(retry_wait(attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        raise RuntimeError(f"OpenRouter kept answering {resp.status_code}")

    return send


def label_batch(posts, model, provider, prompt, version, send, spent):
    """Label one batch. Adds every attempt's cost to spent['cost']."""
    payload = build_request(posts, model, provider, prompt)
    for _ in range(ATTEMPTS):
        resp = send(payload)
        usage = resp.get("usage") or {}
        spent["cost"] += usage.get("cost") or 0.0
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        spent["reasoning_tokens"] += reasoning
        try:
            pairs = parse_labels(resp["choices"][0]["message"]["content"], len(posts))
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        now = utc_now_iso()
        return [{
            "source": post["source"], "post_id": post["post_id"],
            "openai": openai, "anthropic": anthropic,
            "model": model, "model_reported": resp.get("model"),
            "provider": resp.get("provider"), "prompt_version": version,
            "batch_size": len(posts),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": reasoning,
            "cost": (usage.get("cost") or 0.0) / len(posts),  # batch cost split evenly
            "labelled_at": now,
        } for post, (openai, anthropic) in zip(posts, pairs, strict=True)]
    raise BatchFailed(f"no usable answer after {ATTEMPTS} attempts")


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        f.flush()
        os.fsync(f.fileno())


def classify_day(source, day, selected_dir, labels_dir, model, provider, prompt, version,
                 send, batch_size=BATCH_SIZE, max_batches=None, log=None):
    """Label the day's selected posts that have no label from this model + prompt yet."""
    out = labels_dir / source / f"{day}.jsonl"
    done = set()
    if out.exists():
        done = {r["post_id"] for r in read_jsonl(out)
                if r and r["model"] == model and r["prompt_version"] == version}
    todo = [p for p in read_jsonl(selected_dir / source / f"{day}.jsonl")
            if p and p["post_id"] not in done]
    stats = {"todo": len(todo), "labelled": 0, "failed_batches": 0,
             "cost": 0.0, "reasoning_tokens": 0, "stopped_early": False}
    failed_in_a_row = 0
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    for batch in batches[:max_batches]:
        try:
            rows = label_batch(batch, model, provider, prompt, version, send, stats)
        except Exception as e:  # noqa: BLE001 - one bad batch must not stop the day
            stats["failed_batches"] += 1
            failed_in_a_row += 1
            if log:
                log.warning("%s %s: batch failed (%s)", source, day, e)
            if failed_in_a_row >= MAX_FAILED_IN_A_ROW:  # provider down: don't hammer it
                stats["stopped_early"] = True
                break
            continue
        failed_in_a_row = 0
        append_rows(out, rows)
        stats["labelled"] += len(rows)
    return stats


def day_range(first, last):
    d, end = date.fromisoformat(first), date.fromisoformat(last)
    while d <= end:
        yield d.isoformat()
        d += timedelta(days=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--day", help="one UTC day")
    parser.add_argument("--from", dest="first", help="first day of a range (backlog)")
    parser.add_argument("--to", dest="last", help="last day of a range (default: yesterday)")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--provider", default=PROVIDER)
    parser.add_argument("--prompt", type=Path, default=PROMPT_FILE)
    parser.add_argument("--max-batches", type=int, help="stop after this many batches per day")
    args = parser.parse_args()

    log = get_logger("classify")
    if not args.model or not args.provider:
        parser.error("no model/provider: freeze them in config.py after the pilot, "
                     "or pass --model and --provider")
    yesterday = (date.fromisoformat(utc_today()) - timedelta(days=1)).isoformat()
    if args.day:
        days = [args.day]
    else:
        first = args.first or DAILY_START
        if not first:
            parser.error("DAILY_START is not set in config.py; pass --day or --from")
        days = list(day_range(first, args.last or yesterday))

    from dotenv import load_dotenv

    load_dotenv(HERE / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("OPENROUTER_API_KEY is not set")
    prompt = args.prompt.read_text(encoding="utf-8")
    version = prompt_version(args.prompt.stem.split("_")[-1], prompt)
    send = openrouter_sender(api_key)

    for day in days:
        if not (SELECTED_DIR / args.source / f"{day}.jsonl").exists():
            log.warning("%s %s: not selected yet, skipped", args.source, day)
            continue
        stats = classify_day(args.source, day, SELECTED_DIR, LABELS_DIR, args.model,
                             args.provider, prompt, version, send,
                             max_batches=args.max_batches, log=log)
        log.info("%s %s %s %s: %s", args.source, day, args.model, version, stats)
        if stats["reasoning_tokens"]:
            log.warning("reasoning tokens were used: is reasoning really off?")


if __name__ == "__main__":
    main()
