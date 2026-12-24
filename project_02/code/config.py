"""Shared settings for the Project 2 pipeline.

- paths: raw collector data (read-only) and ~/p2_data (pipeline output)
- the six search terms and the word-boundary rule from Project 1
- which term belongs to which lab (OpenAI or Anthropic)
- small helpers every stage uses: UTC dates, JSONL read/write, logging

Override the locations with COLLECTOR_DATA_DIR / P2_DATA_DIR (used for testing).
"""

import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

COLLECTOR_DIR = Path(os.environ.get("COLLECTOR_DATA_DIR", Path.home() / "collector_data"))
P2_DIR = Path(os.environ.get("P2_DATA_DIR", Path.home() / "p2_data"))
CLEAN_DIR = P2_DIR / "clean"
SELECTED_DIR = P2_DIR / "selected"
LABELS_DIR = P2_DIR / "labels"
LOG_DIR = P2_DIR / "logs"

# Where each source's raw files live. 4chan and YouTube are read in place from
# the teammates' collectors (read-only access, plan step 2.1).
RAW_DIRS = {
    "bluesky": COLLECTOR_DIR / "bluesky",
    "4chan": Path(os.environ.get("FOURCHAN_DATA_DIR", "/home/atupe2/collector_data/4chan")),
    "youtube": Path(os.environ.get("YOUTUBE_DATA_DIR", "/home/snavale2/collector_data/youtube")),
}

# Same terms and relevance rule as project_01/code/collect_bluesky.py
TERMS = ("OpenAI", "Anthropic", "ChatGPT", "Claude", "Sam Altman", "Dario Amodei")
TERM_PATTERNS = {
    term: re.compile(r"\b" + r"\s+".join(map(re.escape, term.split())) + r"\b", re.IGNORECASE)
    for term in TERMS
}
LAB_OF_TERM = {
    "OpenAI": "openai", "ChatGPT": "openai", "Sam Altman": "openai",
    "Anthropic": "anthropic", "Claude": "anthropic", "Dario Amodei": "anthropic",
}

# How figures and tables spell the labs and platforms (not str.capitalize(): "Openai").
LAB_NAME = {"openai": "OpenAI", "anthropic": "Anthropic"}
SOURCE_NAME = {"bluesky": "Bluesky", "4chan": "4chan", "youtube": "YouTube"}


def matched_terms(text):
    """Terms the text contains (case-insensitive, whole words), in TERMS order."""
    text = text or ""
    return [term for term, pattern in TERM_PATTERNS.items() if pattern.search(text)]


def labs_of(terms):
    """Labs named by a list of terms, each once, in order."""
    return list(dict.fromkeys(LAB_OF_TERM[t] for t in terms))


def utc_today():
    return datetime.now(UTC).strftime("%Y-%m-%d")


def utc_now_iso():
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_jsonl(path):
    """Yield one dict per line. Bad lines are skipped and yielded as None."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def write_jsonl_atomic(path, rows):
    """Write all rows to path.tmp, then rename: readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def get_logger(name):
    """Log to ~/p2_data/logs/<name>.log and to the terminal, times in UTC."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    fmt.converter = time.gmtime
    for handler in (logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

# The four candidates from the proposal (LLM_PLAN.md, "Model choice"): model ID ->
# the one provider endpoint we pin it to. Prices match LLM_PLAN.md (checked Oct 28-29).
# The pilot (plan step 2.8) runs all four on the 40 calibration posts and freezes one.
CANDIDATES = {
    "google/gemma-4-31b-it": "deepinfra/fp8",  # $0.20 / $0.40 per M tokens
    "mistralai/mistral-small-2603": "mistral",  # $0.15 / $0.60, Mistral's own API
    "deepseek/deepseek-v4.1-flash": "deepinfra/fp8",  # $0.14 / $0.42
    "meta-llama/llama-3.3-70b-instruct": "deepinfra/turbo",  # $0.10 / $0.32, baseline, fp8
}

# Frozen classifier settings, chosen by the model pilot (plan step 2.8, pilot.py);
# classify.py refuses to run the daily job while MODEL or PROVIDER is None.
MODEL = "meta-llama/llama-3.3-70b-instruct"  # pilot 2026-11-05: mean kappa 0.741, cheapest
PROVIDER = "deepinfra/turbo"  # pinned; tested in the pilot
PROMPT_FILE = Path(__file__).resolve().parent / "prompt_v1.txt"  # frozen as v1-fbe80d9b
DAILY_START = "2026-11-04"  # first UTC day the cron job labels; earlier days are the backlog
