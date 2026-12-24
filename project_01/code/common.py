"""Shared helpers for all three collectors (4chan, Bluesky, YouTube).

- append_jsonl(): save one record as one line of JSON in a daily file
- SeenSet: remembers which IDs are already saved, so restarts never duplicate
- get_logger(): writes to ~/collector_logs/<name>.log and to the terminal

Data and logs live OUTSIDE the git repo. Override the locations with the
COLLECTOR_DATA_DIR / COLLECTOR_LOG_DIR environment variables (used for testing).
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("COLLECTOR_DATA_DIR", Path.home() / "collector_data"))
LOG_DIR = Path(os.environ.get("COLLECTOR_LOG_DIR", Path.home() / "collector_logs"))


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_dir(source):
    """Folder for one source's data, e.g. ~/collector_data/4chan/"""
    path = DATA_DIR / source
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(source, record, prefix="records"):
    """Append one record to <DATA_DIR>/<source>/<prefix>_YYYY-MM-DD.jsonl (UTC date)."""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = source_dir(source) / f"{prefix}_{day}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return path


class SeenSet:
    """On-disk set of IDs, one per line. Call add() only AFTER the record is saved."""

    def __init__(self, source, name="seen_ids.txt"):
        self.path = source_dir(source) / name
        self._ids = set()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self._ids = {line.strip() for line in f if line.strip()}

    def __contains__(self, item_id):
        return str(item_id) in self._ids

    def __len__(self):
        return len(self._ids)

    def add(self, item_id):
        item_id = str(item_id)
        if item_id in self._ids:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(item_id + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._ids.add(item_id)


def get_logger(name):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    fmt.converter = time.gmtime  # log times in UTC, same as the data
    file_handler = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger
