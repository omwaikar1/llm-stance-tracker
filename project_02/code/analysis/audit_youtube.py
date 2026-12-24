import json
import random
from pathlib import Path

HOME = Path.home()
RAW = HOME / "collector_data/youtube"
CLEAN = HOME / "p2_data/clean/youtube"

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

# Build raw comment lookup
raw_comments = {}

for path in sorted(RAW.glob("comments_*.jsonl")):
    for row in load_jsonl(path):
        cid = row.get("comment_id")
        if cid:
            raw_comments[cid] = row

# Build raw video-title lookup
video_titles = {}

for path in sorted(RAW.glob("videos_*.jsonl")):
    for row in load_jsonl(path):
        vid = row.get("video_id")
        title = ((row.get("raw") or {}).get("snippet") or {}).get("title")
        if vid and title:
            video_titles[vid] = title.strip()

# Load cleaned comments
cleaned = []

for path in sorted(CLEAN.glob("*.jsonl")):
    cleaned.extend(load_jsonl(path))

# Reproducible sample
sample = random.Random(20261030).sample(cleaned, min(20, len(cleaned)))

failures = []

for i, clean in enumerate(sample, 1):
    cid = clean["post_id"]
    raw = raw_comments.get(cid)

    if raw is None:
        failures.append((cid, "Raw comment missing"))
        continue

    snippet = (
        ((raw.get("raw") or {}).get("snippet") or {})
        .get("topLevelComment", {})
        .get("snippet", {})
    )

    checks = {
        "post_id": clean["post_id"] == raw.get("comment_id"),
        "text": clean["text"] == (snippet.get("textOriginal") or ""),
        "author": clean.get("author") == snippet.get("authorDisplayName"),
        "created_at": clean.get("created_at") == snippet.get("publishedAt"),
        "thread": clean.get("thread") == raw.get("video_id"),
        "context": clean.get("context") == video_titles.get(raw.get("video_id"), ""),
        "source": clean.get("source") == "youtube",
    }

    failed = [field for field, passed in checks.items() if not passed]

    if failed:
        failures.append((cid, failed))

    print(
        f"{i:02d}. {'PASS' if not failed else 'FAIL'} "
        f"{cid} "
        f"{', '.join(failed) if failed else ''}"
    )

print("\nYOUTUBE AUDIT SUMMARY")
print("Sampled:", len(sample))
print("Passed:", len(sample) - len(failures))
print("Failed:", len(failures))
print("Failure details:", failures)
