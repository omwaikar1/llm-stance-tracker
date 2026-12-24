"""Turn one day of raw collector JSONL into clean JSONL.

Reads ~/collector_data/<source>/ (never changes it) and writes
~/p2_data/clean/<source>/YYYY-MM-DD.jsonl with one shared format for all
platforms: post_id, source, created_at, collected_at, author, thread, is_reply,
text, context, matched_terms, lang, mode. Removes duplicates.

- Bluesky: posts_*.jsonl + backfill_*.jsonl; context = link-card title
- 4chan: threads_*.jsonl, one archived thread per line -> one row per post; no context
- YouTube: comments_*.jsonl; context = video title from videos_*.jsonl

A day is the UTC collection day of the raw file. Only finished days (before
today) are processed, and a day whose clean file exists is done: the file is
written in one go (tmp + rename), so it is never half there.

  uv run transform.py --source bluesky            # every finished day not done yet
  uv run transform.py --source bluesky --day 2026-10-20 --redo
"""

import argparse
import html
import re
from datetime import UTC, datetime
from pathlib import Path

from config import (
    CLEAN_DIR,
    RAW_DIRS,
    get_logger,
    matched_terms,
    read_jsonl,
    utc_today,
    write_jsonl_atomic,
)

DAY_IN_NAME = re.compile(r"_(\d{4}-\d{2}-\d{2})\.jsonl$")
RAW_PREFIXES = {"bluesky": ("posts", "backfill"), "4chan": ("threads",), "youtube": ("comments",)}
QUOTELINK = re.compile(r"<a [^>]*class=\"quotelink\"[^>]*>.*?</a>")  # >>123 reply links
LINE_BREAK = re.compile(r"<br\s*/?>")
TAG = re.compile(r"<[^>]+>")


def lingua_detector():
    """Return detect(text) -> ISO 639-1 code or None, using Lingua over all languages."""
    from lingua import LanguageDetectorBuilder  # slow import; tests use a fake

    detector = LanguageDetectorBuilder.from_all_languages().build()

    def detect(text):
        if not text or not text.strip():
            return None
        language = detector.detect_language_of(text)
        return language.iso_code_639_1.name.lower() if language else None

    return detect


def link_card_title(raw):
    """Title of the post's link card (plain, or next to a quoted post), else ''."""
    embed = raw.get("embed") or {}
    if embed.get("$type", "").startswith("app.bsky.embed.recordWithMedia"):
        embed = embed.get("media") or {}
    return ((embed.get("external") or {}).get("title") or "").strip()


def clean_bluesky(row, detect):
    raw = row["raw"]
    record = raw.get("record") or {}
    text = record.get("text") or ""
    context = link_card_title(raw)
    reply_root = ((record.get("reply") or {}).get("root") or {}).get("uri")
    return {
        "post_id": raw["uri"],
        "source": "bluesky",
        "created_at": record.get("createdAt"),
        "collected_at": row.get("fetched_at"),
        "author": (raw.get("author") or {}).get("did"),
        "thread": reply_root or raw["uri"],
        "is_reply": reply_root is not None,
        "text": text,
        "context": context,
        "matched_terms": matched_terms(text),  # recomputed: early records lack the field
        "lang": detect(text) if text.strip() else detect(context),
        "mode": row.get("mode", "live"),  # early records predate the field; all were live
    }


def chan_text(com):
    """4chan comment HTML -> plain text. Reply links (>>123) are dropped; greentext kept."""
    text = LINE_BREAK.sub("\n", com or "")
    text = TAG.sub("", QUOTELINK.sub("", text))
    return html.unescape(text).strip()


def clean_4chan_thread(row, detect):
    """One archived thread -> one clean row per post (opening post first)."""
    board = row.get("board", "g")
    thread = f"{board}/{row['thread_id']}"
    out = []
    for post in row["raw"]["posts"]:
        text = chan_text(post.get("com"))
        out.append({
            "post_id": f"{board}/{post['no']}",
            "source": "4chan",
            "created_at": datetime.fromtimestamp(post["time"], UTC).isoformat(),
            "collected_at": row.get("fetched_at"),
            "author": post.get("trip"),  # /g/ is anonymous; a tripcode is the only stable ID
            "thread": thread,
            "is_reply": post.get("resto", 0) != 0,
            "text": text,
            "context": "",
            "matched_terms": matched_terms(text),
            "lang": detect(text),
            "mode": "live",
        })
    return out


def video_titles(raw_dir, day):
    """video_id -> title from every videos_*.jsonl up to and including day."""
    titles = {}
    for path in sorted(Path(raw_dir).glob("videos_*.jsonl")):
        if path.stem.removeprefix("videos_") > day:
            continue
        for row in read_jsonl(path):
            if row:
                titles[row["video_id"]] = ((row["raw"].get("snippet") or {}).get("title")
                                           or "").strip()
    return titles


def clean_youtube(row, detect, titles):
    snippet = row["raw"]["snippet"]
    comment = (snippet.get("topLevelComment") or {}).get("snippet") or snippet
    text = comment.get("textOriginal") or ""  # textDisplay is HTML-escaped
    return {
        "post_id": row["comment_id"],
        "source": "youtube",
        "created_at": comment.get("publishedAt"),
        "collected_at": row.get("fetched_at"),
        "author": (comment.get("authorChannelId") or {}).get("value"),
        "thread": row["video_id"],
        "is_reply": row.get("record_type") != "top_level_comment",
        "text": text,
        "context": titles.get(row["video_id"], ""),
        "matched_terms": matched_terms(text),
        "lang": detect(text),
        "mode": "live",
    }


# Each cleaner turns one raw line into a list of clean rows. `extra` is the
# day's lookup table (YouTube video titles), or None.
CLEANERS = {
    "bluesky": lambda row, detect, extra: [clean_bluesky(row, detect)],
    "4chan": lambda row, detect, extra: clean_4chan_thread(row, detect),
    "youtube": lambda row, detect, extra: [clean_youtube(row, detect, extra)],
}


def raw_files(source, day, raw_dir):
    return [raw_dir / f"{prefix}_{day}.jsonl" for prefix in RAW_PREFIXES[source]
            if (raw_dir / f"{prefix}_{day}.jsonl").exists()]


def transform_day(source, day, raw_dir, clean_dir, detect):
    """Clean one UTC day of one source. Returns counts for the log."""
    clean = CLEANERS[source]
    extra = video_titles(raw_dir, day) if source == "youtube" else None
    stats = {"read": 0, "written": 0, "duplicates": 0, "bad_lines": 0}
    rows, seen = [], set()
    for path in raw_files(source, day, raw_dir):
        for row in read_jsonl(path):
            stats["read"] += 1
            if row is None:
                stats["bad_lines"] += 1
                continue
            for out in clean(row, detect, extra):
                if out["post_id"] in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(out["post_id"])
                rows.append(out)
    write_jsonl_atomic(clean_dir / source / f"{day}.jsonl", rows)
    stats["written"] = len(rows)
    return stats


def pending_days(source, raw_dir, clean_dir, today=None):
    """Finished raw days (before today, UTC) that have no clean file yet."""
    today = today or utc_today()
    days = {m.group(1) for p in Path(raw_dir).glob("*.jsonl")
            if (m := DAY_IN_NAME.search(p.name))}
    return sorted(d for d in days
                  if d < today and not (clean_dir / source / f"{d}.jsonl").exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True, choices=sorted(RAW_DIRS))
    parser.add_argument("--day", help="one UTC day, YYYY-MM-DD (default: all pending)")
    parser.add_argument("--redo", action="store_true", help="rebuild --day even if done")
    args = parser.parse_args()

    log = get_logger("transform")
    raw_dir = RAW_DIRS[args.source]
    if args.day:
        done = (CLEAN_DIR / args.source / f"{args.day}.jsonl").exists()
        days = [] if done and not args.redo else [args.day]
    else:
        days = pending_days(args.source, raw_dir, CLEAN_DIR)
    if not days:
        log.info("%s: nothing to do", args.source)
        return
    detect = lingua_detector()
    for day in days:
        stats = transform_day(args.source, day, raw_dir, CLEAN_DIR, detect)
        log.info("%s %s: %s", args.source, day, stats)


if __name__ == "__main__":
    main()
