"""Pick the posts the model labels for one day (about 6,150 across sources).

- Bluesky: every English post (stratum "all", weight 1)
- YouTube: every English comment (stratum "all", weight 1)
- 4chan: every English post matching our terms (stratum "matched", weight 1)
  plus a random 1,000 other English posts (stratum "random", weight = other
  English posts that day / 1,000), seeded by the date so a rerun picks the same

Writes ~/p2_data/selected/<source>/YYYY-MM-DD.jsonl with only what the model
needs (text, context) plus the stratum and its weight for 4chan estimates.
A day whose selected file exists is done.

  uv run select_posts.py --source bluesky            # every cleaned day not done yet
"""

import argparse
import random

from config import CLEAN_DIR, SELECTED_DIR, get_logger, read_jsonl, write_jsonl_atomic


def as_selected(row, stratum="all", weight=1.0):
    return {"post_id": row["post_id"], "source": row["source"], "stratum": stratum,
            "weight": weight, "text": row["text"], "context": row["context"]}


RANDOM_PER_DAY = 1000  # 4chan stratum 2, from the proposal


def select_all_english(rows, day=None):
    return [as_selected(r) for r in rows if r.get("lang") == "en"]


def select_4chan(rows, day):
    english = [r for r in rows if r.get("lang") == "en"]
    matched = [r for r in english if r.get("matched_terms")]
    others = [r for r in english if not r.get("matched_terms")]
    k = min(RANDOM_PER_DAY, len(others))
    # str seed: same day -> same sample on every machine and rerun
    picked = set(random.Random(f"4chan-{day}").sample(range(len(others)), k))
    weight = len(others) / k if k else 1.0
    return ([as_selected(r, "matched") for r in matched]
            + [as_selected(r, "random", weight) for i, r in enumerate(others) if i in picked])


SELECTORS = {
    "bluesky": select_all_english,
    "4chan": select_4chan,
    "youtube": select_all_english,
}


def select_day(source, day, clean_dir, selected_dir):
    """Select one day of one source. Returns the number of posts selected."""
    rows = [r for r in read_jsonl(clean_dir / source / f"{day}.jsonl") if r]
    chosen = SELECTORS[source](rows, day)
    write_jsonl_atomic(selected_dir / source / f"{day}.jsonl", chosen)
    return len(chosen)


def pending_days(source, clean_dir, selected_dir):
    """Cleaned days that have no selected file yet."""
    return sorted(p.stem for p in (clean_dir / source).glob("*.jsonl")
                  if not (selected_dir / source / p.name).exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True, choices=sorted(SELECTORS))
    parser.add_argument("--day", help="one UTC day, YYYY-MM-DD (default: all pending)")
    args = parser.parse_args()

    log = get_logger("select")
    days = [args.day] if args.day else pending_days(args.source, CLEAN_DIR, SELECTED_DIR)
    for day in days:
        n = select_day(args.source, day, CLEAN_DIR, SELECTED_DIR)
        log.info("%s %s: %d selected", args.source, day, n)
    if not days:
        log.info("%s: nothing to do", args.source)


if __name__ == "__main__":
    main()
