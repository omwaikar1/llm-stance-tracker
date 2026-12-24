"""Draw the posts we label by hand (run once, before calibration).

- 40 calibration posts: Om + Atharva label them together; used to pick the
  model and tune the prompt
- 150 validation posts: 50 per platform (4chan: 25 matched + 25 random), each
  annotator labels them alone; used only to measure the frozen model

Both come from the posts the daily run labels (~/p2_data/selected), days
Sep 28 to Oct 30. One seeded shuffle per group: calibration takes the first
posts, validation the next, so the two sets never overlap. Posts that repeat an
earlier drawn text or a prompt example are skipped.

Writes to ~/p2_data/validation/ (never overwrites):
  calibration_sheet.csv, validation_sheet_om.csv, validation_sheet_atharva.csv
    blind: item, platform, text, context + empty label columns
  calibration_key.csv, validation_key.csv
    item -> post_id, source, stratum, weight, day (not for annotators)

  uv run sample_validation.py
"""

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from config import P2_DIR, PROMPT_FILE, SELECTED_DIR, read_jsonl

FIRST_DAY, LAST_DAY = "2026-09-28", "2026-10-30"
SEED = 415
PREFIX = 25  # characters of normalized text compared (prompt examples are abridged)
CALIBRATION = {("bluesky", "all"): 14, ("youtube", "all"): 13,
               ("4chan", "matched"): 7, ("4chan", "random"): 6}
VALIDATION = {("bluesky", "all"): 50, ("youtube", "all"): 50,
              ("4chan", "matched"): 25, ("4chan", "random"): 25}
ANNOTATORS = ("om", "atharva")
SHEET_COLUMNS = ["item", "platform", "text", "context", "openai", "anthropic", "toxic", "notes"]
KEY_COLUMNS = ["item", "post_id", "source", "stratum", "weight", "day"]
EXAMPLE = re.compile(r'^- "(.+?)" ->', re.MULTILINE | re.DOTALL)


def fingerprint(text):
    """Start of the text, lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())[:PREFIX]


def example_fingerprints(prompt):
    return {fingerprint(quote) for quote in EXAMPLE.findall(prompt)}


def load_pool(selected_dir, first_day, last_day):
    """(source, stratum) -> selected rows from first_day..last_day, each with its day."""
    pool = defaultdict(list)
    for path in sorted(selected_dir.glob("*/*.jsonl")):
        day = path.stem
        if not first_day <= day <= last_day:
            continue
        for row in read_jsonl(path):
            if row:
                pool[(row["source"], row["stratum"])].append({**row, "day": day})
    return pool


def draw(pool, plans, seed, skip):
    """One list of rows per plan ({(source, stratum): count}), in plan order.

    Each group is shuffled once; every plan takes the next unused posts.
    """
    rng = random.Random(seed)
    queues = {}
    for group in sorted(pool):
        rows = sorted(pool[group], key=lambda r: r["post_id"])  # fixed order before shuffle
        rng.shuffle(rows)
        queues[group] = iter(rows)
    used = set(skip)
    out = []
    for plan in plans:
        picked = []
        for group, count in plan.items():
            got = 0
            for row in queues.get(group, iter(())):
                key = fingerprint(row["text"] or row["context"])
                if key in used:
                    continue
                used.add(key)
                picked.append(row)
                got += 1
                if got == count:
                    break
            if got < count:
                raise ValueError(f"{group}: only {got} posts available, need {count}")
        out.append(picked)
    return out


def neutralise(row):
    """Post text is untrusted: a cell starting with = + - @ would run as a spreadsheet formula."""
    triggers = ("=", "+", "-", "@", "\t", "\r")
    return {k: "'" + v if k in ("text", "context") and str(v).startswith(triggers) else v
            for k, v in row.items()}


def write_csv(path, columns, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:  # "x": fail if it exists
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(map(neutralise, rows))


def main_draw(selected_dir, out_dir, prompt, plans, seed):
    names = ["calibration", "validation"]
    sheets = ["calibration_sheet.csv"] + [f"validation_sheet_{a}.csv" for a in ANNOTATORS]
    targets = sheets + [f"{n}_key.csv" for n in names]
    if any((out_dir / t).exists() for t in targets):
        raise FileExistsError(f"{out_dir} already has a draw; it is never redrawn")

    pool = load_pool(selected_dir, FIRST_DAY, LAST_DAY)
    sets = draw(pool, plans, seed, example_fingerprints(prompt))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for name, rows in zip(names, sets, strict=True):
        rng.shuffle(rows)  # mix platforms, so annotators don't label in blocks
        rows = [{**r, "item": i, "platform": r["source"]} for i, r in enumerate(rows, 1)]
        write_csv(out_dir / f"{name}_key.csv", KEY_COLUMNS, rows)
        files = ["calibration_sheet.csv"] if name == "calibration" else sheets[1:]
        for sheet in files:
            write_csv(out_dir / sheet, SHEET_COLUMNS, rows)
    return [len(s) for s in sets]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(P2_DIR / "validation"))
    args = parser.parse_args()
    sizes = main_draw(SELECTED_DIR, Path(args.out), PROMPT_FILE.read_text(encoding="utf-8"),
                      [CALIBRATION, VALIDATION], SEED)
    print(f"calibration {sizes[0]}, validation {sizes[1]} -> {args.out}")


if __name__ == "__main__":
    main()
