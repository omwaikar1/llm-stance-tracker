"""F.4: draw posts for extra hand labels, from posts the model marked as about a lab.

Why: the P2 validation had few about-lab posts (kappa 0.19-0.40 there). RQ1-3 use only
about-lab posts, so we check the model on exactly those, with the same number of posts in every
cell of platform x lab x the model's stance. Each cell's real size is kept so the results can be
weighted back to the real mix later (F.5).
"""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

LABS = ("openai", "anthropic")
PREFIX = 25  # characters of normalized text compared, as in the P2 sampler


def fingerprint(text):
    """Start of the text, lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())[:PREFIX]


def _group(row):
    """Posts by the same author (4chan: in the same thread) are not independent."""
    who = row.get("thread") if row["source"] == "4chan" else row.get("author")
    return f"{row['source']}:{who or row['post_id']}"


def draw_about_lab(rows, per_cell, seed, exclude_ids=(), exclude_prints=(), strict=True):
    """per_cell posts from each (platform, lab, model stance) cell; one list, cells rarest first.

    A post about both labs sits in two cells but is drawn once. Rarest cells pick first so a
    shared post cannot starve a small cell. strict=False returns short cells as they are.
    """
    cells = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["post_id"]):  # fixed order: seed decides, not input
        for lab in LABS:
            if row[lab] != "not_about":
                cells[(row["source"], lab, row[lab])].append(row)

    rng = random.Random(seed)
    used_ids, used_groups = set(exclude_ids), set()
    used_prints = set(exclude_prints)
    picked = []
    for key in sorted(cells, key=lambda k: (len(cells[k]), k)):
        _, lab, stance = key
        members = list(cells[key])
        rng.shuffle(members)
        size = sum(r.get("weight", 1.0) for r in cells[key])  # the whole cell, not what is left
        got = 0
        for row in members:
            print_ = fingerprint(row.get("text") or row.get("context"))
            if row["post_id"] in used_ids or _group(row) in used_groups or print_ in used_prints:
                continue
            used_ids.add(row["post_id"])
            used_groups.add(_group(row))
            used_prints.add(print_)
            picked.append(
                {
                    **row,
                    "lab": lab,
                    "model_stance": stance,
                    "cell_size": size,
                    "cell_count": len(cells[key]),
                }
            )
            got += 1
            if got == per_cell:
                break
        if got < per_cell and strict:
            raise ValueError(f"cell {key}: only {got} posts available, need {per_cell}")
    return picked


def split_for_annotators(items, annotators, overlap, seed):
    """Everyone labels a shared slice (to measure agreement); the rest is dealt out evenly."""
    pool = list(items)
    random.Random(seed).shuffle(pool)
    n_shared = round(len(pool) * overlap)
    shared, rest = pool[:n_shared], pool[n_shared:]
    return {a: sorted(shared + rest[i :: len(annotators)]) for i, a in enumerate(annotators)}


SHEET_COLUMNS = ["item", "platform", "text", "context", "openai", "anthropic", "notes"]
KEY_COLUMNS = [
    "item",
    "post_id",
    "source",
    "lab",
    "model_stance",
    "model_openai",
    "model_anthropic",
    "cell_size",
    "cell_count",
    "weight",
    "day",
    "annotators",
]


FORMULA_TRIGGERS = ("=", "+", "-", "@", "\t", "\r")


def _neutralise(value):
    """Posts are untrusted: a cell starting with = + - @ would run as a formula in a spreadsheet."""
    if isinstance(value, str) and value.startswith(FORMULA_TRIGGERS):
        return "'" + value
    return value


def _write_csv(path, columns, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:  # "x": fail if the file exists
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(picked, out_dir, annotators, overlap, seed):
    """Blind sheet per annotator (no model labels) plus key.csv (model label, cell sizes, who)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("*.csv")):
        raise FileExistsError(f"{out_dir} already has a draw; it is never redrawn")
    rows = list(picked)
    random.Random(seed).shuffle(rows)  # mix platforms and labs so nobody labels in blocks
    rows = [
        {
            **r,
            "item": i,
            "platform": r["source"],
            "model_openai": r["openai"],
            "model_anthropic": r["anthropic"],  # key only
            "openai": "",
            "anthropic": "",
        }  # the annotator fills these in, blind
        for i, r in enumerate(rows, 1)
    ]
    shares = split_for_annotators([r["item"] for r in rows], annotators, overlap, seed)
    for r in rows:
        r["annotators"] = " ".join(sorted(a for a in annotators if r["item"] in shares[a]))
    _write_csv(out_dir / "key.csv", KEY_COLUMNS, rows)
    for a in annotators:
        mine = [r for r in rows if r["item"] in shares[a]]
        safe = [
            {k: _neutralise(v) for k, v in r.items()} for r in mine
        ]  # sheets are opened by humans
        _write_csv(out_dir / f"sheet_{a}.csv", SHEET_COLUMNS, safe)


SEED = 515
ANNOTATORS = ("om", "atharva", "sam")
EXAMPLE = re.compile(r'^- "(.+?)" ->', re.MULTILINE | re.DOTALL)  # few-shot examples in the prompt


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _earlier_labelled(validation_dir, prompt):
    """Post ids and text fingerprints that must not be drawn again: P2's 40 + 150 and the prompt."""
    ids, prints = set(), {fingerprint(q) for q in EXAMPLE.findall(prompt)}
    for key in ("calibration_key.csv", "validation_key.csv"):
        ids |= {r["post_id"] for r in _read_csv(validation_dir / key)}
    for sheet in ("calibration_sheet.csv", "validation_sheet_om.csv"):
        prints |= {
            fingerprint(r["text"] or r["context"]) for r in _read_csv(validation_dir / sheet)
        }
    return ids, prints


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--snapshot", required=True, help="folder with bluesky/4chan/youtube.jsonl")
    parser.add_argument("--validation", required=True, help="P2 validation folder (earlier draws)")
    parser.add_argument("--prompt", required=True, help="P2 prompt_v1.txt")
    parser.add_argument("--out", required=True, help="new folder; must not hold a draw already")
    parser.add_argument("--per-cell", type=int, default=17)
    parser.add_argument("--overlap", type=float, default=0.2)
    args = parser.parse_args()

    rows = []
    for source in ("bluesky", "4chan", "youtube"):
        with open(Path(args.snapshot) / f"{source}.jsonl", encoding="utf-8") as f:
            rows += [{**r, "source": source} for r in map(json.loads, f)]
    ids, prints = _earlier_labelled(Path(args.validation), Path(args.prompt).read_text("utf-8"))
    picked = draw_about_lab(rows, args.per_cell, SEED, exclude_ids=ids, exclude_prints=prints)
    write_outputs(picked, Path(args.out), ANNOTATORS, args.overlap, SEED)
    print(f"{len(picked)} posts drawn -> {args.out}")


if __name__ == "__main__":
    main()
