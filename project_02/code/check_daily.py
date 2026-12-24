"""Check that the daily cron job is keeping up, so the record has no missing days.

For every source and UTC day from --from (default: the snapshot's first day) to
yesterday, reports whether the day is cleaned, selected and fully labelled by the
frozen model + prompt, and lists the days that are not. For each day it also gives
the share of English posts that were classified (selected / clean English): on Bluesky
and YouTube that is every English post, and on 4chan it is the matched posts plus the
random 1,000. The per-day numbers go to --csv if given. It ends with the last lines of
the cron log and how many warnings and errors the logs contain.

Exit status 1 if any day is missing or unfinished, so it can be run from cron or by hand.

  uv run check_daily.py                                  # on the VM
  uv run check_daily.py --csv ../report/classified_per_day.csv
"""

import argparse
import csv
import sys
from datetime import date, timedelta

from classify import day_range
from config import (
    CLEAN_DIR,
    LABELS_DIR,
    LOG_DIR,
    MODEL,
    SELECTED_DIR,
    read_jsonl,
    utc_today,
)
from snapshot import FIRST_DAY, SOURCES, current_prompt_version

CRON_LOG = LOG_DIR / "daily_cron.out"


def count(path, keep=lambda r: True):
    """Rows in a JSONL file that pass keep(), or None if the file does not exist."""
    if not path.exists():
        return None
    return sum(1 for r in read_jsonl(path) if r and keep(r))


def day_status(source, day, model, version, clean_dir=CLEAN_DIR, selected_dir=SELECTED_DIR,
               labels_dir=LABELS_DIR):
    clean_en = count(clean_dir / source / f"{day}.jsonl", lambda r: r.get("lang") == "en")
    selected = count(selected_dir / source / f"{day}.jsonl")
    labelled = None
    path = labels_dir / source / f"{day}.jsonl"
    if path.exists():  # distinct posts labelled by this model + prompt
        labelled = len({r["post_id"] for r in read_jsonl(path)
                        if r and r.get("model") == model and r.get("prompt_version") == version})
    if clean_en is None:
        state = "not cleaned"
    elif selected is None:
        state = "not selected"
    elif not labelled or labelled < selected:
        state = f"labelled {labelled or 0}/{selected}"
    else:
        state = "ok"
    return {"source": source, "day": day, "clean_en": clean_en, "selected": selected,
            "labelled": labelled, "classified_share": (labelled / clean_en
                                                       if clean_en and labelled else 0.0),
            "state": state}


def log_summary(log_dir=LOG_DIR, tail=8):
    lines = []
    cron_log = log_dir / CRON_LOG.name
    if cron_log.exists():
        lines = cron_log.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
    warnings = errors = 0
    for path in log_dir.glob("*.log"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            warnings += " WARNING " in line
            errors += " ERROR " in line
    return lines, warnings, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from", dest="first", default=FIRST_DAY)
    parser.add_argument("--to", dest="last",
                        default=(date.fromisoformat(utc_today()) - timedelta(days=1)).isoformat())
    parser.add_argument("--csv", help="write the per-day numbers here")
    args = parser.parse_args()

    version = current_prompt_version()
    rows = [day_status(s, d, MODEL, version) for s in SOURCES
            for d in day_range(args.first, args.last)]
    bad = [r for r in rows if r["state"] != "ok"]

    print(f"{args.first} .. {args.last}, model {MODEL}, prompt {version}")
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        ok = [r for r in mine if r["state"] == "ok"]
        share = (sum(r["classified_share"] for r in ok) / len(ok)) if ok else 0.0
        print(f"  {source:8} {len(ok):>3}/{len(mine)} days complete, "
              f"mean share of English posts classified {share:.1%}")
    for r in bad:
        print(f"  MISSING {r['source']:8} {r['day']}: {r['state']}")

    lines, warnings, errors = log_summary()
    print(f"\nlogs: {warnings} warnings, {errors} errors; last lines of {CRON_LOG}:")
    for line in lines or ["  (no cron log found: is the cron job installed? crontab -l)"]:
        print("  " + line)

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
