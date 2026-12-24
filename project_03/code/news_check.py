"""RQ2 step 2: a spike counts as an event only if a dated news source confirms it.

news_check.csv is filled in by hand, one row per spike, without looking at any stance. A source
must be published on the spike day or the day before (days are UTC, news is dated locally).
Every spike needs a decision before rq2.py runs:

  confirmed=yes  needs headline, outlet, published (YYYY-MM-DD), url, about, checked_by
  confirmed=no   needs checked_by and a note saying what was searched; the spike is dropped
"""

import csv
from datetime import date

COLUMNS = [
    "spike_day",
    "confirmed",
    "about",
    "headline",
    "outlet",
    "published",
    "url",
    "checked_by",
    "note",
]
ABOUT = ("openai", "anthropic", "both")
MAX_LEAD_DAYS = 1


class NewsCheckError(ValueError):
    pass


def _problem(row):
    """What is wrong with one row, or None."""
    if not row["checked_by"]:
        return "checked_by is empty"
    if row["confirmed"] == "no":
        return None if row["note"] else "a dropped spike needs a note"
    if row["confirmed"] != "yes":
        return "confirmed must be yes or no"
    empty = [c for c in ("headline", "outlet", "published", "url") if not row[c]]
    if empty:
        return f"{', '.join(empty)} is empty"
    if row["about"] not in ABOUT:
        return f"about must be one of {', '.join(ABOUT)}"
    if not row["url"].startswith(("http://", "https://")):
        return "url is not a link"
    try:
        lead = (date.fromisoformat(row["spike_day"]) - date.fromisoformat(row["published"])).days
    except ValueError:
        return "published must be YYYY-MM-DD"
    if not 0 <= lead <= MAX_LEAD_DAYS:
        return f"published {row['published']} is not on the spike day or the day before"
    return None


def confirmed_days(path, spike_days):
    """Spike days a news source confirms. Raises if any spike is undecided or badly sourced."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    wanted = {d.isoformat() for d in spike_days}
    listed = [r["spike_day"] for r in rows]
    problems = [f"{d}: no row" for d in sorted(wanted - set(listed))]
    problems += [f"{d}: not a detected spike" for d in sorted(set(listed) - wanted)]
    problems += [f"{d}: listed twice" for d in sorted({d for d in listed if listed.count(d) > 1})]
    problems += [f"{r['spike_day']}: {p}" for r in rows if (p := _problem(r))]
    if problems:
        raise NewsCheckError(f"{path} is not finished:\n  " + "\n  ".join(problems))
    return sorted(date.fromisoformat(r["spike_day"]) for r in rows if r["confirmed"] == "yes")
