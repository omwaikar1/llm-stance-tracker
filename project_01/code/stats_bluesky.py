"""Print every Bluesky number used in the Project 1 report.

Reads the collector's data files and log, keeps only what had been collected
before --until (fetched_at for records, timestamp for log lines), and prints:
  volume     records, unique URIs, size, posts per UTC day, rates before/after
             the 2 -> 6 term switch, backfill, lab split, relevance flag
  reliability completed 5-minute slots, longest gap, logins/refreshes, errors
  first day  language, replies, links, authors (posts fetched on the first
             UTC day of collection)
  sentiment  VADER on first-day English posts whose text names exactly one lab,
             Mann-Whitney test, and the same with at most 3 posts per author

Usage:
  python stats_bluesky.py                                   # everything so far
  python stats_bluesky.py --until 2026-10-06T15:45:00Z      # the report's snapshot
  python stats_bluesky.py --data ~/bluesky-vm-backup --log ~/bluesky-vm-backup/bluesky.log
"""

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scipy.stats import mannwhitneyu, norm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from collect_bluesky import TERM_PATTERNS
from plot_bluesky import LAB_OF

SWITCH = datetime(2026, 10, 6, 1, 50, tzinfo=timezone.utc)  # first six-term run
SLOT = timedelta(minutes=5)  # cron interval
CAP_PER_AUTHOR = 3
LOG_TIME = "%Y-%m-%d %H:%M:%S"  # VM logs are in UTC


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def load(data_dir, prefix, until):
    """Records from <prefix>_*.jsonl fetched before `until`, plus their size in bytes."""
    records, size = [], 0
    for path in sorted(Path(data_dir).expanduser().glob(f"{prefix}_*.jsonl")):
        if path.stem.split("_")[-1] > until.strftime("%Y-%m-%d"):
            continue  # whole file is after the cutoff
        with path.open("rb") as f:
            for line in f:
                r = json.loads(line)
                if parse_time(r["fetched_at"]) < until:
                    records.append(r)
                    size += len(line)
    return records, size


def per_day(records):
    return Counter(r["fetched_at"][:10] for r in records)


def pct(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def volume(live, backfill, size):
    everything = live + backfill
    uris = {r["uri"] for r in everything}
    print("== Volume")
    print(f"records: {len(everything):,} ({len(live):,} live + {len(backfill):,} backfill)")
    print(f"unique URIs: {len(uris):,} (duplicates: {len(everything) - len(uris):,})")
    print(f"size: {size / 1e6:.0f} MB, {size / len(everything) / 1e3:.1f} KB per record")

    days = per_day(live)
    print("live posts per UTC day:")
    for day in sorted(days):
        print(f"   {day}  {days[day]:6,}")
    full = sorted(days)[1:-1]  # first and last day are partial
    if full:
        low, high = min(full, key=days.get), max(full, key=days.get)
        print(f"full days: lowest {days[low]:,} on {low}, highest {days[high]:,} on {high}")

    start = min(parse_time(r["fetched_at"]) for r in live)
    before = [r for r in live if parse_time(r["fetched_at"]) < SWITCH]
    after = [r for r in live if parse_time(r["fetched_at"]) >= SWITCH]
    two_days = (min(SWITCH, max(parse_time(r["fetched_at"]) for r in live)) - start) / timedelta(days=1)
    print(f"two-term rate: {len(before) / two_days:,.0f} posts/day over {two_days:.1f} days")
    if after:
        hours = (max(parse_time(r["fetched_at"]) for r in after) - SWITCH) / timedelta(hours=1)
        new_terms = sum(r["keyword"] not in ("OpenAI", "Anthropic") for r in after)
        print(f"six-term rate: {len(after) / hours * 24:,.0f} posts/day over {hours:.1f} h "
              f"(added terms alone: {new_terms / hours * 24:,.0f}/day)")
    if backfill:
        print(f"backfill: {len(backfill) / two_days:,.0f} posts/day for the added terms; by term: "
              + ", ".join(f"{t} {n:,}" for t, n in Counter(r["keyword"] for r in backfill).most_common()))

    labs = Counter(LAB_OF[r["keyword"]] for r in everything)
    print(f"by lab (search term): OpenAI {labs['OpenAI']:,}, Anthropic {labs['Anthropic']:,}")
    flagged = [r for r in everything if "relevant" in r]
    print(f"relevance flag: {pct(sum(r['relevant'] for r in flagged), len(flagged))} "
          f"of {len(flagged):,} flagged records match a term in their own text")


def reliability(log_path, until):
    rounds, errors, failed, auth = [], [], 0, Counter()
    backfill_lines = []
    with Path(log_path).expanduser().open(encoding="utf-8") as f:
        for line in f:
            t = datetime.strptime(line[:19], LOG_TIME).replace(tzinfo=timezone.utc)
            if t >= until:
                break
            if "round done" in line:
                took = int(re.search(r"took=(\d+)s", line).group(1))
                rounds.append((t, took))
                auth[re.search(r"auth=(\w+)", line).group(1)] += 1
            elif "failed, will retry" in line:
                errors.append((t, re.search(r"HTTP (\d+)", line).group(1)))
            elif "round FAILED" in line:
                failed += 1
            elif "backfill" in line:
                backfill_lines.append(line.split("] ", 1)[1].strip())

    times = [t for t, _ in rounds]
    span_days = (times[-1] - times[0]) / timedelta(days=1)
    # cron slots: from the first 5-minute mark after the first (manual) run
    # to the last slot that started before the cutoff
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    slots = {(t - epoch) // SLOT for t in times}
    first, last = min(slots) + 1, (until - epoch - timedelta(seconds=1)) // SLOT
    done = sum(1 for s in range(first, last + 1) if s in slots)
    gap = max(b - a for a, b in zip(times, times[1:]))

    print("\n== Reliability (log)")
    print(f"rounds: {len(rounds):,} from {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M} UTC "
          f"({span_days:.1f} days); round FAILED: {failed}")
    print(f"5-minute slots with a completed round: {done:,} of {last - first + 1:,}")
    print(f"longest gap between completed rounds: {gap / timedelta(minutes=1):.1f} min")
    print(f"run time: median {statistics.median(s for _, s in rounds):.0f} s, "
          f"max {max(s for _, s in rounds)} s")
    print(f"auth: {auth['login']} login(s), {auth['refreshed']} refreshes "
          f"({auth['refreshed'] / span_days:.0f}/day), {auth['saved']:,} on the saved token")
    by_hour = Counter(t.strftime("%Y-%m-%d %H:00") for t, _ in errors)
    busiest = max(sum(1 for u, _ in errors if t <= u < t + timedelta(hours=1)) for t, _ in errors) if errors else 0
    print(f"search failures: {len(errors)} (HTTP {', '.join(sorted(set(c for _, c in errors)))}); "
          f"most in any one hour: {busiest}; hours: {dict(by_hour)}")
    for line in backfill_lines:
        print(f"   {line}")


def first_day(live):
    day = min(r["fetched_at"][:10] for r in live)
    posts = [r for r in live if r["fetched_at"][:10] == day]
    records = [r["raw"]["record"] for r in posts]
    n = len(posts)
    authors = Counter(r["raw"]["author"]["did"] for r in posts)
    top10 = sum(c for _, c in authors.most_common(10))
    print(f"\n== First UTC day ({day}, {n:,} live posts)")
    print(f"English tag: {pct(sum('en' in (r.get('langs') or []) for r in records), n)}, "
          f"no language tag: {pct(sum(not r.get('langs') for r in records), n)}")
    print(f"replies: {pct(sum('reply' in r for r in records), n)}, "
          f"link card: {pct(sum(r.get('embed', {}).get('$type') == 'app.bsky.embed.external' for r in records), n)}")
    print(f"authors: {len(authors):,}; top 10 wrote {pct(top10, n)} of posts")
    return posts


def lab_named(text):
    """'OpenAI' or 'Anthropic' if the text names exactly one lab's terms, else None."""
    labs = {LAB_OF[t] for t, pattern in TERM_PATTERNS.items() if pattern.search(text)}
    return labs.pop() if len(labs) == 1 else None


def compare(scores):
    o, a = scores["OpenAI"], scores["Anthropic"]
    p = mannwhitneyu(a, o).pvalue
    # effect size r = z / sqrt(N), z from the two-sided p-value
    r = norm.isf(p / 2) / math.sqrt(len(o) + len(a))
    neg = lambda xs: pct(sum(x <= -0.05 for x in xs), len(xs))
    print(f"   n={len(o) + len(a):,} (OpenAI {len(o):,}, Anthropic {len(a):,})")
    print(f"   mean compound: Anthropic {statistics.mean(a):+.3f}, OpenAI {statistics.mean(o):+.3f}; "
          f"negative: Anthropic {neg(a)}, OpenAI {neg(o)}")
    print(f"   Mann-Whitney p={p:.2g}, r={r:.2f}")


def sentiment(posts):
    vader = SentimentIntensityAnalyzer()
    scores, capped, per_author = defaultdict(list), defaultdict(list), Counter()
    for r in sorted(posts, key=lambda r: r["raw"]["record"]["createdAt"]):
        record = r["raw"]["record"]
        if "en" not in (record.get("langs") or []):
            continue
        text = record.get("text", "")
        lab = lab_named(text)
        if lab is None:
            continue
        score = vader.polarity_scores(text)["compound"]
        scores[lab].append(score)
        author = r["raw"]["author"]["did"]
        per_author[author] += 1
        if per_author[author] <= CAP_PER_AUTHOR:
            capped[lab].append(score)
    print("\n== VADER, first-day English posts naming one lab")
    compare(scores)
    print(f"   at most {CAP_PER_AUTHOR} posts per author:")
    compare(capped)


def main():
    parser = argparse.ArgumentParser(description="Print the Bluesky numbers for the report.")
    parser.add_argument("--data", default="~/collector_data/bluesky")
    parser.add_argument("--log", default="~/collector_logs/bluesky.log")
    parser.add_argument("--until", default=None, help="ISO UTC cutoff (default: now)")
    args = parser.parse_args()
    until = parse_time(args.until) if args.until else datetime.now(timezone.utc)

    print(f"Cutoff: {until:%Y-%m-%d %H:%M} UTC")
    live, live_size = load(args.data, "posts", until)
    backfill, backfill_size = load(args.data, "backfill", until)
    volume(live, backfill, live_size + backfill_size)
    reliability(args.log, until)
    sentiment(first_day(live))


if __name__ == "__main__":
    main()
