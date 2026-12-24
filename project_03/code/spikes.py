"""RQ2 step 1: find volume spikes, and list what people shared on those days.

Rule (proposal; fixed before looking at any stance): a day is an event candidate if its number of
posts about either lab is more than THRESHOLD robust z-scores above the median of the BASELINE
days before it, z = (volume - median) / (1.4826 * MAD). Volume is summed over the three platforms,
with 4chan posts counted by their sampling weight.

This step never reads positive / neutral / negative: volume_table() reduces the labels to "about
a lab or not" first, and only that reaches the rest of the file.

  uv run spikes.py --snapshot /home/owaikar1/p2_data/snapshot_live

Writes to results/ (git-ignored, post text stays on the VM):
  rq2_volume.csv        daily volume, baseline, z, status; pooled (the rule) and per platform
  rq2_spike_titles.csv  most shared link and video titles on each spike day, to search news with
  news_check.csv        one row per spike to fill in by hand (never overwritten)

status: spike | - | short_baseline (z above the threshold, but fewer than --min-baseline days
before it) | no_baseline (too few days, or MAD 0, to compute z). Only pooled `spike` rows are
events; per-platform rows are for information.
"""

import argparse
import csv
from pathlib import Path

import pandas as pd

from about_lab_sample import _neutralise
from news_check import COLUMNS as NEWS_COLUMNS
from stance_data import LABS, SOURCES, load_posts

THRESHOLD = 3.5
BASELINE = 14  # trailing days, not counting the day itself
MIN_DAYS = 7  # below this no z is computed at all
RESULTS = Path(__file__).resolve().parent / "results"


def volume_table(posts):
    """Posts about either lab, without their stance labels."""
    is_about = (posts[list(LABS)] != "not_about").any(axis=1)
    return posts.loc[is_about, ["source", "date", "weight", "context"]]


def daily_volume(table, first, last):
    """One column per platform plus `pooled`; a day nobody posted is 0."""
    days = pd.date_range(first, last, name="date")
    daily = table.pivot_table(index="date", columns="source", values="weight", aggfunc="sum")
    daily = daily.reindex(index=days, columns=list(SOURCES)).fillna(0.0)
    daily.columns.name = None
    daily["pooled"] = daily.sum(axis=1)
    return daily


def find_spikes(volume, threshold=THRESHOLD, baseline=BASELINE, min_baseline=BASELINE):
    """Robust z of each day against the days before it. `volume` has one value per day."""
    rows = []
    for i, (day, value) in enumerate(volume.items()):
        before = volume.iloc[max(0, i - baseline) : i]
        median = before.median()
        mad = (before - median).abs().median()
        z = (value - median) / (1.4826 * mad) if len(before) >= MIN_DAYS and mad else float("nan")
        if pd.isna(z):
            status = "no_baseline"
        elif z <= threshold:
            status = "-"
        else:
            status = "spike" if len(before) >= min_baseline else "short_baseline"
        rows.append(
            {
                "date": day,
                "volume": value,
                "median": median,
                "mad": mad,
                "z": z,
                "baseline_days": len(before),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def scan(daily, **kwargs):
    """find_spikes for the pooled volume (the rule) and, for information, each platform."""
    return pd.concat(
        [find_spikes(daily[c], **kwargs).assign(scope=c) for c in ("pooled", *SOURCES)],
        ignore_index=True,
    )


def top_titles(table, day, n=10):
    """Most shared titles on `day`, with their mean per day over the 14 days before."""
    titled = table[table["context"].fillna("") != ""]
    today = titled[titled["date"] == day].groupby(["source", "context"]).size()
    earlier = titled[(titled["date"] < day) & (titled["date"] >= day - pd.Timedelta(days=BASELINE))]
    per_day = earlier.groupby(["source", "context"]).size() / BASELINE
    out = today.rename("posts").to_frame()
    out["earlier_per_day"] = per_day.reindex(out.index).fillna(0).round(1)
    out = out.sort_values("posts", ascending=False, kind="stable").head(n).reset_index()
    out["context"] = out["context"].map(_neutralise)
    return out.assign(date=day)


def write_news_template(path, days):
    """Blank rows to fill in by hand; an existing file is left alone."""
    if path.exists():
        return False
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=NEWS_COLUMNS)
        writer.writeheader()
        writer.writerows({"spike_day": d.strftime("%Y-%m-%d")} for d in days)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--by", choices=("created", "collected"), default="created")
    parser.add_argument(
        "--min-baseline",
        type=int,
        default=BASELINE,
        help=f"days needed before a spike; {BASELINE} is the proposal's rule, {MIN_DAYS} also "
        "allows spikes early in the data",
    )
    args = parser.parse_args(argv)

    posts, first, last = load_posts(args.snapshot, args.by)
    table = volume_table(posts)
    scanned = scan(daily_volume(table, first, last), min_baseline=args.min_baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    scanned.to_csv(args.out / "rq2_volume.csv", index=False, float_format="%.3f")

    over = scanned[scanned["status"].isin(["spike", "short_baseline"])]
    pooled = over[over["scope"] == "pooled"]
    titles = [top_titles(table, d) for d in pooled["date"]]
    if titles:
        pd.concat(titles).to_csv(args.out / "rq2_spike_titles.csv", index=False)
    spikes = list(pooled.loc[pooled["status"] == "spike", "date"])
    news = args.out / "news_check.csv"
    made = write_news_template(news, spikes)

    print(f"{first:%Y-%m-%d} to {last:%Y-%m-%d}, dated by {args.by}, >= {args.min_baseline} days")
    if len(over):
        print(over.to_string(index=False, float_format="{:.2f}".format))
    else:
        print("no day is above the threshold")
    print(f"\n{len(spikes)} event candidate(s). {'Wrote' if made else 'Kept existing'} {news}")


if __name__ == "__main__":
    main()
