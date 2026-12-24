"""RQ2 step 3: does net stance shift around confirmed news events, and differently by platform?

Needs news_check.csv filled in (spikes.py, news_check.py); refuses to run before that. For each
event, platform and lab, among posts about the lab, at most five per author (4chan: per thread)
over the two windows together:

  shift = net stance in the 3 days after - net stance in the 3 days before

- shift test: 10,000 shuffles of the before/after labels across those posts; two-sided p, then
  Holm over every event x platform x lab that was tested
- platform test (per event and lab): 10,000 shuffles of the platform labels, each post keeping its
  period and weight. The statistic is Q = sum of (shift - mean shift)^2 / SE^2 over platforms
  (mean weighted by 1/SE^2). Dividing by SE matters: 4chan's random stratum has weights of 5-9, so
  its shift is noisier than the others, and a plain largest-minus-smallest would mistake that noise
  for a difference. Holm over every event x lab tested. `spread` is largest minus smallest shift.
- variants: `main` merges spikes whose windows would overlap; `larger_spike` keeps only the largest
  spike of each merged group (robustness)
- direction check: the same shift, pooled over events, on the 150 hand-labelled P2 posts

A cell with fewer than MIN_ABOUT posts on either side is reported but not tested. Events whose
windows reach outside the data are listed and left out.

  uv run rq2.py --snapshot /home/owaikar1/p2_data/snapshot_live --news results/news_check.csv
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from events import cluster_spikes, larger_spike_events
from news_check import confirmed_days
from spikes import BASELINE, RESULTS, daily_volume, find_spikes, volume_table
from stance_data import LABS, P2_CODE, SOURCES, about, cap_per_group, load_posts, net_stance

PERMUTATIONS = 10_000
MIN_ABOUT = 20  # per side, the same floor as F4 in the P2 report
ALPHA = 0.05
SEED = 515
EPS = 1e-12  # a shuffle that ties with the observed value counts as "as large"


def rng_for(*key):
    """Same event, platform and lab -> same random numbers, whatever else is run."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])


def shift_of(value, weight, after):
    return net_stance(value[after], weight[after]) - net_stance(value[~after], weight[~after])


def variance_of(value, weight):
    """Variance of a weighted mean (linearised)."""
    mean = net_stance(value, weight)
    return float(np.sum((weight * (value - mean)) ** 2) / np.sum(weight) ** 2)


def shift_test(value, weight, after, rng, n_perm=PERMUTATIONS):
    """(shift, two-sided permutation p). Shuffles which posts are before and after."""
    observed = shift_of(value, weight, after)
    n_after = int(after.sum())
    wv = weight * value
    total_w, total_wv = weight.sum(), wv.sum()
    hits = 0
    for _ in range(n_perm):
        pick = rng.permutation(len(value))[:n_after]
        w, s = weight[pick].sum(), wv[pick].sum()
        hits += abs(s / w - (total_wv - s) / (total_w - w)) >= abs(observed) - EPS
    return observed, (1 + hits) / (1 + n_perm)


def platform_shifts(value, weight, after, platform, k):
    """Shift and its variance for each of k platforms (codes 0..k-1)."""
    cell = 2 * platform + after
    total = np.bincount(cell, weight, 2 * k)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(cell, weight * value, 2 * k) / total
        squares = np.bincount(cell, (weight * (value - mean[cell])) ** 2, 2 * k) / total**2
    return mean[1::2] - mean[0::2], squares[1::2] + squares[0::2]


def heterogeneity(shift, variance):
    """Q: how far the platforms' shifts are from their common mean, in SEs."""
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = 1 / variance
        mean = np.sum(shift * precision) / np.sum(precision)
        q = np.sum((shift - mean) ** 2 * precision)
    return float(q) if np.isfinite(q) else float("inf")


def platform_test(value, weight, after, platform, rng, n_perm=PERMUTATIONS):
    """(spread, Q, permutation p). Shuffles platform labels; periods and weights stay put."""
    k = int(platform.max()) + 1
    shift, variance = platform_shifts(value, weight, after, platform, k)
    spread = float(shift.max() - shift.min())
    q = heterogeneity(shift, variance)
    if not np.isfinite(q):  # a cell where every post has the same stance: no SE to compare with
        return spread, float("nan"), float("nan")
    hits = 0
    for _ in range(n_perm):
        shuffled = platform[rng.permutation(len(platform))]
        hits += heterogeneity(*platform_shifts(value, weight, after, shuffled, k)) >= q - EPS
    return spread, q, (1 + hits) / (1 + n_perm)


def holm(p):
    """Holm-adjusted p-values, in the order given; NaN (not tested) stays NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    order = [i for i in np.argsort(p) if not np.isnan(p[i])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out


def window_posts(posts, event):
    """Posts in the event's two windows, with `after` true for the second one."""
    (b0, b1), (a0, a1) = (tuple(map(pd.Timestamp, w)) for w in (event.before, event.after))
    before, after = posts["date"].between(b0, b1), posts["date"].between(a0, a1)
    return posts[before | after].assign(after=after[before | after])


def split_complete(events, first, last):
    """(events whose windows lie inside the data, the others)."""
    ok = [e for e in events if e.before[0] >= first.date() and e.after[1] <= last.date()]
    return ok, [e for e in events if e not in ok]


def event_name(event):
    return "+".join(d.isoformat() for d in event.spikes)


def run(posts, events, n_perm=PERMUTATIONS):
    """(shift rows, platform rows) for a list of events, Holm-corrected within each table."""
    shifts, platforms = [], []
    for event in events:
        inside = window_posts(posts, event)
        key = (*event.before, *event.after)
        for lab in LABS:
            tested = []
            for source in SOURCES:
                sub = about(inside[inside["source"] == source], lab)
                n_posts = len(sub)
                sub = cap_per_group(sub, rng_for("cap", *key, lab, source))
                v, w = sub["value"].to_numpy(float), sub["weight"].to_numpy(float)
                after = sub["after"].to_numpy(bool)
                row = {
                    "event": event_name(event),
                    "before": f"{event.before[0]}..{event.before[1]}",
                    "after": f"{event.after[0]}..{event.after[1]}",
                    "platform": source,
                    "lab": lab,
                    "posts_uncapped": n_posts,
                    "n_before": int((~after).sum()),
                    "n_after": int(after.sum()),
                    "net_before": net_stance(v[~after], w[~after]),
                    "net_after": net_stance(v[after], w[after]),
                }
                if min(row["n_before"], row["n_after"]) >= MIN_ABOUT:
                    rng = rng_for("shift", *key, lab, source)
                    row["shift"], row["p"] = shift_test(v, w, after, rng, n_perm)
                    half = 1.96 * np.sqrt(variance_of(v[after], w[after]) +
                                          variance_of(v[~after], w[~after]))
                    row["shift_lo"], row["shift_hi"] = row["shift"] - half, row["shift"] + half
                    tested.append((source, v, w, after))
                else:
                    row |= dict.fromkeys(("shift", "p", "shift_lo", "shift_hi"), float("nan"))
                shifts.append(row)
            row = {"event": event_name(event), "lab": lab,
                   "platforms": " ".join(t[0] for t in tested)}
            if len(tested) >= 2:
                v, w, after = (np.concatenate([t[i] for t in tested]) for i in (1, 2, 3))
                code = np.repeat(np.arange(len(tested)), [len(t[1]) for t in tested])
                rng = rng_for("platform", *key, lab)
                row["spread"], row["Q"], row["p"] = platform_test(v, w, after, code, rng, n_perm)
            else:
                row |= dict.fromkeys(("spread", "Q", "p"), float("nan"))
            platforms.append(row)
    shifts, platforms = pd.DataFrame(shifts), pd.DataFrame(platforms)
    for table in (shifts, platforms):
        if len(table):
            table["p_holm"] = holm(table["p"])
            table["significant"] = table["p_holm"] < ALPHA
    return shifts, platforms


def direction_check(posts, events, validation=P2_CODE / "validation"):
    """The shift on the hand-labelled P2 posts, pooled over events. Few posts: direction only."""
    key = pd.read_csv(validation / "validation_key.csv")
    hand = pd.read_csv(validation / "agreed_labels.csv")
    labels = key[["item", "post_id", "source"]].merge(hand[["item", *LABS]], on="item")
    labelled = posts.drop(columns=list(LABS)).merge(labels, on=["post_id", "source"])
    inside = [window_posts(labelled, e) for e in events]
    rows = []
    for lab in LABS:
        sub = about(pd.concat(inside), lab) if inside else pd.DataFrame()
        for source in SOURCES if len(sub) else ():
            s = sub[sub["source"] == source]
            v, w, a = s["value"].to_numpy(float), s["weight"].to_numpy(float), s["after"].to_numpy(bool)
            rows.append({"lab": lab, "platform": source, "n_before": int((~a).sum()),
                         "n_after": int(a.sum()), "shift": shift_of(v, w, a)})
    return pd.DataFrame(rows, columns=["lab", "platform", "n_before", "n_after", "shift"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--news", type=Path, required=True, help="the finished news_check.csv")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--by", choices=("created", "collected"), default="created")
    parser.add_argument("--min-baseline", type=int, default=BASELINE, help="as given to spikes.py")
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args(argv)

    posts, first, last = load_posts(args.snapshot, args.by)
    volume = daily_volume(volume_table(posts), first, last)["pooled"]
    found = find_spikes(volume, min_baseline=args.min_baseline)
    spikes = [d.date() for d in found.loc[found["status"] == "spike", "date"]]
    days = confirmed_days(args.news, spikes)  # raises until the news check is finished
    by_day = {d.date(): v for d, v in volume.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    info = {"first_day": f"{first:%Y-%m-%d}", "last_day": f"{last:%Y-%m-%d}", "by": args.by,
            "min_baseline": args.min_baseline, "permutations": args.permutations, "seed": SEED,
            "spikes": [d.isoformat() for d in spikes], "confirmed": [d.isoformat() for d in days]}
    shift_tables, platform_tables = [], []
    variants = {"main": cluster_spikes(days), "larger_spike": larger_spike_events(days, by_day)}
    for name, events in variants.items():
        complete, cut_off = split_complete(events, first, last)
        shifts, platforms = run(posts, complete, args.permutations)
        shift_tables.append(shifts.assign(variant=name))
        platform_tables.append(platforms.assign(variant=name))
        info[name] = {"events": [event_name(e) for e in complete],
                      "left_out_incomplete": [event_name(e) for e in cut_off]}
        if name == "main":
            hand = direction_check(posts, complete)
            hand.to_csv(args.out / "rq2_direction_check.csv", index=False, float_format="%.4f")
    shifts, platforms = pd.concat(shift_tables), pd.concat(platform_tables)
    shifts.to_csv(args.out / "rq2_shifts.csv", index=False, float_format="%.5f")
    platforms.to_csv(args.out / "rq2_platforms.csv", index=False, float_format="%.5f")
    (args.out / "rq2_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(json.dumps(info, indent=2))
    for title, table in (("Shifts", shifts), ("Platforms", platforms), ("Hand labels", hand)):
        print(f"\n{title}\n", table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
