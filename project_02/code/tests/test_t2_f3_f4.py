import math

import numpy as np
import pandas as pd

from analysis.atharva_t2_f3_f4 import (
    bootstrap_net,
    build_t2,
    detect_spikes,
    net_stance,
    prepare,
    rolling_net,
    stance_shares,
    t2_latex,
)


def frame(rows):
    """rows: (source, day, stratum, weight, openai, anthropic)"""
    return prepare(pd.DataFrame(rows, columns=["source", "day", "stratum", "weight",
                                               "openai", "anthropic"]))


def test_net_stance_and_shares_unweighted():
    df = frame([("bluesky", "2026-10-01", "all", 1, "positive", "not_about")] * 3
               + [("bluesky", "2026-10-01", "all", 1, "negative", "not_about")]
               + [("bluesky", "2026-10-01", "all", 1, "neutral", "not_about")] * 2
               + [("bluesky", "2026-10-01", "all", 1, "not_about", "not_about")] * 4)
    assert math.isclose(net_stance(df, "openai"), (3 - 1) / 6)
    shares = stance_shares(df, "openai")
    assert math.isclose(shares["pct_about"], 60.0)  # 6 of 10
    assert math.isclose(shares["positive"], 50.0)  # 3 of 6 about
    assert math.isclose(shares["positive_of_all"], 30.0)  # 3 of 10 posts
    assert math.isnan(net_stance(df, "anthropic"))  # nothing about Anthropic


def test_4chan_weights_scale_the_random_stratum():
    df = frame([("4chan", "2026-10-01", "matched", 1, "positive", "not_about")]
               + [("4chan", "2026-10-01", "random", 9, "not_about", "not_about")])
    shares = stance_shares(df, "openai")
    assert math.isclose(shares["pct_about"], 10.0)  # 1 of 10 weighted posts
    assert math.isclose(net_stance(df, "openai"), 1.0)


def test_bootstrap_interval_contains_estimate_and_is_degenerate_when_all_same():
    rng = np.random.default_rng(1)
    mixed = frame([("bluesky", "2026-10-01", "all", 1, lab, "not_about")
                   for lab in ["positive"] * 30 + ["negative"] * 20 + ["neutral"] * 10])
    lo, hi = bootstrap_net(mixed, "openai", rng, 300)
    assert lo <= net_stance(mixed, "openai") <= hi
    same = frame([("bluesky", "2026-10-01", "all", 1, "positive", "not_about")] * 25)
    assert bootstrap_net(same, "openai", rng, 50) == (1.0, 1.0)
    assert all(math.isnan(v) for v in bootstrap_net(same, "anthropic", rng, 50))


def test_build_t2_has_row_per_group_and_lab_and_latex_renders():
    rows = []
    for source, stratum in [("bluesky", "all"), ("youtube", "all"),
                            ("4chan", "matched"), ("4chan", "random")]:
        rows += [(source, "2026-10-01", stratum, 1 if stratum != "random" else 5, lab, "neutral")
                 for lab in ["positive", "negative", "not_about"] * 4]
    t2 = build_t2(frame(rows), np.random.default_rng(2), boot=20)
    assert len(t2) == 10  # five groups x two labs
    assert set(t2["lab"]) == {"OpenAI", "Anthropic"}
    tex = t2_latex(t2)
    assert tex.count(r"\\") >= 10 and r"\toprule" in tex and "4chan (weighted)" in tex


def test_detect_spikes_flags_only_the_outlier_day():
    rows = []
    for d in range(1, 15):
        n = 100 + (d % 3) * 5
        rows += [("bluesky", f"2026-10-{d:02d}", "all", 1, "neutral", "neutral")] * n
    rows += [("bluesky", "2026-10-15", "all", 1, "neutral", "neutral")] * 400
    spikes = detect_spikes(frame(rows))
    assert list(spikes["day"]) == ["2026-10-15"]


def test_rolling_net_uses_trailing_window_and_blanks_thin_windows():
    rows = []
    for d in range(1, 11):  # 10 days, 30 about-OpenAI posts/day; positive until day 5, then negative
        stance = "positive" if d <= 5 else "negative"
        rows += [("bluesky", f"2026-10-{d:02d}", "all", 1, stance, "not_about")] * 30
    series = rolling_net(frame(rows), "bluesky", "openai", np.random.default_rng(3), boot=20)
    assert list(series["day"].dt.day) == [7, 8, 9, 10]  # first full 7-day window ends day 7
    by_day = series.set_index(series["day"].dt.day)
    assert math.isclose(by_day.loc[7, "net"], 5 / 7 - 2 / 7)  # days 1-7: 5 positive, 2 negative
    assert math.isclose(by_day.loc[10, "net"], (2 - 5) / 7)  # days 4-10: 2 positive, 5 negative
    thin = rolling_net(frame(rows[:60]), "bluesky", "openai", np.random.default_rng(3), boot=5)
    assert thin.empty or thin["net"].isna().all()
