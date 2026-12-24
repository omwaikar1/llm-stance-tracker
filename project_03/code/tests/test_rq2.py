"""RQ2 tests: expected values are worked out by hand, plus checks that p-values behave on noise."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

import rq2
import spikes
from events import Event, cluster_spikes, larger_spike_events
from news_check import COLUMNS, NewsCheckError, confirmed_days
from stance_data import about, add_date, cap_per_group


def series(values, start="2026-10-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values)), dtype=float)


# --- spikes ---------------------------------------------------------------------------------


def test_spike_uses_only_the_days_before_it():
    # 14 days alternating 90/110: median 100, MAD 10. z = (200-100)/14.826 = 6.745
    found = spikes.find_spikes(series([90, 110] * 7 + [200]))
    last = found.iloc[-1]
    assert (last["median"], last["mad"], last["baseline_days"]) == (100, 10, 14)
    assert last["z"] == pytest.approx(6.7449, abs=1e-3)
    assert list(found.loc[found["status"] == "spike", "date"]) == [pd.Timestamp("2026-10-15")]


def test_threshold_is_strict_and_a_smaller_rise_is_not_a_spike():
    found = spikes.find_spikes(series([90, 110] * 7 + [150]))  # z = 3.37
    assert found.iloc[-1]["status"] == "-"


def test_early_spike_is_reported_but_needs_a_shorter_baseline_to_count():
    values = series([90, 110] * 4 + [300])  # only 8 days before it
    assert spikes.find_spikes(values).iloc[-1]["status"] == "short_baseline"
    assert spikes.find_spikes(values, min_baseline=7).iloc[-1]["status"] == "spike"


def test_no_z_with_under_seven_days_or_a_flat_baseline():
    assert spikes.find_spikes(series([90, 110] * 3 + [900])).iloc[-1]["status"] == "no_baseline"
    assert spikes.find_spikes(series([100] * 14 + [900])).iloc[-1]["status"] == "no_baseline"


def test_volume_ignores_stance_weights_4chan_and_fills_empty_days():
    posts = pd.DataFrame(
        [
            ("bluesky", "2026-10-01", 1.0, "positive", "not_about"),
            ("bluesky", "2026-10-01", 1.0, "negative", "negative"),  # both labs: one post
            ("bluesky", "2026-10-01", 1.0, "not_about", "not_about"),
            ("4chan", "2026-10-03", 6.0, "not_about", "neutral"),
        ],
        columns=["source", "date", "weight", "openai", "anthropic"],
    ).assign(context="", date=lambda d: pd.to_datetime(d["date"]))
    table = spikes.volume_table(posts)
    assert not {"openai", "anthropic"} & set(table.columns)
    daily = spikes.daily_volume(table, pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-03"))
    assert list(daily["pooled"]) == [2, 0, 6]
    assert list(daily["youtube"]) == [0, 0, 0]


def test_news_template_is_never_overwritten(tmp_path):
    path = tmp_path / "news.csv"
    assert spikes.write_news_template(path, [pd.Timestamp("2026-10-15")])
    path.write_text("mine")
    assert not spikes.write_news_template(path, [])
    assert path.read_text() == "mine"


# --- events ---------------------------------------------------------------------------------


def test_larger_spike_keeps_one_spike_per_merged_group():
    a, b, c = date(2026, 10, 10), date(2026, 10, 14), date(2026, 10, 30)
    first, second = larger_spike_events([a, b, c], {a: 50, b: 90, c: 70})
    assert first.spikes == [b]
    assert first.before == (date(2026, 10, 11), date(2026, 10, 13))
    assert first.after == (date(2026, 10, 15), date(2026, 10, 17))
    assert second.spikes == [c]
    assert larger_spike_events([a, b], {a: 5, b: 5})[0].spikes == [a]  # tie: the earlier


def test_events_reaching_past_the_data_are_set_aside():
    [event] = cluster_spikes([date(2026, 10, 10)])
    inside, outside = rq2.split_complete(
        [event], pd.Timestamp("2026-10-07"), pd.Timestamp("2026-10-13"))
    assert (inside, outside) == ([event], [])
    for first, last in (("2026-10-08", "2026-10-13"), ("2026-10-07", "2026-10-12")):
        assert rq2.split_complete([event], pd.Timestamp(first), pd.Timestamp(last)) == ([], [event])


def test_window_posts_leave_out_the_spike_day():
    posts = pd.DataFrame({"date": pd.date_range("2026-10-06", "2026-10-14")})
    got = rq2.window_posts(posts, cluster_spikes([date(2026, 10, 10)])[0])
    assert list(got["date"].dt.day) == [7, 8, 9, 11, 12, 13]
    assert list(got["after"]) == [False] * 3 + [True] * 3


# --- news check -----------------------------------------------------------------------------

SPIKE = date(2026, 10, 26)
GOOD = {
    "spike_day": "2026-10-26", "confirmed": "yes", "about": "openai", "headline": "h",
    "outlet": "o", "published": "2026-10-25", "url": "https://example.com", "checked_by": "AT",
    "note": "",
}


def news(tmp_path, *rows):
    path = tmp_path / "news_check.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


def test_confirmed_spike_is_kept_and_rejected_one_dropped(tmp_path):
    assert confirmed_days(news(tmp_path, GOOD), [SPIKE]) == [SPIKE]
    rejected = GOOD | {"confirmed": "no", "note": "searched three outlets, nothing"}
    assert confirmed_days(news(tmp_path, rejected), [SPIKE]) == []


@pytest.mark.parametrize(
    "change",
    [
        {"confirmed": ""},
        {"published": "2026-10-27"},  # after the spike
        {"published": "2026-10-24"},  # two days before
        {"published": "Oct 26"},
        {"url": "example.com"},
        {"headline": ""},
        {"about": "google"},
        {"checked_by": ""},
        {"confirmed": "no"},  # no note
        {"spike_day": "2026-10-20"},  # not a spike, and the real one is missing
    ],
)
def test_unfinished_news_check_stops_the_run(tmp_path, change):
    with pytest.raises(NewsCheckError):
        confirmed_days(news(tmp_path, GOOD | change), [SPIKE])


# --- data helpers ---------------------------------------------------------------------------


def raw(**over):
    base = {"post_id": "1", "source": "youtube", "day": "2026-10-20", "author": "a",
            "thread": "t", "created_at": "2026-10-18T23:59:00Z", "weight": 1}
    return base | over


def frame(*rows):
    df = pd.DataFrame(rows)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


def test_date_is_the_day_written_or_collected():
    df = frame(raw())
    assert list(add_date(df, "created")["date"]) == [pd.Timestamp("2026-10-18")]
    assert list(add_date(df, "collected")["date"]) == [pd.Timestamp("2026-10-20")]


def test_repeated_post_is_kept_once_and_4chan_groups_by_thread():
    df = add_date(frame(raw(day="2026-10-21"), raw(), raw(post_id="2", source="4chan"),
                        raw(post_id="3", author=None)))
    assert len(df) == 3
    assert set(df["group"]) == {"youtube:a", "4chan:t", "youtube:3"}
    assert df.loc[df["post_id"] == "1", "day"].item() == "2026-10-20"  # first collection


def test_cap_keeps_five_per_group():
    df = pd.DataFrame({"group": ["a"] * 9 + ["b"] * 2})
    kept = cap_per_group(df, np.random.default_rng(0))
    assert kept["group"].value_counts().to_dict() == {"a": 5, "b": 2}


def test_unknown_label_is_an_error():
    with pytest.raises(ValueError):
        about(pd.DataFrame({"openai": ["positive", "postive"]}), "openai")


# --- statistics -----------------------------------------------------------------------------


def test_shift_is_weighted_net_stance_after_minus_before():
    v = np.array([1.0, -1, 0, 1])
    w = np.array([1.0, 1, 3, 1])
    after = np.array([False, False, True, True])
    assert rq2.shift_of(v, w, after) == pytest.approx(0.25)  # (0*3 + 1) / 4 - 0


def test_shift_test_matches_the_exact_p_of_a_tiny_case():
    # 3 negative before, 3 positive after: 2 of the 20 splits are as extreme, p = 0.1
    v = np.array([-1.0, -1, -1, 1, 1, 1])
    after = np.array([False] * 3 + [True] * 3)
    shift, p = rq2.shift_test(v, np.ones(6), after, np.random.default_rng(1), 20_000)
    assert shift == 2
    assert p == pytest.approx(0.1, abs=0.01)


def test_platform_shifts_match_the_one_by_one_calculation():
    rng = np.random.default_rng(3)
    v, w = rng.choice([-1.0, 0, 1], 300), rng.uniform(1, 9, 300)
    after, platform = rng.random(300) < 0.5, rng.integers(0, 3, 300)
    shift, variance = rq2.platform_shifts(v, w, after, platform, 3)
    for k in range(3):
        m = platform == k
        assert shift[k] == pytest.approx(rq2.shift_of(v[m], w[m], after[m]))
        assert variance[k] == pytest.approx(
            rq2.variance_of(v[m & after], w[m & after])
            + rq2.variance_of(v[m & ~after], w[m & ~after]))


def test_heterogeneity_by_hand():
    # equal variances 0.5, shifts 0 and 1: mean 0.5, Q = 2 * 0.25 / 0.5 = 1
    assert rq2.heterogeneity(np.array([0.0, 1]), np.array([0.5, 0.5])) == pytest.approx(1)


def stance(rng, n, positive, negative):
    return rng.choice([1.0, -1, 0], n, p=[positive, negative, 1 - positive - negative])


def test_platform_test_finds_a_shift_on_one_platform_only():
    rng = np.random.default_rng(4)
    v = np.concatenate([stance(rng, 400, .3, .3), stance(rng, 400, .3, .3),
                        stance(rng, 400, .5, .1), stance(rng, 400, .1, .5)])
    after = np.tile(np.repeat([False, True], 400), 2)
    spread, _, p = rq2.platform_test(v, np.ones(1600), after, np.repeat([0, 1], 800), rng, 499)
    assert spread > 0.5
    assert p < 0.01


def test_p_values_are_not_too_small_when_nothing_shifts():
    # Platforms differ in level, size and weights, as ours do, but not in shift.
    rng = np.random.default_rng(5)
    sizes = [(300, .2, .3), (150, .05, .6), (80, .1, .5)]
    shift_p, platform_p = [], []
    for _ in range(200):
        v, w, after, code = [], [], [], []
        for k, (n, pos, neg) in enumerate(sizes):
            v.append(stance(rng, 2 * n, pos, neg))
            w.append(rng.choice([1.0, 8.0], 2 * n) if k == 1 else np.ones(2 * n))
            after.append(np.repeat([False, True], n))
            code.append(np.full(2 * n, k))
        shift_p.append(rq2.shift_test(v[1], w[1], after[1], rng, 99)[1])
        v, w, after, code = map(np.concatenate, (v, w, after, code))
        platform_p.append(rq2.platform_test(v, w, after, code, rng, 99)[2])
    for p in (shift_p, platform_p):  # 5% expected; 200 runs, so allow up to 10%
        assert np.mean(np.array(p) <= 0.05) <= 0.10


def test_holm_by_hand_and_untested_cells_do_not_count():
    got = rq2.holm([0.01, float("nan"), 0.04, 0.03])
    assert got[[0, 2, 3]] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(got[1])


# --- whole run ------------------------------------------------------------------------------


@pytest.fixture
def snapshot(tmp_path):
    """24 days, spike on Oct 18; Bluesky turns negative on OpenAI afterwards, YouTube does not."""
    rng = np.random.default_rng(6)
    folder = tmp_path / "snapshot"
    folder.mkdir()
    days = pd.date_range("2026-10-01", "2026-10-24")
    for source, size in (("bluesky", 60), ("youtube", 30), ("4chan", 2)):
        with open(folder / f"{source}.jsonl", "w") as f:
            for day in days:
                n = size * (4 if day.day == 18 else 1) + int(rng.integers(0, 4))
                for i in range(n):
                    gone_bad = source == "bluesky" and day.day > 18
                    f.write(json.dumps({
                        "post_id": f"{source}{day:%d}-{i}", "source": source,
                        "day": f"{day:%Y-%m-%d}", "created_at": f"{day:%Y-%m-%d}T12:00:00Z",
                        "author": f"u{day:%d}{i}", "thread": f"t{i}", "stratum": "all",
                        "weight": 1.0, "text": "x", "context": "=Big news" if i < 9 else "",
                        "openai": str(rng.choice(["positive", "negative"],
                                                 p=[.1, .9] if gone_bad else [.5, .5])),
                        "anthropic": "not_about"}) + "\n")
    (folder / "MANIFEST.json").write_text(json.dumps(
        {"first_day": "2026-10-01", "last_day": "2026-10-24"}))
    return folder


def test_spikes_then_news_then_tests(snapshot, tmp_path, capsys):
    out = tmp_path / "results"
    spikes.main(["--snapshot", str(snapshot), "--out", str(out)])
    titles = pd.read_csv(out / "rq2_spike_titles.csv")
    assert titles["context"].iloc[0] == "'=Big news"  # cannot run as a formula

    args = ["--snapshot", str(snapshot), "--out", str(out), "--permutations", "499",
            "--news", str(out / "news_check.csv")]
    with pytest.raises(NewsCheckError):
        rq2.main(args)  # template still blank
    assert not (out / "rq2_shifts.csv").exists()

    row = GOOD | {"spike_day": "2026-10-18", "published": "2026-10-18"}
    pd.DataFrame([row], columns=COLUMNS).to_csv(out / "news_check.csv", index=False)
    rq2.main(args)
    shifts = pd.read_csv(out / "rq2_shifts.csv")
    main = shifts[shifts["variant"] == "main"].set_index(["platform", "lab"])
    assert main.loc[("bluesky", "openai"), "shift"] < -0.5
    assert main.loc[("bluesky", "openai"), "significant"]
    assert not main.loc[("youtube", "openai"), "significant"]
    assert np.isnan(main.loc[("4chan", "openai"), "p"])  # 6 posts a side: not tested
    assert np.isnan(main.loc[("bluesky", "anthropic"), "p"])  # nothing about Anthropic
    # one spike per group here, so the robustness variant gives the same numbers
    larger = shifts[shifts["variant"] == "larger_spike"].set_index(["platform", "lab"])
    pd.testing.assert_series_equal(main["p"], larger["p"])
    platforms = pd.read_csv(out / "rq2_platforms.csv")
    assert platforms.loc[platforms["lab"] == "openai", "significant"].all()


def test_run_with_no_confirmed_event_still_writes_empty_tables(snapshot, tmp_path, capsys):
    row = dict.fromkeys(COLUMNS, "") | {"spike_day": "2026-10-18", "confirmed": "no",
                                        "checked_by": "AT", "note": "nothing found"}
    path = news(tmp_path, row)
    rq2.main(["--snapshot", str(snapshot), "--out", str(tmp_path), "--news", str(path)])
    assert json.loads((tmp_path / "rq2_run.json").read_text())["main"]["events"] == []


def test_direction_check_uses_the_hand_labels(tmp_path):
    pd.DataFrame({"item": [1, 2], "post_id": ["p1", "p2"], "source": "bluesky"}).to_csv(
        tmp_path / "validation_key.csv", index=False)
    pd.DataFrame({"item": [1, 2], "openai": ["negative", "positive"],
                  "anthropic": "not_about"}).to_csv(tmp_path / "agreed_labels.csv", index=False)
    posts = pd.DataFrame({"post_id": ["p1", "p2"], "source": "bluesky", "weight": 1.0,
                          "date": pd.to_datetime(["2026-10-09", "2026-10-11"]),
                          "openai": "neutral", "anthropic": "neutral"})  # the model disagrees
    got = rq2.direction_check(posts, cluster_spikes([date(2026, 10, 10)]), tmp_path)
    row = got[(got["lab"] == "openai") & (got["platform"] == "bluesky")].iloc[0]
    assert (row["n_before"], row["n_after"], row["shift"]) == (1, 1, 2)


def test_same_run_twice_gives_the_same_numbers():
    rng = np.random.default_rng(7)
    n = 400
    posts = pd.DataFrame({
        "source": "bluesky", "group": [f"g{i % 50}" for i in range(n)], "weight": 1.0,
        "date": rng.choice(pd.date_range("2026-10-07", "2026-10-13"), n),
        "openai": rng.choice(["positive", "negative", "neutral"], n), "anthropic": "not_about"})
    event = Event([date(2026, 10, 10)], (date(2026, 10, 7), date(2026, 10, 9)),
                  (date(2026, 10, 11), date(2026, 10, 13)))
    a, b = (rq2.run(posts, [event], 99)[0] for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
