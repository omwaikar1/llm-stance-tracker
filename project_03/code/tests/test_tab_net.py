import pandas as pd
import pytest

from tab_net import net_stance_series


def frame(rows):
    return pd.DataFrame(
        [
            {"source": s, "day": pd.Timestamp(d).date(), "weight": w,
             "openai": o, "anthropic": a}
            for s, d, w, o, a in rows
        ]
    )


def test_net_is_weighted_pos_minus_neg_over_about():
    df = frame([
        ("4chan", "2026-10-01", 5.0, "positive", "not_about"),
        ("4chan", "2026-10-01", 1.0, "negative", "not_about"),
        ("4chan", "2026-10-01", 2.0, "neutral", "not_about"),
        ("4chan", "2026-10-01", 9.0, "not_about", "positive"),  # not about openai
    ])
    out = net_stance_series(df, "openai", ["4chan"], 1, "2026-10-01", "2026-10-01")
    assert len(out) == 1
    assert out.net.iloc[0] == pytest.approx((5 - 1) / 8)
    assert out.n.iloc[0] == 3  # raw post count, not weighted


def test_window_is_trailing_and_uses_days_before_start():
    df = frame([
        ("bluesky", "2026-10-01", 1, "positive", "x"),
        ("bluesky", "2026-10-03", 1, "negative", "x"),
    ])
    out = net_stance_series(df, "openai", ["bluesky"], 3, "2026-10-03", "2026-10-03")
    assert out.net.iloc[0] == pytest.approx(0.0)
    assert out.n.iloc[0] == 2
    one = net_stance_series(df, "openai", ["bluesky"], 1, "2026-10-03", "2026-10-03")
    assert one.net.iloc[0] == pytest.approx(-1.0)


def test_empty_days_are_nan_with_n_zero_and_platforms_separate():
    df = frame([
        ("bluesky", "2026-10-01", 1, "positive", "x"),
        ("youtube", "2026-10-03", 1, "negative", "x"),
    ])
    out = net_stance_series(df, "openai", ["bluesky", "youtube"], 1, "2026-10-01", "2026-10-03")
    bs = out[out.platform == "bluesky"].set_index("day")
    assert len(bs) == 3
    assert bs.n.tolist() == [1, 0, 0]
    assert bs.net.isna().tolist() == [False, True, True]
    assert set(out.platform) == {"bluesky", "youtube"}


def test_other_platform_and_lab_filtered():
    df = frame([("youtube", "2026-10-01", 1, "positive", "negative")])
    assert net_stance_series(df, "anthropic", ["bluesky"], 1, "2026-10-01", "2026-10-01").empty
    out = net_stance_series(df, "anthropic", ["youtube"], 1, "2026-10-01", "2026-10-01")
    assert out.net.iloc[0] == -1.0


def test_bad_window_rejected():
    with pytest.raises(ValueError):
        net_stance_series(frame([]), "openai", ["bluesky"], 0, "2026-10-01", "2026-10-02")
