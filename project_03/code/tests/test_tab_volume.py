import pandas as pd
import pytest

from tab_volume import volume_series


def frame(rows):
    return pd.DataFrame(
        [
            {"source": s, "day": pd.Timestamp(d).date(), "weight": w, "openai": o, "anthropic": a}
            for s, d, w, o, a in rows
        ]
    )


def test_counts_only_posts_that_mention_lab_and_applies_weight():
    df = frame([
        ("4chan", "2026-10-01", 6.0, "negative", "x"),
        ("4chan", "2026-10-01", 1.0, "not_about", "x"),
        ("4chan", "2026-10-01", 5.0, "neutral", "x"),
        ("bluesky", "2026-10-01", 1.0, "positive", "x"),
    ])
    out = volume_series(df, "openai", ["4chan", "bluesky"], "2026-10-01", "2026-10-01")
    got = out.set_index("platform")["count"].to_dict()
    assert got == {"4chan": 11.0, "bluesky": 1.0}


def test_zero_filled_days_and_date_range():
    df = frame([
        ("youtube", "2026-10-01", 1, "positive", "x"),
        ("youtube", "2026-10-04", 1, "positive", "x"),
        ("youtube", "2026-10-09", 1, "positive", "x"),
    ])
    out = volume_series(df, "openai", ["youtube"], "2026-10-01", "2026-10-04")
    assert out["count"].tolist() == [1, 0, 0, 1]


def test_platform_filter_and_lab():
    df = frame([("youtube", "2026-10-01", 1, "positive", "neutral")])
    assert volume_series(df, "openai", ["bluesky"], "2026-10-01", "2026-10-01").empty
    out = volume_series(df, "anthropic", ["youtube"], "2026-10-01", "2026-10-01")
    assert out["count"].iloc[0] == pytest.approx(1.0)
