"""stance_table: weighted stance shares per platform, expected values worked out by hand."""

from datetime import date

import pandas as pd
import pytest

from tab_stance import stance_table


@pytest.fixture
def df():
    return pd.DataFrame({
        "source": ["bluesky", "bluesky", "bluesky", "4chan", "4chan", "youtube"],
        "day": [date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 9),
                date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 1)],
        "weight": [1, 1, 1, 5, 5, 1],
        "openai": ["positive", "negative", "positive", "negative", "neutral", "not_about"],
        "anthropic": ["neutral", "neutral", "neutral", "positive", "positive", "positive"],
    })


def test_shares_weighted_among_about(df):
    t = stance_table(df, "openai", ["bluesky", "4chan"], date(2026, 10, 1), date(2026, 10, 2))
    b = t.set_index("source").loc["bluesky"]
    assert b["n"] == 2
    assert b["positive"] == pytest.approx(50.0)
    assert b["negative"] == pytest.approx(50.0)
    c = t.set_index("source").loc["4chan"]
    assert c["n"] == 10  # weighted
    assert c["negative"] == pytest.approx(50.0)
    assert c["neutral"] == pytest.approx(50.0)


def test_date_range_inclusive_and_filters_platform(df):
    t = stance_table(df, "openai", ["bluesky"], date(2026, 10, 1), date(2026, 10, 9))
    assert list(t["source"]) == ["bluesky"]
    assert t["n"].iloc[0] == 3


def test_not_about_excluded_and_empty_platform_dropped(df):
    t = stance_table(df, "openai", ["youtube"], date(2026, 10, 1), date(2026, 10, 9))
    assert t.empty


def test_shares_sum_to_100(df):
    t = stance_table(df, "anthropic", ["bluesky", "4chan", "youtube"],
                     date(2026, 10, 1), date(2026, 10, 9))
    assert t[["positive", "negative", "neutral"]].sum(axis=1).tolist() == pytest.approx([100.0] * len(t))
