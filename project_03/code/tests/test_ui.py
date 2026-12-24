import pandas as pd

import ui


def test_stance_takeaway_names_least_and_most_negative():
    t = pd.DataFrame({"source": ["bluesky", "4chan"], "negative": [42.0, 57.0]})
    text = ui.stance_takeaway(t, "OpenAI")
    assert "Bluesky is the least negative" in text
    assert "4chan /g/ the most" in text


def test_stance_takeaway_empty_for_single_platform():
    assert ui.stance_takeaway(pd.DataFrame({"source": ["bluesky"], "negative": [1.0]}), "X") == ""


def test_latest_and_change_skips_nan_and_uses_first_value():
    s = pd.DataFrame({"platform": ["bluesky"] * 3, "net": [float("nan"), 0.1, 0.4]})
    assert ui.latest_and_change(s) == {"bluesky": (0.4, 0.4 - 0.1)}


def test_peak_days_and_totals():
    s = pd.DataFrame({"platform": ["bluesky"] * 2, "day": ["2026-10-01", "2026-10-02"],
                      "count": [3.0, 9.0]})
    assert ui.peak_days(s) == {"bluesky": ("2026-10-02", 9.0)}
    assert ui.totals(s) == {"bluesky": 12.0}
