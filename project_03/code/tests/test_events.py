"""RQ2 event clustering: spikes whose 3-day before/after windows would overlap become one event.

Expected windows are written out by hand (literal dates), not computed with the code under test.
"""

from datetime import date

from events import cluster_spikes

D = date(2026, 10, 1)  # day 0 for the toy timelines below


def d(offset: int) -> date:
    return date.fromordinal(D.toordinal() + offset)


def test_single_spike_gets_three_days_each_side():
    [event] = cluster_spikes([d(0)])
    assert event.spikes == [d(0)]
    assert event.before == (d(-3), d(-1))
    assert event.after == (d(1), d(3))


def test_spikes_two_days_apart_merge():
    [event] = cluster_spikes([d(0), d(2)])
    assert event.spikes == [d(0), d(2)]
    assert event.before == (d(-3), d(-1))
    assert event.after == (d(3), d(5))


def test_spikes_six_days_apart_merge_because_windows_share_day_three():
    # A's after = days 1..3, B's before = days 3..5 -> both contain day 3.
    [event] = cluster_spikes([d(0), d(6)])
    assert event.after == (d(7), d(9))


def test_spikes_seven_days_apart_stay_separate():
    # A's after = days 1..3, B's before = days 4..6 -> no shared day.
    a, b = cluster_spikes([d(0), d(7)])
    assert a.spikes == [d(0)] and a.after == (d(1), d(3))
    assert b.spikes == [d(7)] and b.before == (d(4), d(6))


def test_merging_chains_across_three_spikes():
    # 0-5 and 5-10 each overlap, so all three are one event even though 0-10 alone would not.
    [event] = cluster_spikes([d(0), d(5), d(10)])
    assert event.spikes == [d(0), d(5), d(10)]
    assert event.before == (d(-3), d(-1))
    assert event.after == (d(11), d(13))


def test_input_order_does_not_matter():
    a, b = cluster_spikes([d(20), d(0)])
    assert a.spikes == [d(0)]
    assert b.spikes == [d(20)]


def test_no_spikes_gives_no_events():
    assert cluster_spikes([]) == []
