"""RQ2 events: turn volume-spike days into non-overlapping before/after windows.

Rule (fixed before looking at any stance): each spike gets a WINDOW-day "before" and "after"
window. If two spikes are close enough that those windows would share a day (at most
2 * WINDOW days apart), they become one event: "before" ends the day before the first spike,
"after" starts the day after the last. Spike days and days between spikes are in neither window.
"""

from dataclasses import dataclass
from datetime import date, timedelta

WINDOW = 3  # days on each side, as in the proposal


@dataclass
class Event:
    spikes: list[date]
    before: tuple[date, date]  # inclusive (first day, last day)
    after: tuple[date, date]


def _groups(spike_days: list[date], window: int) -> list[list[date]]:
    groups: list[list[date]] = []
    for day in sorted(spike_days):
        if groups and (day - groups[-1][-1]).days <= 2 * window:
            groups[-1].append(day)  # windows would overlap -> same event
        else:
            groups.append([day])
    return groups


def _event(spikes: list[date], window: int) -> Event:
    one = timedelta(days=1)
    span = timedelta(days=window)
    return Event(
        spikes=spikes,
        before=(spikes[0] - span, spikes[0] - one),
        after=(spikes[-1] + one, spikes[-1] + span),
    )


def cluster_spikes(spike_days: list[date], window: int = WINDOW) -> list[Event]:
    return [_event(g, window) for g in _groups(spike_days, window)]


def larger_spike_events(
    spike_days: list[date], volume: dict[date, float], window: int = WINDOW
) -> list[Event]:
    """Robustness check: keep only the largest-volume spike of each group (ties: the first).

    Windows still never overlap: spikes in different groups are more than 2 * window apart.
    """
    return [
        _event([max(g, key=lambda d: (volume[d], -d.toordinal()))], window)
        for g in _groups(spike_days, window)
    ]
