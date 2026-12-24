"""Tab: net stance over time (trailing window, per platform)."""

import pandas as pd

LABS = ("openai", "anthropic")
PLATFORMS = ("bluesky", "4chan", "youtube")
SMALL_N = 20  # windows with fewer raw posts than this are flagged as noisy


def net_stance_series(df, lab, platforms, window_days, start, end):
    """Trailing-window weighted net stance per platform and day.

    net = sum(w * (pos - neg)) / sum(w) over posts with label != not_about
    (same definition as Project 2). n = raw (unweighted) posts in the window.
    The window may reach back before `start`; only days start..end are returned.
    Days with no posts get net = NaN and n = 0.
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    cols = ["day", "platform", "net", "n"]
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(start, end, freq="D")
    d = df[df["source"].isin(platforms) & (df[lab] != "not_about")]
    parts = []
    for platform in platforms:
        sub = d[d["source"] == platform]
        if sub.empty and len(df[df["source"] == platform]) == 0:
            continue
        w = sub["weight"].astype(float)
        daily = pd.DataFrame({
            "day": pd.to_datetime(sub["day"]),
            "net": w * ((sub[lab] == "positive").astype(float) - (sub[lab] == "negative")),
            "about": w,
            "n": 1.0,
        }).groupby("day").sum()
        lo = min(days[0], daily.index.min()) if len(daily) else days[0]
        daily = daily.reindex(pd.date_range(lo, end, freq="D"), fill_value=0.0)
        roll = daily.rolling(window_days, min_periods=1).sum().reindex(days)
        out = pd.DataFrame({
            "day": days.date,
            "platform": platform,
            "net": (roll["net"] / roll["about"].where(roll["about"] > 0)).to_numpy(),
            "n": roll["n"].astype(int).to_numpy(),
        })
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)[cols]


def render(df):
    """Streamlit tab. Controls: platform, lab, window (days), date range."""
    import plotly.express as px
    import streamlit as st

    import ui

    st.caption("Is the mood getting better or worse? Each point averages the last N days.")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        platforms = c1.multiselect("Platform", PLATFORMS, default=list(PLATFORMS),
                                   key="net_plat", format_func=ui.pretty)
        lab = c2.selectbox("Lab", LABS, key="net_lab", format_func=ui.LAB_NAMES.get)
        window = c3.slider("Rolling window (days)", 1, 14, 7, key="net_win")
        lo, hi = df["day"].min(), df["day"].max()
        rng = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi, key="net_dates")
    if not isinstance(rng, tuple) or len(rng) != 2:
        st.info("Pick a start and an end date.")
        return
    out = net_stance_series(df, lab, platforms, window, rng[0], rng[1])
    if out.empty:
        st.info("Nothing to show for these controls.")
        return
    shown = out.assign(platform=out["platform"].map(ui.pretty))
    fig = px.line(shown, x="day", y="net", color="platform", markers=True, hover_data=["n"],
                  color_discrete_map=ui.PLATFORM_COLORS)
    fig.update_yaxes(range=[-1, 1], title="Net stance (positive - negative)", tickformat="+.1f")
    fig.add_hline(y=0, line_dash="dot", line_color="#8a90a0",
                  annotation_text="neutral", annotation_position="bottom right")
    fig.update_xaxes(title=None)
    fig.update_traces(marker={"size": 4}, connectgaps=False)
    st.plotly_chart(ui.style_fig(fig, 420), width="stretch")
    summary = ui.latest_and_change(out)
    if summary:
        mcols = st.columns(len(summary))
        for mc, (platform, (now, change)) in zip(mcols, summary.items(), strict=True):
            mc.metric(f"{ui.pretty(platform)}: latest", f"{now:+.2f}",
                      delta=f"{change:+.2f} since start of range")
    small = int(((out["n"] < SMALL_N) & (out["n"] > 0)).sum())
    empty = int((out["n"] == 0).sum())
    st.caption(
        f"{small} platform-days have fewer than {SMALL_N} posts in the window (noisy); "
        f"{empty} have none (gaps). Net is weighted; n in the tooltip is raw posts."
    )
