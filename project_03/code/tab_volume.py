"""Tab: attention / volume (daily posts that mention a lab)."""

import pandas as pd

LABS = ("openai", "anthropic")
PLATFORMS = ("bluesky", "4chan", "youtube")


def volume_series(df, lab, platforms, start, end):
    """Daily estimated count of posts mentioning `lab` (label != not_about) per platform.

    Each post counts `weight` (4chan random-stratum posts stand in for ~5-9 posts),
    so 4chan values are estimated totals. Days without posts are zero-filled.
    """
    cols = ["day", "platform", "count"]
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    d = df[df["source"].isin(platforms) & (df[lab] != "not_about")]
    parts = []
    for platform in platforms:
        if (df["source"] == platform).sum() == 0:
            continue
        sub = d[d["source"] == platform]
        daily = sub.assign(day=pd.to_datetime(sub["day"])).groupby("day")["weight"].sum()
        daily = daily.astype(float).reindex(days, fill_value=0.0)
        parts.append(pd.DataFrame({"day": days.date, "platform": platform,
                                   "count": daily.to_numpy()}))
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)[cols]


def render(df):
    """Streamlit tab. Controls: platform, lab, date range, log/linear axis."""
    import plotly.express as px
    import streamlit as st

    import ui

    st.caption("How much are people talking about the lab each day? Spikes usually follow news.")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        platforms = c1.multiselect("Platform", PLATFORMS, default=list(PLATFORMS),
                                   key="vol_plat", format_func=ui.pretty)
        lab = c2.selectbox("Lab", LABS, key="vol_lab", format_func=ui.LAB_NAMES.get)
        axis = c3.radio("Axis", ("linear", "log"), horizontal=True, key="vol_axis")
        lo, hi = df["day"].min(), df["day"].max()
        rng = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi, key="vol_dates")
    if not isinstance(rng, tuple) or len(rng) != 2:
        st.info("Pick a start and an end date.")
        return
    out = volume_series(df, lab, platforms, rng[0], rng[1])
    if out.empty:
        st.info("Nothing to show for these controls.")
        return
    shown = out.assign(platform=out["platform"].map(ui.pretty))
    fig = px.line(shown, x="day", y="count", color="platform",
                  color_discrete_map=ui.PLATFORM_COLORS)
    fig.update_yaxes(type=axis, title="Posts per day")
    fig.update_xaxes(title=None)
    fig.update_traces(line={"width": 2})
    st.plotly_chart(ui.style_fig(fig, 420), width="stretch")
    peaks, totals = ui.peak_days(out), ui.totals(out)
    mcols = st.columns(len(peaks))
    for mc, (platform, (day, count)) in zip(mcols, peaks.items(), strict=True):
        mc.metric(f"{ui.pretty(platform)}: busiest day", ui.fmt_day(day),
                  help=f"{count:,.0f} posts that day; {totals[platform]:,.0f} in the range")
    st.caption("4chan counts are weighted estimates of all matching posts. "
               "On a log axis, zero days are not drawn.")
