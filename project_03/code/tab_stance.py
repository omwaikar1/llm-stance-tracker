"""Tab 1: weighted stance shares per platform."""

import pandas as pd

STANCES = ["positive", "neutral", "negative"]
LABS = {"OpenAI": "openai", "Anthropic": "anthropic"}
COLORS = {"positive": "#2a9d8f", "neutral": "#9a9a9a", "negative": "#d1495b"}


def stance_table(df, lab, platforms, start, end):
    """Per platform: n (weighted posts about the lab) and weighted % positive/neutral/negative.

    Only posts where `lab` != "not_about", day in [start, end] inclusive. Platforms with no
    such posts are dropped.
    """
    m = df["source"].isin(platforms) & (df["day"] >= start) & (df["day"] <= end)
    sub = df[m & (df[lab] != "not_about")]
    rows = []
    for source, g in sub.groupby("source"):
        n = g["weight"].astype(float).sum()
        row = {"source": source, "n": n}
        for s in STANCES:
            row[s] = 100 * g.loc[g[lab] == s, "weight"].astype(float).sum() / n
        rows.append(row)
    return pd.DataFrame(rows, columns=["source", "n", *STANCES])


def render(df):
    import plotly.graph_objects as go
    import streamlit as st

    import ui

    st.caption("How positive, neutral or negative are posts about each lab on each platform?")
    platforms = sorted(df["source"].unique())
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        chosen = c1.multiselect("Platforms", platforms, default=platforms, key="stance_plat",
                                format_func=ui.pretty)
        lab_choice = c2.radio("Lab", ["OpenAI", "Anthropic", "Both"], horizontal=True,
                              key="stance_lab")
        lo, hi = min(df["day"]), max(df["day"])
        rng = c3.date_input("Date range", (lo, hi), min_value=lo, max_value=hi,
                            key="stance_dates")
    if not isinstance(rng, tuple) or len(rng) != 2:
        st.info("Pick a start and end date.")
        return
    start, end = rng
    labs = list(LABS) if lab_choice == "Both" else [lab_choice]
    cols = st.columns(len(labs))
    for col, name in zip(cols, labs, strict=True):
        t = stance_table(df, LABS[name], chosen, start, end)
        with col:
            st.subheader(name)
            if t.empty:
                st.write("No posts about this lab in the selection.")
                continue
            t = t.assign(label=t["source"].map(ui.pretty))
            fig = go.Figure()
            for s in ("negative", "neutral", "positive"):
                fig.add_bar(y=t["label"], x=t[s], name=s.capitalize(), orientation="h",
                            marker_color=ui.STANCE_COLORS[s], text=t[s].round(0).astype(int),
                            texttemplate="%{text}%", textposition="inside",
                            hovertemplate="%{y}: %{x:.1f}%<extra>" + s + "</extra>")
            fig.update_layout(barmode="stack", xaxis_title="% of posts about the lab",
                              xaxis_range=[0, 100])
            fig.update_yaxes(autorange="reversed", title=None)
            st.plotly_chart(ui.style_fig(fig, 300), width="stretch")
            st.markdown(f'<div class="takeaway">{ui.stance_takeaway(t, name)}</div>',
                        unsafe_allow_html=True)
            net = t.assign(net=t["positive"] - t["negative"])
            st.caption("Net stance = % positive minus % negative")
            mcols = st.columns(len(net))
            for mc, (_, r) in zip(mcols, net.iterrows(), strict=True):
                mc.metric(ui.pretty(r["source"]), f"{r['net']:+.0f} pts",
                          help=f"{r['n']:,.0f} posts (weighted) about {name}")
            with st.expander("Show table"):
                st.dataframe(t.drop(columns="label").round(1), hide_index=True)
