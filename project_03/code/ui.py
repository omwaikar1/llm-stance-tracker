"""Shared look for the tool: colours, display names, chart style and small summary helpers."""

import pandas as pd

PLATFORM_NAMES = {"bluesky": "Bluesky", "4chan": "4chan /g/", "youtube": "YouTube"}
PLATFORM_COLORS = {"Bluesky": "#3b82f6", "4chan /g/": "#16a34a", "YouTube": "#f59e0b"}
STANCE_COLORS = {"negative": "#e5484d", "neutral": "#c9ced8", "positive": "#2fa67c"}
LAB_NAMES = {"openai": "OpenAI", "anthropic": "Anthropic"}

CSS = """
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
h1 {font-weight: 750; letter-spacing: -0.02em; font-size: 2.1rem; margin-bottom: 0.1rem;}
.subtitle {color: #5b6270; font-size: 1.05rem; margin-bottom: 0.8rem;}
.badge {display: inline-block; background: #eef0ff; color: #4338ca; border-radius: 999px;
        padding: 0.2rem 0.8rem; font-size: 0.85rem; font-weight: 600; margin: 0 0.3rem 1rem 0;}
[data-testid="stMetric"] {background: #f3f4f9; border-radius: 12px; padding: 0.8rem 1rem;}
[data-testid="stTabs"] button p {font-size: 1.05rem; font-weight: 600;}
.takeaway {background: #f3f4f9; border-left: 4px solid #4f46e5; border-radius: 6px;
           padding: 0.6rem 1rem; margin: 0.4rem 0 1rem 0; color: #1f2430;}
</style>
"""


def pretty(platform):
    return PLATFORM_NAMES.get(platform, platform)


def style_fig(fig, height=380):
    """One chart style for every tab: clean background, legend on top, shared hover."""
    fig.update_layout(
        template="plotly_white", height=height, margin={"t": 40, "b": 10, "l": 10, "r": 10},
        legend={"orientation": "h", "y": 1.12, "x": 0, "title": None},
        font={"size": 14}, hovermode="closest",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eceef3", zeroline=False)
    return fig


def stance_takeaway(table, lab_name):
    """One sentence from a tab-1 table: which platform is least / most negative."""
    if table is None or len(table) < 2:
        return ""
    least = table.loc[table["negative"].idxmin()]
    most = table.loc[table["negative"].idxmax()]
    return (f"Toward {lab_name}, {pretty(least['source'])} is the least negative platform "
            f"({least['negative']:.0f}% negative) and {pretty(most['source'])} the most "
            f"({most['negative']:.0f}%).")


def latest_and_change(series):
    """Per platform: last net-stance value and its change since the first value in the range."""
    out = {}
    for platform, g in series.dropna(subset=["net"]).groupby("platform"):
        out[platform] = (float(g["net"].iloc[-1]), float(g["net"].iloc[-1] - g["net"].iloc[0]))
    return out


def peak_days(series):
    """Per platform: (day, count) of its busiest day."""
    out = {}
    for platform, g in series.groupby("platform"):
        row = g.loc[g["count"].idxmax()]
        out[platform] = (row["day"], float(row["count"]))
    return out


def totals(series):
    return series.groupby("platform")["count"].sum().to_dict() if len(series) else {}


def fmt_day(day):
    return pd.Timestamp(day).strftime("%b %d")
