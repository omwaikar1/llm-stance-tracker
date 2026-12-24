"""T2 stance distribution, F3 stance by platform, F4 net stance over time.

Reads the frozen snapshot through analysis.load.load_labelled (the same posts and labels
as every other table and figure). 4chan is a stratified sample, so every 4chan share
and mean uses the `weight` column; bootstrap resampling is done within stratum.

  net stance = share positive - share negative, among posts about the lab
  about the lab = the classifier did not label the post "not_about" for that lab

- T2: one row per platform and lab: posts labelled, share about the lab, share
  positive / neutral / negative among those, net stance with a 95% bootstrap interval.
  4chan appears weighted overall and, separately, per stratum.
- F3: x = platform; y = share of all labelled posts that are about the lab, stacked
  positive / neutral / negative; one panel per lab (4chan weighted).
- F4: x = day; y = net stance over a trailing 7-day window; one line per lab; one panel
  per platform; shaded 95% bootstrap band (posts resampled within the window); dashed
  vertical lines at volume spikes (days far above Bluesky's typical daily volume).

Writes F3_stance_by_platform.png, F4_net_stance_over_time.png, T2_stance_distribution.csv,
F4_net_stance.csv and F4_events.csv to --output-dir, and t2_table.tex to --tex-dir.

  uv run python analysis/atharva_t2_f3_f4.py
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

SOURCES = ("bluesky", "4chan", "youtube")
LABS = ("openai", "anthropic")
STANCES = ("positive", "neutral", "negative")
LAB_NAME = {"openai": "OpenAI", "anthropic": "Anthropic"}
SOURCE_NAME = {"bluesky": "Bluesky", "4chan": "4chan /g/", "youtube": "YouTube"}
STANCE_COLOR = {"positive": "#2a78d6", "neutral": "#c3c7cd", "negative": "#eb6834"}
LAB_COLOR = {"openai": "#2a78d6", "anthropic": "#eb6834"}
WINDOW_DAYS = 7
MIN_ABOUT = 20  # a window with fewer posts about the lab is left blank, not drawn
BOOT_T2, BOOT_F4 = 500, 200
SEED = 415
DEFAULT_OUT = CODE_DIR.parent / "report" / "figures"
DEFAULT_TEX = CODE_DIR.parent / "report"


def prepare(df):
    """Keep what is needed; add `date` (datetime) and numeric helper columns per lab."""
    out = df[["source", "day", "stratum", "weight", *LABS]].copy()
    out["date"] = pd.to_datetime(out["day"])
    out["weight"] = out["weight"].astype(float)
    for lab in LABS:
        about = out[lab] != "not_about"
        out[f"{lab}_about"] = about.astype(float) * out["weight"]
        out[f"{lab}_net"] = (
            (out[lab] == "positive").astype(float) - (out[lab] == "negative").astype(float)
        ) * out["weight"]
    return out


def net_stance(sub, lab):
    """Weighted (positive - negative) / about, or NaN if nothing is about the lab."""
    about = sub[f"{lab}_about"].sum()
    return sub[f"{lab}_net"].sum() / about if about else float("nan")


def stance_shares(sub, lab):
    """Weighted shares among posts about the lab, and of all posts that are about it."""
    total = sub["weight"].sum()
    about = sub[f"{lab}_about"].sum()
    out = {"pct_about": 100 * about / total if total else float("nan")}
    for stance in STANCES:
        mass = sub.loc[sub[lab] == stance, "weight"].sum()
        out[stance] = 100 * mass / about if about else float("nan")
        out[f"{stance}_of_all"] = 100 * mass / total if total else float("nan")
    return out


def bootstrap_net(sub, lab, rng, boot):
    """95% interval for net stance, resampling posts within each stratum."""
    parts = []
    for _, group in sub.groupby("stratum"):
        parts.append((group[f"{lab}_net"].to_numpy(), group[f"{lab}_about"].to_numpy()))
    parts = [(v, a) for v, a in parts if len(v)]
    if not parts or sum(a.sum() for _, a in parts) == 0:
        return float("nan"), float("nan")
    values = np.empty(boot)
    for b in range(boot):
        sv = sa = 0.0
        for v, a in parts:
            idx = rng.integers(0, len(v), len(v))
            sv += v[idx].sum()
            sa += a[idx].sum()
        values[b] = sv / sa if sa else np.nan
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def t2_groups(df):
    """(row label, subset) pairs: three platforms plus the two 4chan strata."""
    chan = df[df["source"] == "4chan"]
    return [
        ("Bluesky", df[df["source"] == "bluesky"]),
        ("4chan (weighted)", chan),
        ("4chan, term-matched", chan[chan["stratum"] == "matched"]),
        ("4chan, random sample", chan[chan["stratum"] == "random"]),
        ("YouTube", df[df["source"] == "youtube"]),
    ]


def build_t2(df, rng, boot=BOOT_T2):
    rows = []
    for name, sub in t2_groups(df):
        for lab in LABS:
            about_n = int((sub[lab] != "not_about").sum())
            lo, hi = bootstrap_net(sub, lab, rng, boot)
            rows.append({
                "platform": name, "lab": LAB_NAME[lab], "n_labelled": len(sub),
                "n_about": about_n, **stance_shares(sub, lab),
                "net": 100 * net_stance(sub, lab), "net_lo": 100 * lo, "net_hi": 100 * hi,
            })
    return pd.DataFrame(rows)


def t2_latex(t2):
    lines = [
        r"\small",
        r"\begin{tabular}{llrrrrrrl}",
        r"\toprule",
        (r"Platform & Lab & Posts & About (\%) & $n$ about & Pos.\ (\%) & Neu.\ (\%) & "
         r"Neg.\ (\%) & Net stance [95\% CI] \\"),
        r"\midrule",
    ]
    last = None
    for row in t2.itertuples():
        if last is not None and row.platform != last:
            lines.append(r"\addlinespace")
        platform = row.platform.replace("&", r"\&") if row.platform != last else ""
        last = row.platform
        lines.append(
            f"{platform} & {row.lab} & {row.n_labelled:,} & {row.pct_about:.1f} & "
            f"{row.n_about:,} & {row.positive:.1f} & {row.neutral:.1f} & {row.negative:.1f} & "
            f"{row.net:+.1f} [{row.net_lo:+.1f}, {row.net_hi:+.1f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def detect_spikes(df, source="bluesky", z=3.0):
    """Days whose volume is far above the typical day: robust z-score (median, MAD) > z."""
    daily = df[df["source"] == source].groupby("date").size()
    median = daily.median()
    mad = (daily - median).abs().median()
    if not mad:
        return pd.DataFrame(columns=["day", "posts", "robust_z"])
    score = (daily - median) / (1.4826 * mad)
    hits = score[score > z]
    return pd.DataFrame({"day": hits.index.strftime("%Y-%m-%d"), "posts": daily[hits.index].values,
                         "robust_z": hits.round(1).values})


def rolling_net(df, source, lab, rng, boot=BOOT_F4, window=WINDOW_DAYS):
    """Trailing-window net stance per day with a bootstrap band, for one source and lab."""
    sub = df[df["source"] == source]
    if sub.empty:
        return pd.DataFrame()
    days = pd.date_range(sub["date"].min() + pd.Timedelta(days=window - 1), sub["date"].max())
    rows = []
    for day in days:
        win = sub[(sub["date"] > day - pd.Timedelta(days=window)) & (sub["date"] <= day)]
        n_about = int((win[lab] != "not_about").sum())
        if n_about < MIN_ABOUT:
            rows.append({"day": day, "n_about": n_about, "net": np.nan, "lo": np.nan,
                         "hi": np.nan})
            continue
        lo, hi = bootstrap_net(win, lab, rng, boot)
        rows.append({"day": day, "n_about": n_about, "net": net_stance(win, lab),
                     "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def style(ax):
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7)


def plot_f3(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.5), sharey=True)
    for ax, lab in zip(axes, LABS):
        for i, source in enumerate(SOURCES):
            shares = stance_shares(df[df["source"] == source], lab)
            bottom = 0.0
            for stance in STANCES:
                height = shares[f"{stance}_of_all"]
                ax.bar(i, height, bottom=bottom, color=STANCE_COLOR[stance], width=0.7,
                       label=stance if i == 0 else None)
                bottom += height
        ax.set_xticks(range(len(SOURCES)))
        ax.set_xticklabels([SOURCE_NAME[s].split()[0] for s in SOURCES], fontsize=6.5)
        ax.set_title(LAB_NAME[lab], fontsize=8)
        style(ax)
    axes[0].set_ylabel("% of posts about the lab", fontsize=7.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=6.5, loc="lower center", ncol=3)
    fig.tight_layout(pad=0.4, rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_f4(series, events, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, source in zip(axes, SOURCES):
        for lab in LABS:
            s = series[(series["source"] == source) & (series["lab"] == lab)]
            if s.empty:
                continue
            ax.fill_between(s["day"], 100 * s["lo"], 100 * s["hi"], color=LAB_COLOR[lab],
                            alpha=0.2, lw=0)
            ax.plot(s["day"], 100 * s["net"], color=LAB_COLOR[lab], lw=1.2,
                    label=LAB_NAME[lab])
        for k, day in enumerate(events, 1):
            ax.axvline(pd.Timestamp(day), color="#6b7280", ls="--", lw=0.7)
            ax.text(pd.Timestamp(day), 1.0, str(k), transform=ax.get_xaxis_transform(),
                    fontsize=6, ha="center", va="bottom", color="#6b7280")
        ax.axhline(0, color="#9ca3af", lw=0.6)
        ax.set_title(SOURCE_NAME[source], fontsize=8, pad=9)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        style(ax)
    axes[0].set_ylabel("Net stance (pos. - neg., %)", fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tex-dir", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--events", help="comma-separated YYYY-MM-DD, instead of detected spikes")
    args = parser.parse_args()

    from analysis.load import load_labelled

    df = prepare(load_labelled())
    rng = np.random.default_rng(SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t2 = build_t2(df, rng)
    t2.to_csv(args.output_dir / "T2_stance_distribution.csv", index=False, float_format="%.3f")
    (args.tex_dir / "t2_table.tex").write_text(t2_latex(t2), encoding="utf-8")
    plot_f3(df, args.output_dir / "F3_stance_by_platform.png")

    spikes = detect_spikes(df)
    spikes.to_csv(args.output_dir / "F4_events.csv", index=False)
    events = args.events.split(",") if args.events else list(spikes["day"])
    frames = []
    for source in SOURCES:
        for lab in LABS:
            s = rolling_net(df, source, lab, rng)
            if not s.empty:
                frames.append(s.assign(source=source, lab=lab))
    series = pd.concat(frames, ignore_index=True)
    series.to_csv(args.output_dir / "F4_net_stance.csv", index=False, float_format="%.4f")
    plot_f4(series, events, args.output_dir / "F4_net_stance_over_time.png")

    print(t2.round(1).to_string(index=False))
    print("\nVolume spikes (F4 markers):\n", spikes.to_string(index=False))
    print("Saved to:", args.output_dir)


if __name__ == "__main__":
    main()
