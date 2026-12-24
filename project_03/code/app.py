"""Streamlit entry point: uv run streamlit run app.py (set P3_SNAPSHOT_DIR to override data)."""

from pathlib import Path

import streamlit as st

import tab_stance
import ui
from data import DEFAULT_DIR, load_labelled, load_manifest, manifest_sha


@st.cache_data
def cached_load(snapshot_dir: str, sha: str):
    """Keyed on (dir, manifest sha): a cron rebuild changes the sha and refreshes the cache."""
    return load_labelled(Path(snapshot_dir))


st.set_page_config(page_title="OpenAI vs Anthropic stance", page_icon="📊", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

snap = Path(DEFAULT_DIR)
manifest = load_manifest(snap)
df = cached_load(str(snap), manifest_sha(snap))

st.title("What do people think of OpenAI and Anthropic?")
days = (df["day"].max() - df["day"].min()).days + 1
st.markdown(
    '<div class="subtitle">Posts from Bluesky, 4chan and YouTube, each labeled positive, '
    "neutral or negative by a language model. Pick a tab, then change the controls.</div>"
    f'<span class="badge">Data through {manifest["last_day"]}</span> '
    f'<span class="badge">{len(df):,} posts</span> '
    f'<span class="badge">{days} days</span> '
    f'<span class="badge">{df["source"].nunique()} platforms</span>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About")
    st.write(f"**Snapshot:** {manifest.get('first_day')} to {manifest['last_day']}")
    for platform, n in df["source"].value_counts().items():
        st.write(f"{ui.pretty(platform)}: {n:,} posts")
    st.caption(
        "Net stance = share of positive posts minus share of negative posts, among posts about "
        "a lab. 4chan posts are weighted so shares describe the whole board."
    )

tab1, tab2, tab3 = st.tabs(["Stance by platform", "Net stance over time", "Attention / volume"])
with tab1:
    tab_stance.render(df)
with tab2:
    try:
        import tab_net
        tab_net.render(df)
    except ImportError:
        st.warning("not built yet")
with tab3:
    try:
        import tab_volume
        tab_volume.render(df)
    except ImportError:
        st.warning("not built yet")
