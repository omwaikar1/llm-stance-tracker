"""Data layer: manifest, loader, net_stance. Fixtures are tiny hand-written snapshots."""

import hashlib
import json
from datetime import date

import pytest

from data import DEFAULT_DIR, load_labelled, load_manifest, manifest_sha, net_stance


def row(pid, source, day, openai, anthropic, weight=1):
    return {"post_id": pid, "source": source, "day": day,
            "created_at": f"{day}T12:00:00+00:00", "author": "a", "thread": "t",
            "weight": weight, "openai": openai, "anthropic": anthropic}


@pytest.fixture
def snap(tmp_path):
    rows = {
        "bluesky": [row("b1", "bluesky", "2026-10-01", "positive", "not_about")],
        "4chan": [row("c1", "4chan", "2026-10-02", "negative", "neutral", weight=5)],
        "youtube": [row("y1", "youtube", "2026-10-03", "neutral", "positive")],
    }
    for name, rs in rows.items():
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rs) + "\n")
    (tmp_path / "MANIFEST.json").write_text(json.dumps(
        {"built_at": "x", "first_day": "2026-10-01", "last_day": "2026-10-03", "sources": {}}))
    return tmp_path


def test_manifest_sha_is_sha256_of_bytes(snap):
    expected = hashlib.sha256((snap / "MANIFEST.json").read_bytes()).hexdigest()
    assert manifest_sha(snap) == expected


def test_manifest_sha_changes_when_manifest_changes(snap):
    before = manifest_sha(snap)
    (snap / "MANIFEST.json").write_text('{"last_day": "2026-10-04"}')
    assert manifest_sha(snap) != before


def test_load_manifest(snap):
    assert load_manifest(snap)["last_day"] == "2026-10-03"


def test_load_labelled_all_sources_parses_types(snap):
    df = load_labelled(snap)
    assert len(df) == 3
    assert str(df["created_at"].dt.tz) == "UTC"
    assert df.loc[df.post_id == "c1", "day"].iloc[0] == date(2026, 10, 2)
    assert df.loc[df.post_id == "c1", "weight"].iloc[0] == 5


def test_load_labelled_subset(snap):
    df = load_labelled(snap, ["bluesky", "youtube"])
    assert sorted(df["source"]) == ["bluesky", "youtube"]


def test_default_dir_is_a_path():
    assert DEFAULT_DIR.name  # env override or ~/p2_data/snapshot_live


def test_net_stance_weighted_neutral_in_denominator(snap):
    import pandas as pd
    df = pd.DataFrame({
        "weight": [1, 1, 2, 1, 4],
        "openai": ["positive", "negative", "neutral", "not_about", "positive"],
    })
    # about weight = 1+1+2+4 = 8 ; (5 pos - 1 neg)/8 = 50 pp
    assert net_stance(df, "openai") == pytest.approx(50.0)


def test_net_stance_nothing_about_is_nan():
    import math

    import pandas as pd
    df = pd.DataFrame({"weight": [1], "openai": ["not_about"]})
    assert math.isnan(net_stance(df, "openai"))
