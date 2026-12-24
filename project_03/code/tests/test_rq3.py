import json

import numpy as np
import pandas as pd
import pytest

from rq3 import exact_sign_p, permutation_test
from rq3_bias import CELLS, HUMAN_LABELS
from stance_data import SOURCES


def test_missing_platform_cannot_produce_global_p_value():
    posts = pd.DataFrame([
        {"source": "bluesky", "openai": "positive", "anthropic": "neutral", "weight": 1},
    ])
    gaps, result = permutation_test(posts, np.random.default_rng(515))
    assert gaps.loc[0, "gap"] == -1
    assert result == {"spread": None, "p_value": None, "permutations": 0}


@pytest.mark.parametrize("counts, expected", [((0, 0), None), ((4, 0), 0.125), ((3, 1), 0.625)])
def test_two_sided_sign_test(counts, expected):
    assert exact_sign_p(*counts) == expected


def test_rq3_cli_uses_sampling_weights_and_corrects_false_positives(tmp_path, monkeypatch):
    import sys

    from rq3 import main

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "MANIFEST.json").write_text(json.dumps({
        "first_day": "2026-11-30", "last_day": "2026-11-30",
    }))
    for source in SOURCES:
        posts = [
            {
                "post_id": str(i), "source": source, "day": "2026-11-30",
                "created_at": "2026-11-30T12:00:00Z", "author": str(i), "thread": str(i),
                "weight": weight, "openai": label, "anthropic": "positive",
            }
            for i, (label, weight) in enumerate(zip(HUMAN_LABELS[:3], [1, 1, 4]))
        ]
        (snapshot / f"{source}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in posts))

    key, sheet = [], []
    for item, (source, lab, label) in enumerate(CELLS, start=1):
        key.append({
            "item": item, "source": source, "lab": lab, "model_stance": label,
            f"model_{lab}": label, "annotators": "atharva om sam",
        })
        human = "not_about" if lab == "openai" and label == "positive" else label
        sheet.append({"item": item, "platform": source, "openai": human, "anthropic": human})
    pd.DataFrame(key).to_csv(tmp_path / "key.csv", index=False)
    for name in ("sam", "om", "atharva"):
        pd.DataFrame(sheet).to_csv(tmp_path / f"sheet_{name}_labeled.csv", index=False)
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "rq3.py", "--snapshot", str(snapshot), "--out", str(out), "--labels", str(tmp_path),
        "--permutations", "99", "--bootstraps", "99",
    ])
    main()

    bias = pd.read_csv(out / "rq3_bias.csv")
    assert bias["gap"].tolist() == [0.5] * 3
    assert (bias["observed_ci_low"] < bias["gap"]).all()
    assert (bias["observed_ci_high"] > bias["gap"]).all()
    paired = pd.read_csv(out / "rq3_paired.csv")
    assert paired["favors_anthropic"].tolist() == [2] * 3
    assert paired["favors_openai"].tolist() == [0] * 3
    assert paired["ties"].tolist() == [1] * 3
    assert bias["corrected_gap"].tolist() == [1.5] * 3
    assert bias["ci_low"].tolist() == bias["ci_high"].tolist() == [1.5] * 3
    assert json.loads((out / "rq3_test.json").read_text())["p_value"] == 1
