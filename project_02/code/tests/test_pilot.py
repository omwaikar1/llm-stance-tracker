import csv
import json
import math

from agreement import cohen_kappa
from pilot import load_calibration, run_model, score


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # textbook example: p_o = 0.7, p_e = 0.5 -> kappa = 0.4
    x = ["y"] * 5 + ["n"] * 5
    y = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert math.isclose(cohen_kappa(x, y), 0.4)


def test_kappa_undefined_when_both_constant():
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_load_joins_sheet_and_key(tmp_path):
    write(tmp_path / "s.csv", [{"item": "2", "platform": "4chan", "text": "t2", "context": "",
                                "openai": "neutral", "anthropic": "not_about", "toxic": "no",
                                "notes": ""},
                               {"item": "1", "platform": "bluesky", "text": "t1", "context": "c",
                                "openai": "positive", "anthropic": "neutral", "toxic": "no",
                                "notes": ""}])
    write(tmp_path / "k.csv", [{"item": "1", "post_id": "p1", "source": "bluesky",
                                "stratum": "all", "weight": "1", "day": "2026-10-01"},
                               {"item": "2", "post_id": "g/2", "source": "4chan",
                                "stratum": "random", "weight": "6", "day": "2026-10-02"}])
    posts = load_calibration(tmp_path / "s.csv", tmp_path / "k.csv")
    assert [p["post_id"] for p in posts] == ["p1", "g/2"]  # item order
    assert posts[0]["context"] == "c" and posts[1]["source"] == "4chan"


def fake_send(answer_for):
    def send(payload):
        n = len(json.loads(payload["messages"][1]["content"])["posts"])
        labels = [{"id": i, "openai": answer_for, "anthropic": "not_about"}
                  for i in range(1, n + 1)]
        return {"choices": [{"message": {"content": json.dumps({"labels": labels})}}],
                "usage": {"cost": 0.001, "prompt_tokens": 10, "completion_tokens": 5},
                "provider": "P", "model": "m"}
    return send


def test_run_model_batches_of_20_and_score():
    posts = [{"item": str(i), "source": "bluesky", "post_id": f"p{i}", "text": "x",
              "context": "", "openai": "neutral" if i % 2 else "negative",
              "anthropic": "not_about"} for i in range(1, 41)]
    rows, stats = run_model(posts, "m", "P", "prompt", "v1-x", fake_send("neutral"))
    assert len(rows) == 40 and stats["failed_batches"] == 0
    assert math.isclose(stats["cost"], 0.002)  # two batches of 20
    s = score(posts, rows)
    assert s["openai_agree"] == 0.5 and s["anthropic_agree"] == 1.0
    assert s["labelled"] == 40


def test_weighted_kappa_equals_repeating_items():
    a, b = ["y", "y", "n", "n"], ["y", "n", "n", "n"]
    rep_a, rep_b = ["y"] * 3 + a[1:], ["y"] * 3 + b[1:]
    assert math.isclose(cohen_kappa(a, b, [3, 1, 1, 1]), cohen_kappa(rep_a, rep_b))


def test_agreed_rows_skip_unresolved_posts():
    from agreement import agreed_rows

    def post(model):
        return {"model": {"openai": model, "anthropic": "not_about"},
                "key": {"source": "bluesky", "stratum": "all", "weight": "1.0"}}

    data = {"1": post("positive"), "2": post("negative"), "3": post("neutral")}
    agreed = {"1": {"openai": "positive", "anthropic": "not_about", "basis": "agree"},
              "2": {"openai": "positive", "anthropic": "not_about", "basis": "settled"},
              "3": {"openai": "", "anthropic": "", "basis": "unresolved"}}
    row = next(r for r in agreed_rows(data, agreed)
               if r["subset"] == "all" and r["lab"] == "openai")
    assert row["n"] == 2 and row["agree"] == 0.5
