import csv

from validate import load_blind


def test_load_blind_has_no_label_columns(tmp_path):
    sheet, key = tmp_path / "s.csv", tmp_path / "k.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "platform", "text", "context", "openai", "anthropic", "toxic", "notes"])
        w.writerow(["2", "4chan", "b", "", "negative", "neutral", "yes", "n"])
        w.writerow(["1", "bluesky", "a", "ctx", "positive", "positive", "no", ""])
    with open(key, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "post_id", "source", "stratum", "weight", "day"])
        w.writerow(["1", "p1", "bluesky", "all", "1.0", "2026-10-01"])
        w.writerow(["2", "p2", "4chan", "matched", "1.0", "2026-10-02"])
    posts = load_blind(sheet, key)
    assert [p["item"] for p in posts] == ["1", "2"]
    assert set(posts[0]) == {"item", "source", "post_id", "text", "context"}
    assert posts[1]["post_id"] == "p2"
