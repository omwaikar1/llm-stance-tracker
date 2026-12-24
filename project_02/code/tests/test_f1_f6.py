import json
import math

from analysis.atharva_f1_f6 import (
    concentration_curve,
    scan,
    share_of_top,
    summarize,
)


def write_day(root, source, day, rows):
    path = root / source
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{day}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "not json\n\n", encoding="utf-8")


def test_scan_counts_posts_per_day_and_per_unit(tmp_path):
    write_day(tmp_path, "bluesky", "2026-10-01",
              [{"author": "a", "thread": "t1"}, {"author": "a", "thread": "t2"},
               {"author": "b", "thread": "t3"}])
    write_day(tmp_path, "bluesky", "2026-10-02", [{"author": "a", "thread": "t4"}])
    write_day(tmp_path, "4chan", "2026-10-01",
              [{"author": None, "thread": "g/1"}, {"author": None, "thread": "g/1"},
               {"author": None, "thread": "g/2"}])
    per_day, per_unit = scan(tmp_path)
    assert per_day["bluesky"] == {"2026-10-01": 3, "2026-10-02": 1}
    assert per_day["4chan"] == {"2026-10-01": 3}
    assert per_day["youtube"] == {}  # missing source folder: no crash
    assert per_unit["bluesky"] == {"a": 3, "b": 1}
    assert per_unit["4chan"] == {"g/1": 2, "g/2": 1}  # 4chan counts threads, not authors


def test_posts_without_author_count_for_f1_only(tmp_path):
    write_day(tmp_path, "youtube", "2026-10-01", [{"author": None, "thread": "v"}, {"author": "x"}])
    per_day, per_unit = scan(tmp_path)
    assert per_day["youtube"]["2026-10-01"] == 2
    assert per_unit["youtube"] == {"x": 1}


def test_concentration_curve_is_ranked_cumulative():
    x, y = concentration_curve({"a": 6, "b": 3, "c": 1})
    assert list(x) == [0, 1 / 3, 2 / 3, 1]
    assert [round(v, 3) for v in y] == [0, 0.6, 0.9, 1.0]


def test_concentration_curve_equal_activity_is_diagonal():
    x, y = concentration_curve({"a": 2, "b": 2, "c": 2, "d": 2})
    assert all(math.isclose(a, b) for a, b in zip(x, y, strict=True))


def test_share_of_top():
    counts = {str(i): 1 for i in range(99)} | {"big": 101}  # 100 accounts, 200 posts
    assert share_of_top(counts, k=1) == 101 / 200
    assert share_of_top(counts, fraction=0.01) == 101 / 200  # top 1% of 100 = 1 account
    assert math.isnan(share_of_top({}, k=1))


def test_summarize_one_row_per_source(tmp_path):
    write_day(tmp_path, "bluesky", "2026-10-01", [{"author": "a"}, {"author": "b"}])
    per_day, per_unit = scan(tmp_path)
    rows = {r["source"]: r for r in summarize(per_day, per_unit)}
    assert rows["bluesky"]["units"] == 2 and rows["bluesky"]["unit"] == "author"
    assert rows["4chan"]["unit"] == "thread" and rows["4chan"]["units"] == 0


def test_scan_keeps_only_days_inside_the_window(tmp_path):
    for day in ("2026-09-24", "2026-09-28", "2026-11-10", "2026-11-11"):
        write_day(tmp_path, "4chan", day, [{"thread": "g/1"}])
    per_day, per_unit = scan(tmp_path, "2026-09-28", "2026-11-10")
    assert sorted(per_day["4chan"]) == ["2026-09-28", "2026-11-10"]
    assert per_unit["4chan"] == {"g/1": 2}
