import json

import pytest

from snapshot import build_snapshot, last_complete_day, publish_live


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make(tmp_path, labels_for=("a", "b")):
    clean, sel, lab = tmp_path / "clean", tmp_path / "selected", tmp_path / "labels"
    posts = [{"post_id": "a", "text": "hi", "author": "u1", "matched_terms": ["Claude"], "lang": "en"},
             {"post_id": "b", "text": "yo", "author": "u2", "matched_terms": []},
             {"post_id": "c", "text": "no", "author": "u3", "matched_terms": []}]
    write(clean / "4chan/2026-10-01.jsonl", posts)
    write(sel / "4chan/2026-10-01.jsonl",
          [{"post_id": "a", "stratum": "matched", "weight": 1.0},
           {"post_id": "b", "stratum": "random", "weight": 6.0}])
    write(lab / "4chan/2026-10-01.jsonl",
          [{"post_id": p, "openai": "neutral", "anthropic": "positive", "model": "m",
            "prompt_version": "v1-x", "provider": "P", "cost": 0.1}
           for p in labels_for])
    return clean, sel, lab


def test_joins_selected_with_clean_and_labels(tmp_path):
    clean, sel, lab = make(tmp_path)
    out = tmp_path / "snap"
    manifest = build_snapshot(clean, sel, lab, out, ["4chan"], "2026-10-01", "2026-10-01", "m", "v1-x")
    rows = [json.loads(line) for line in (out / "4chan.jsonl").read_text().splitlines()]
    assert [r["post_id"] for r in rows] == ["a", "b"]  # "c" was not selected
    assert rows[0]["author"] == "u1" and rows[0]["stratum"] == "matched"
    assert rows[1]["weight"] == 6.0 and rows[1]["anthropic"] == "positive"
    assert rows[0]["day"] == "2026-10-01" and rows[0]["prompt_version"] == "v1-x"
    counts = manifest["sources"]["4chan"]
    assert (counts["selected"], counts["labelled"], counts["clean"]) == (2, 2, 3)
    assert len(counts["sha256"]) == 64
    assert counts["clean_en"] == 1


def test_fails_when_a_selected_post_has_no_label(tmp_path):
    clean, sel, lab = make(tmp_path, labels_for=("a",))
    with pytest.raises(ValueError, match="no label"):
        build_snapshot(clean, sel, lab, tmp_path / "snap", ["4chan"], "2026-10-01", "2026-10-01", "m", "v1-x")


def test_uses_only_labels_from_the_frozen_model_and_prompt(tmp_path):
    # an older-prompt label and a pilot-model label come first in the file for "a"
    other = [{"post_id": "a", "openai": "negative", "anthropic": "negative", "model": "m",
              "prompt_version": "v0-old", "provider": "P"},
             {"post_id": "a", "openai": "negative", "anthropic": "negative", "model": "pilot",
              "prompt_version": "v1-x", "provider": "P"}]
    clean, sel, lab = make(tmp_path, labels_for=())
    good = [{"post_id": p, "openai": "neutral", "anthropic": "positive", "model": "m",
             "prompt_version": "v1-x", "provider": "P"} for p in ("a", "b")]
    write(lab / "4chan/2026-10-01.jsonl", other + good)
    out = tmp_path / "snap"
    manifest = build_snapshot(clean, sel, lab, out, ["4chan"], "2026-10-01", "2026-10-01",
                              "m", "v1-x")
    rows = [json.loads(line) for line in (out / "4chan.jsonl").read_text().splitlines()]
    assert rows[0]["openai"] == "neutral" and rows[0]["anthropic"] == "positive"
    assert manifest["models"] == ["m"] and manifest["prompt_versions"] == ["v1-x"]
    assert manifest["sources"]["4chan"]["other_labels_skipped"] == 2


def test_fails_when_only_other_model_labels_exist(tmp_path):
    clean, sel, lab = make(tmp_path)
    with pytest.raises(ValueError, match="no label from m v2-new"):
        build_snapshot(clean, sel, lab, tmp_path / "snap", ["4chan"], "2026-10-01", "2026-10-01",
                       "m", "v2-new")


# --- live snapshot for the P3 tool (rebuilt after each cron run) ---


def add_day(tmp_path, day, labelled=("a", "b")):
    clean, sel, lab = tmp_path / "clean", tmp_path / "selected", tmp_path / "labels"
    write(clean / f"4chan/{day}.jsonl", [{"post_id": p, "text": p, "author": p} for p in "ab"])
    write(sel / f"4chan/{day}.jsonl", [{"post_id": p} for p in "ab"])
    write(lab / f"4chan/{day}.jsonl",
          [{"post_id": p, "openai": "neutral", "anthropic": "positive", "model": "m",
            "prompt_version": "v1-x", "provider": "P"} for p in labelled])
    return clean, sel, lab


def test_last_complete_day_skips_a_day_with_a_missing_label(tmp_path):
    add_day(tmp_path, "2026-10-01")
    _, sel, lab = add_day(tmp_path, "2026-10-02", labelled=("a",))  # b's batch failed
    assert last_complete_day(sel, lab, ["4chan"], "2026-10-01", "2026-10-02", "m", "v1-x") == "2026-10-01"


def test_last_complete_day_skips_a_day_not_selected_yet(tmp_path):
    _, sel, lab = add_day(tmp_path, "2026-10-01")
    assert last_complete_day(sel, lab, ["4chan"], "2026-10-01", "2026-10-03", "m", "v1-x") == "2026-10-01"


def test_publish_live_points_the_link_at_the_newest_complete_day(tmp_path):
    add_day(tmp_path, "2026-10-01")
    clean, sel, lab = add_day(tmp_path, "2026-10-02")
    live = tmp_path / "snapshot_live"
    publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", "2026-10-02", "m", "v1-x")
    assert live.is_symlink()
    manifest = json.loads((live / "MANIFEST.json").read_text())
    assert manifest["last_day"] == "2026-10-02"
    assert len((live / "4chan.jsonl").read_text().splitlines()) == 4


def test_republish_moves_the_link_and_keeps_only_current_and_previous(tmp_path):
    clean, sel, lab = add_day(tmp_path, "2026-10-01")
    live = tmp_path / "snapshot_live"
    for day in ("2026-10-02", "2026-10-03", "2026-10-04"):
        publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", day, "m", "v1-x")
        add_day(tmp_path, day)
    publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", "2026-10-04", "m", "v1-x")
    assert json.loads((live / "MANIFEST.json").read_text())["last_day"] == "2026-10-04"
    versions = [p for p in tmp_path.glob("snapshot_live.*") if not p.is_symlink()]
    assert len(versions) == 2  # current + the one a reader might still be using


def test_failed_build_leaves_the_previous_live_snapshot_in_place(tmp_path):
    clean, sel, lab = add_day(tmp_path, "2026-10-01")
    live = tmp_path / "snapshot_live"
    publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", "2026-10-01", "m", "v1-x")
    write(clean / "4chan/2026-10-01.jsonl", [])  # break the data: selected posts vanish
    with pytest.raises(ValueError):
        publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", "2026-10-01", "m", "v1-x")
    assert len((live / "4chan.jsonl").read_text().splitlines()) == 2
    versions = [p for p in tmp_path.glob("snapshot_live.*") if not p.is_symlink()]
    assert len(versions) == 1  # the half-built folder was removed


def test_live_snapshot_is_readable_by_teammates(tmp_path):
    # mkdtemp makes owner-only folders; teammates read the snapshot on the shared VM.
    clean, sel, lab = add_day(tmp_path, "2026-10-01")
    live = tmp_path / "snapshot_live"
    publish_live(clean, sel, lab, live, ["4chan"], "2026-10-01", "2026-10-01", "m", "v1-x")
    mode = live.resolve().stat().st_mode & 0o777
    assert mode & 0o055 == 0o055  # group and others can list and enter


def test_last_complete_day_ignores_labels_from_another_model(tmp_path):
    add_day(tmp_path, "2026-10-01")
    _, sel, lab = add_day(tmp_path, "2026-10-02")
    write(lab / "4chan/2026-10-02.jsonl",  # only labelled by the pilot model
          [{"post_id": p, "model": "pilot", "prompt_version": "v1-x"} for p in "ab"])
    assert last_complete_day(sel, lab, ["4chan"], "2026-10-01", "2026-10-02",
                             "m", "v1-x") == "2026-10-01"
