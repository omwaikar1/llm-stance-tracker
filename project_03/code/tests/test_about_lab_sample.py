"""F.4: draw hand-label posts the model marked as about a lab, evenly per cell.

A cell is (platform, lab, model's stance toward that lab). Expected numbers are hand-counted
from the toy rows below, not computed by the code under test.
"""

import pytest

from about_lab_sample import draw_about_lab, fingerprint, split_for_annotators


def post(
    pid,
    source="bluesky",
    openai="not_about",
    anthropic="not_about",
    author=None,
    thread=None,
    text=None,
    weight=1.0,
):
    return {
        "post_id": pid,
        "source": source,
        "openai": openai,
        "anthropic": anthropic,
        "author": author or f"u-{pid}",
        "thread": thread or f"t-{pid}",
        "text": text or f"{pid[::-1]} is the text",
        "context": "",
        "day": "2026-10-01",
        "weight": weight,
    }


def pool(n, openai="negative", anthropic="not_about", source="bluesky", start=0, **kw):
    return [
        post(f"{source}-{openai}-{anthropic}-{i}", source, openai, anthropic, **kw)
        for i in range(start, start + n)
    ]


def test_takes_per_cell_posts_from_each_cell_with_matching_model_stance():
    rows = pool(5, "negative") + pool(5, "positive") + pool(5, "not_about", "neutral")
    picked = draw_about_lab(rows, per_cell=2, seed=1)
    cells = sorted((p["lab"], p["model_stance"]) for p in picked)
    assert (
        cells
        == [("anthropic", "neutral")] * 2
        + [("openai", "negative")] * 2
        + [("openai", "positive")] * 2
    )
    for p in picked:
        assert p[p["lab"]] == p["model_stance"]  # the post really has that model label


def test_not_about_posts_are_never_drawn():
    rows = pool(10, "not_about", "not_about") + pool(3, "positive")
    picked = draw_about_lab(rows, 3, seed=1)
    assert len(picked) == 3  # only the 3 about-lab posts
    assert all(p["model_stance"] != "not_about" for p in picked)


def test_cell_records_weighted_population_size():
    rows = [post(f"a{i}", "4chan", openai="negative", weight=6.0) for i in range(4)]
    rows += [post("b0", "4chan", openai="negative", weight=1.0)]
    [p] = draw_about_lab(rows, per_cell=1, seed=1)
    assert p["cell_size"] == 25.0  # 4 * 6 + 1
    assert p["cell_count"] == 5


def test_post_about_both_labs_is_drawn_once():
    both = [post(f"b{i}", openai="negative", anthropic="positive") for i in range(3)]
    rows = both + pool(3, "negative") + pool(3, "not_about", "positive")
    picked = draw_about_lab(rows, per_cell=3, seed=1)
    assert len(picked) == 6  # 3 + 3 cells, no post counted twice
    assert len({p["post_id"] for p in picked}) == 6


def test_skips_already_labelled_posts_and_texts_seen_before():
    rows = pool(4, "negative")
    rows[0]["text"] = "Same words as an earlier hand-labeled post!"
    skip_ids = {rows[1]["post_id"]}
    skip_prints = {fingerprint("same words as an earlier hand labeled post")}
    picked = draw_about_lab(
        rows, per_cell=2, seed=1, exclude_ids=skip_ids, exclude_prints=skip_prints
    )
    assert {p["post_id"] for p in picked} == {rows[2]["post_id"], rows[3]["post_id"]}


def test_at_most_one_post_per_author_or_thread():
    bsky = [post(f"x{i}", "bluesky", openai="negative", author="same-user") for i in range(5)]
    chan = [post(f"c{i}", "4chan", openai="negative", thread="same-thread") for i in range(5)]
    picked = draw_about_lab(bsky + chan, per_cell=3, seed=1, strict=False)
    assert sorted(p["source"] for p in picked) == ["4chan", "bluesky"]  # one each


def test_fails_when_a_cell_is_too_small():
    with pytest.raises(ValueError, match="openai.*negative"):
        draw_about_lab(pool(2, "negative"), per_cell=3, seed=1)


def test_same_seed_same_draw_and_different_seed_differs():
    rows = pool(30, "negative")
    a = [p["post_id"] for p in draw_about_lab(rows, 5, seed=7)]
    assert a == [p["post_id"] for p in draw_about_lab(list(reversed(rows)), 5, seed=7)]
    assert a != [p["post_id"] for p in draw_about_lab(rows, 5, seed=8)]


def test_split_gives_everyone_the_overlap_and_a_disjoint_share_of_the_rest():
    items = list(range(1, 11))  # 10 items, overlap 20% -> 2 shared, 8 split 4/4
    shares = split_for_annotators(items, ["om", "atharva"], overlap=0.2, seed=1)
    shared = set(shares["om"]) & set(shares["atharva"])
    assert len(shared) == 2
    assert len(shares["om"]) == len(shares["atharva"]) == 6
    assert set(shares["om"]) | set(shares["atharva"]) == set(items)
    assert not (set(shares["om"]) - shared) & (set(shares["atharva"]) - shared)


# --- writing the sheets ---

import csv

from about_lab_sample import write_outputs


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def drawn(n=10):
    return draw_about_lab(pool(n, "negative") + pool(n, "positive"), per_cell=n // 2, seed=1)


def test_sheets_are_blind_and_the_key_keeps_the_model_label(tmp_path):
    write_outputs(drawn(), tmp_path, ["om", "atharva"], overlap=0.2, seed=1)
    sheet = read(tmp_path / "sheet_om.csv")
    assert sheet, "sheet is empty"
    assert set(sheet[0]) == {"item", "platform", "text", "context", "openai", "anthropic", "notes"}
    assert all(r["openai"] == "" and r["anthropic"] == "" for r in sheet)  # nothing pre-filled
    key = read(tmp_path / "key.csv")
    assert {r["model_stance"] for r in key} == {"negative", "positive"}
    # both labs' model labels live in the key, so human labels for both labs can be compared
    assert {(r["model_openai"], r["model_anthropic"]) for r in key} == {
        ("negative", "not_about"),
        ("positive", "not_about"),
    }
    assert {"post_id", "lab", "cell_size", "cell_count", "annotators"} <= set(key[0])


def test_each_annotator_gets_the_overlap_and_the_key_says_who_labels_what(tmp_path):
    write_outputs(drawn(), tmp_path, ["om", "atharva"], overlap=0.2, seed=1)  # 10 posts
    om = {r["item"] for r in read(tmp_path / "sheet_om.csv")}
    at = {r["item"] for r in read(tmp_path / "sheet_atharva.csv")}
    assert len(om & at) == 2 and len(om | at) == 10
    both = [r for r in read(tmp_path / "key.csv") if r["annotators"] == "atharva om"]
    assert {r["item"] for r in both} == om & at


def test_sheets_neutralise_formula_triggers_but_the_key_keeps_the_raw_text(tmp_path):
    posts = pool(4, "negative")
    for p, t in zip(posts, ["=1+1", "@alice hi", "-5 off", "plain text"]):
        p["text"] = t
    posts[0]["context"] = "+cmd"
    write_outputs(draw_about_lab(posts, per_cell=4, seed=1), tmp_path, ["om"], overlap=0.0, seed=1)
    sheet = read(tmp_path / "sheet_om.csv")
    assert sorted(r["text"] for r in sheet) == ["'-5 off", "'=1+1", "'@alice hi", "plain text"]
    assert [r["context"] for r in sheet if r["text"] == "'=1+1"] == ["'+cmd"]
    key_text = {r["item"]: r for r in read(tmp_path / "key.csv")}
    assert set(key_text) == {r["item"] for r in sheet}  # key has no text column to corrupt


def test_an_existing_draw_is_never_overwritten(tmp_path):
    write_outputs(drawn(), tmp_path, ["om", "atharva"], overlap=0.2, seed=1)
    with pytest.raises(FileExistsError):
        write_outputs(drawn(), tmp_path, ["om", "atharva"], overlap=0.2, seed=1)


def test_three_annotators_all_get_the_overlap_and_split_the_rest_without_overlap():
    items = list(range(1, 21))  # overlap 20% -> 4 shared; 16 left -> 6/5/5
    shares = split_for_annotators(items, ["om", "atharva", "sam"], overlap=0.2, seed=1)
    shared = set(shares["om"]) & set(shares["atharva"]) & set(shares["sam"])
    assert len(shared) == 4
    assert sorted(len(v) for v in shares.values()) == [9, 9, 10]
    own = [set(v) - shared for v in shares.values()]
    assert not (own[0] & own[1] or own[0] & own[2] or own[1] & own[2])
    assert set().union(*shares.values()) == set(items)
