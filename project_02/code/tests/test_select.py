from conftest import read_jsonl, write_jsonl

from select_posts import select_day


def clean_row(post_id, lang):
    return {"post_id": post_id, "source": "bluesky", "text": "hi Claude", "context": "",
            "lang": lang, "author": "a"}


def test_bluesky_keeps_every_english_post(tmp_path):
    clean_dir, out_dir = tmp_path / "clean", tmp_path / "selected"
    write_jsonl(clean_dir / "bluesky" / "2026-10-20.jsonl",
                [clean_row("1", "en"), clean_row("2", "fr"), clean_row("3", None),
                 clean_row("4", "en")])

    n = select_day("bluesky", "2026-10-20", clean_dir, out_dir)

    rows = read_jsonl(out_dir / "bluesky" / "2026-10-20.jsonl")
    assert n == 2
    assert rows == [
        {"post_id": "1", "source": "bluesky", "stratum": "all", "weight": 1.0,
         "text": "hi Claude", "context": ""},
        {"post_id": "4", "source": "bluesky", "stratum": "all", "weight": 1.0,
         "text": "hi Claude", "context": ""},
    ]


def chan_row(post_id, lang="en", terms=()):
    return {"post_id": post_id, "source": "4chan", "text": f"post {post_id}", "context": "",
            "lang": lang, "matched_terms": list(terms)}


def chan_day(n_matched, n_other):
    rows = [chan_row(f"m{i}", terms=["Claude"]) for i in range(n_matched)]
    rows += [chan_row(f"o{i}") for i in range(n_other)]
    return rows + [chan_row("fr", lang="fr", terms=["Claude"]), chan_row("none", lang=None)]


def test_4chan_keeps_all_matched_and_samples_others(tmp_path):
    clean_dir, out_dir = tmp_path / "clean", tmp_path / "selected"
    write_jsonl(clean_dir / "4chan" / "2026-10-20.jsonl", chan_day(3, 2500))

    n = select_day("4chan", "2026-10-20", clean_dir, out_dir)

    rows = read_jsonl(out_dir / "4chan" / "2026-10-20.jsonl")
    matched = [r for r in rows if r["stratum"] == "matched"]
    random_ = [r for r in rows if r["stratum"] == "random"]
    assert n == 1003
    assert [r["post_id"] for r in matched] == ["m0", "m1", "m2"]
    assert {r["weight"] for r in matched} == {1.0}
    assert len(random_) == 1000
    assert {r["weight"] for r in random_} == {2.5}  # 2,500 others / 1,000 sampled
    assert not {"fr", "none"} & {r["post_id"] for r in rows}


def test_4chan_sample_is_the_same_on_rerun_and_differs_by_day(tmp_path):
    clean_dir = tmp_path / "clean"
    for day in ("2026-10-20", "2026-10-21"):
        write_jsonl(clean_dir / "4chan" / f"{day}.jsonl", chan_day(0, 3000))
    ids = {}
    for run, day in (("a", "2026-10-20"), ("b", "2026-10-20"), ("c", "2026-10-21")):
        select_day("4chan", day, clean_dir, tmp_path / run)
        ids[run] = [r["post_id"] for r in read_jsonl(tmp_path / run / "4chan" / f"{day}.jsonl")]
    assert ids["a"] == ids["b"]
    assert ids["a"] != ids["c"]


def test_4chan_small_day_takes_every_other_post(tmp_path):
    clean_dir, out_dir = tmp_path / "clean", tmp_path / "selected"
    write_jsonl(clean_dir / "4chan" / "2026-10-20.jsonl", chan_day(1, 40))
    select_day("4chan", "2026-10-20", clean_dir, out_dir)
    rows = read_jsonl(out_dir / "4chan" / "2026-10-20.jsonl")
    assert len(rows) == 41
    assert {r["weight"] for r in rows if r["stratum"] == "random"} == {1.0}


def test_youtube_keeps_every_english_comment(tmp_path):
    clean_dir, out_dir = tmp_path / "clean", tmp_path / "selected"
    write_jsonl(clean_dir / "youtube" / "2026-10-20.jsonl",
                [dict(clean_row("1", "en"), source="youtube"), clean_row("2", "es")])
    assert select_day("youtube", "2026-10-20", clean_dir, out_dir) == 1
