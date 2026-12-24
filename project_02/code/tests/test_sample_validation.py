import csv

import pytest
from conftest import write_jsonl

from sample_validation import draw, example_fingerprints, fingerprint, load_pool, main_draw

PROMPT = '''Examples:
- "If anybody reads this OpenAI post and thinks AI found a zero day - no. This one
  was patched months ago" -> openai: negative, anthropic: not_about
- "#OpenAI #Anthropic #IPOs #DataCenters #finance" -> openai: neutral, anthropic: neutral
'''


def sel(post_id, source="bluesky", stratum="all", text=None):
    return {"post_id": post_id, "source": source, "stratum": stratum, "weight": 1.0,
            "text": text or f"post number {post_id} about Claude", "context": ""}


def make_selected(root, n=60):
    for day in ("2026-09-27", "2026-10-01", "2026-10-02", "2026-11-01"):
        write_jsonl(root / "bluesky" / f"{day}.jsonl",
                    [sel(f"b-{day}-{i}") for i in range(n)])
        write_jsonl(root / "youtube" / f"{day}.jsonl",
                    [sel(f"y-{day}-{i}", "youtube") for i in range(n)])
        write_jsonl(root / "4chan" / f"{day}.jsonl",
                    [sel(f"m-{day}-{i}", "4chan", "matched") for i in range(n)]
                    + [sel(f"r-{day}-{i}", "4chan", "random") for i in range(n)])


PLAN_A = {("bluesky", "all"): 3, ("4chan", "matched"): 2}
PLAN_B = {("bluesky", "all"): 5, ("4chan", "matched"): 4}


def test_fingerprint_ignores_case_spacing_and_punctuation():
    assert fingerprint("If anybody reads this OpenAI post!") == \
        fingerprint("if  anybody reads—this openai POST")


def test_example_fingerprints_come_from_the_prompt():
    keys = example_fingerprints(PROMPT)
    assert fingerprint("If anybody reads this OpenAI post and thinks AI found a zero day") in keys
    assert fingerprint("#OpenAI #Anthropic #IPOs #DataCenters #finance") in keys


def test_load_pool_keeps_days_in_range_and_adds_day(tmp_path):
    make_selected(tmp_path)
    pool = load_pool(tmp_path, "2026-09-28", "2026-10-31")
    assert len(pool[("bluesky", "all")]) == 120
    assert len(pool[("4chan", "random")]) == 120
    assert {r["day"] for r in pool[("youtube", "all")]} == {"2026-10-01", "2026-10-02"}


def test_draw_is_seeded_disjoint_and_skips_examples_and_repeats(tmp_path):
    make_selected(tmp_path)
    pool = load_pool(tmp_path, "2026-09-28", "2026-10-31")
    pool[("bluesky", "all")] += [sel("ex", text="#OpenAI #Anthropic #IPOs #DataCenters #finance"),
                                 sel("dup1", text="same text"), sel("dup2", text="same text")]
    skip = example_fingerprints(PROMPT)

    first = draw(pool, [PLAN_A, PLAN_B], seed=1, skip=skip)
    again = draw(pool, [PLAN_A, PLAN_B], seed=1, skip=skip)

    calibration, validation = first
    assert [r["post_id"] for r in calibration] == [r["post_id"] for r in again[0]]
    assert len(calibration) == 5 and len(validation) == 9
    ids_a, ids_b = {r["post_id"] for r in calibration}, {r["post_id"] for r in validation}
    assert not ids_a & ids_b
    texts = [fingerprint(r["text"]) for r in calibration + validation]
    assert len(texts) == len(set(texts))
    assert "ex" not in ids_a | ids_b


def test_draw_fails_loudly_when_a_group_is_too_small(tmp_path):
    make_selected(tmp_path, n=2)
    pool = load_pool(tmp_path, "2026-09-28", "2026-10-31")
    with pytest.raises(ValueError, match="bluesky"):
        draw(pool, [{("bluesky", "all"): 50}], seed=1, skip=set())


def test_main_draw_writes_blind_sheets_and_keys_and_never_overwrites(tmp_path):
    make_selected(tmp_path / "selected")
    out = tmp_path / "validation"
    main_draw(tmp_path / "selected", out, PROMPT, [PLAN_A, PLAN_B], seed=7)

    with open(out / "calibration_sheet.csv", newline="") as f:
        sheet = list(csv.DictReader(f))
    with open(out / "validation_key.csv", newline="") as f:
        key = list(csv.DictReader(f))
    assert len(sheet) == 5 and [r["item"] for r in sheet] == ["1", "2", "3", "4", "5"]
    assert set(sheet[0]) == {"item", "platform", "text", "context",
                             "openai", "anthropic", "toxic", "notes"}
    assert all(r["openai"] == r["anthropic"] == r["toxic"] == "" for r in sheet)
    assert len(key) == 9 and {"post_id", "stratum", "weight", "day"} <= set(key[0])
    assert (out / "validation_sheet_om.csv").read_text() == \
        (out / "validation_sheet_atharva.csv").read_text()

    with pytest.raises(FileExistsError):
        main_draw(tmp_path / "selected", out, PROMPT, [PLAN_A, PLAN_B], seed=7)
