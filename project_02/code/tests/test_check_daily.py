from conftest import write_jsonl

from check_daily import day_status, log_summary

DAY = "2026-11-20"


def setup(tmp_path, labelled=("a", "b")):
    clean, sel, lab = tmp_path / "clean", tmp_path / "sel", tmp_path / "lab"
    write_jsonl(clean / "4chan" / f"{DAY}.jsonl",
                [{"post_id": p, "lang": "en"} for p in "abcd"] + [{"post_id": "e", "lang": "de"}])
    write_jsonl(sel / "4chan" / f"{DAY}.jsonl", [{"post_id": "a"}, {"post_id": "b"}])
    write_jsonl(lab / "4chan" / f"{DAY}.jsonl",
                [{"post_id": p, "model": "m", "prompt_version": "v1"} for p in labelled]
                + [{"post_id": "a", "model": "old", "prompt_version": "v1"}])
    return {"clean_dir": clean, "selected_dir": sel, "labels_dir": lab}


def test_complete_day_and_share_of_english_classified(tmp_path):
    r = day_status("4chan", DAY, "m", "v1", **setup(tmp_path))
    assert r["state"] == "ok" and r["labelled"] == 2
    assert r["classified_share"] == 0.5  # 2 of 4 English posts


def test_partly_labelled_and_missing_days(tmp_path):
    dirs = setup(tmp_path, labelled=("a",))
    assert day_status("4chan", DAY, "m", "v1", **dirs)["state"] == "labelled 1/2"
    assert day_status("4chan", "2026-11-21", "m", "v1", **dirs)["state"] == "not cleaned"
    assert day_status("4chan", DAY, "other", "v1", **dirs)["state"] == "labelled 0/2"


def test_log_summary_counts_warnings_and_errors(tmp_path):
    (tmp_path / "classify.log").write_text(
        "t WARNING [classify] x\nt INFO [classify] y\nt ERROR [classify] z\n")
    (tmp_path / "daily_cron.out").write_text("line1\nline2\n")
    lines, warnings, errors = log_summary(tmp_path)
    assert lines == ["line1", "line2"] and (warnings, errors) == (1, 1)
