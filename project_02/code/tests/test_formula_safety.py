import csv

import agreement
import sample_validation

ROW = {"item": 1, "text": "=HYPERLINK(1)", "context": "@someone"}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def test_both_writers_neutralise_formulas(tmp_path):
    agreement.write_csv(tmp_path / "a.csv", [ROW])
    sample_validation.write_csv(tmp_path / "b.csv", list(ROW), [ROW])
    for name in ("a.csv", "b.csv"):
        row = read(tmp_path / name)
        assert (row["text"], row["context"]) == ("'=HYPERLINK(1)", "'@someone")
