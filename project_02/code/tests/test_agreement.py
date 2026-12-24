from agreement import LABELS, count_table, counts_latex


def item(om, atharva, model):
    """One validation item; only the OpenAI labels matter here (Anthropic is not_about)."""
    na = "not_about"
    return {"key": {"source": "bluesky", "weight": "1"},
            "om": {"openai": om, "anthropic": na}, "atharva": {"openai": atharva, "anthropic": na},
            "model": {"openai": model, "anthropic": na}}


DATA = {"1": item("positive", "positive", "positive"),
        "2": item("negative", "neutral", "negative"),
        "3": item("neutral", "neutral", "not_about"),
        "4": item("negative", "positive", "positive")}
AGREED = {"1": {"openai": "positive", "anthropic": "not_about", "basis": "agree"},
          "2": {"openai": "negative", "anthropic": "not_about", "basis": "settled"},
          "3": {"openai": "neutral", "anthropic": "not_about", "basis": "agree"},
          "4": {"openai": "negative", "anthropic": "not_about", "basis": "unresolved"}}


def test_count_table_has_all_16_cells_and_skips_unresolved():
    table = count_table(DATA, list(DATA), "openai", "agreed", AGREED)
    assert len(table) == len(LABELS) ** 2
    assert sum(table.values()) == 3  # item 4 is unresolved
    assert table[("positive", "positive")] == 1
    assert table[("negative", "negative")] == 1
    assert table[("neutral", "not_about")] == 1


def test_count_table_for_one_annotator_uses_every_item():
    table = count_table(DATA, list(DATA), "openai", "atharva")
    assert sum(table.values()) == 4
    assert table[("neutral", "negative")] == 1 and table[("positive", "positive")] == 2


def test_counts_latex_rows_and_totals():
    tex = counts_latex(DATA, AGREED)
    assert "OpenAI & Pos. & 1 & 0 & 0 & 0 & 1 \\\\" in tex
    assert " & Total & 1 & 1 & 0 & 1 & 3 \\\\" in tex
    assert tex.startswith("\\begin{tabular}") and tex.rstrip().endswith("\\end{tabular}")
