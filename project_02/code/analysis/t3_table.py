"""Table T3 (agreement on the 150 validation posts) as a LaTeX fragment.

Reads validation/t3_agreement.csv (written by agreement.py) and writes
report/t3_table.tex, which main.tex pulls in with \\input. Columns: percent
agreement / Cohen's kappa for Om-Atharva, Om-model, Atharva-model and the agreed
labels (after Om and Atharva went through their disagreements) vs the model.
4chan rows are weighted by stratum share; "all" is the 150 posts as sampled.

  uv run python analysis/t3_table.py
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
OUT = CODE.parent / "report" / "t3_table.tex"
PAIRS = ("om-atharva", "om-model", "atharva-model", "agreed-model")
ROWS = (("all", "all posts", "All posts"), ("all", "about the lab", "\\quad about the lab"),
        ("bluesky", "all posts", "Bluesky"), ("youtube", "all posts", "YouTube"),
        ("4chan", "all posts", "4chan (weighted)"))
LABS = (("openai", "OpenAI"), ("anthropic", "Anthropic"))


def cell(r):
    return f"{100 * float(r['agree']):.0f}\\% / {float(r['kappa']):.2f}"


def build(rows):
    index = {(r["subset"], r["lab"], r["pair"], r["scope"]): r for r in rows}
    out = ["\\begin{tabular}{@{}llr" + "c" * len(PAIRS) + "@{}}", "\\toprule",
           "Lab & Posts & $n$ & Om--Atharva & Om--model & Atharva--model & Agreed--model \\\\",
           "\\midrule"]
    for lab, name in LABS:
        for subset, scope, label in ROWS:
            cells = [index[(subset, lab, p, scope)] for p in PAIRS]
            out.append(f"{name if label == 'All posts' else ''} & {label} & {cells[0]['n']} & "
                       + " & ".join(cell(c) for c in cells) + " \\\\")
        if lab == "openai":
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    with open(CODE / "validation" / "t3_agreement.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    OUT.write_text(build(rows), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
