"""Measure agreement between annotators and between us and the model (Table T3).

For each lab and each pair (Om-Atharva, Om-model, Atharva-model): percent
agreement and Cohen kappa, on all 150 posts, per platform, and among posts
about the lab (at least one of the two raters did not say not_about).
The "4chan" rows are weighted by the validation key's weight column (1 for matched,
~5-9 for the random stratum) so matched and random posts count by their share of
4chan. "all" is the 150 posts as sampled (50 per platform), unweighted. Also: how often the model is more
positive or more negative than a human, and a CSV of every disagreement.

Count tables: for each lab, a 4x4 table of hand label (rows) x model label (columns),
as raw post counts (not weighted). The hand label is the agreed label (unresolved items
left out), and also Om's and Atharva's own labels. Written to validation/t3_counts.csv
for every subset, and the agreed x model tables for all 150 posts to
report/t3_counts_table.tex.

  uv run agreement.py            # prints T3, writes validation/t3_*.csv and the count table
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION = HERE / "validation"
LABS = ("openai", "anthropic")
PAIRS = (("om", "atharva"), ("om", "model"), ("atharva", "model"), ("agreed", "model"))
SCALE = {"negative": -1, "neutral": 0, "positive": 1}
LABELS = ("positive", "negative", "neutral", "not_about")
LAB_NAME = {"openai": "OpenAI", "anthropic": "Anthropic"}
COUNTS_TEX = HERE.parent / "report" / "t3_counts_table.tex"


def cohen_kappa(a, b, weights=None):
    """Agreement between two label lists, corrected for chance.

    kappa = (p_o - p_e) / (1 - p_e): p_o is the share of items where a and b agree,
    p_e the share expected by chance from how often each side uses each label.
    With weights, every item counts weights[i] times (so p_o and p_e are weighted shares).
    NaN when both sides use one single label (p_e = 1, kappa undefined).
    """
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty lists of the same length")
    w = weights if weights is not None else [1.0] * len(a)
    total = sum(w)
    p_o = sum(wi for x, y, wi in zip(a, b, w, strict=True) if x == y) / total
    ca, cb = Counter(), Counter()
    for x, y, wi in zip(a, b, w, strict=True):
        ca[x] += wi
        cb[y] += wi
    p_e = sum(ca[label] * cb[label] for label in ca) / total**2
    if p_e == 1:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def percent_agree(a, b, weights=None):
    w = weights if weights is not None else [1.0] * len(a)
    return sum(wi for x, y, wi in zip(a, b, w, strict=True) if x == y) / sum(w)


def load_sheet(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["item"]: r for r in csv.DictReader(f)}


def load_all(validation=VALIDATION):
    """{item: {'key': key row, 'om': row, 'atharva': row, 'model': row}}."""
    with open(validation / "validation_key.csv", encoding="utf-8", newline="") as f:
        key = {r["item"]: r for r in csv.DictReader(f)}
    om = load_sheet(validation / "validation_sheet_om.csv")
    atharva = load_sheet(validation / "validation_sheet_atharva.csv")
    with open(validation / "model_labels.jsonl", encoding="utf-8") as f:
        model = {r["item"]: r for r in map(json.loads, f)}
    agreed = load_agreed(validation / "agreed_labels.csv")
    return {i: {"key": key[i], "om": om[i], "atharva": atharva[i], "model": model[i],
                "agreed": agreed[i]} for i in key}


def subsets(data):
    """Name -> list of items. 4chan is split by stratum."""
    out = {"all": list(data)}
    for i, d in data.items():
        k = d["key"]
        out.setdefault(k["source"], []).append(i)
        if k["source"] == "4chan":
            out.setdefault(f"4chan {k['stratum']}", []).append(i)
    return out


def agreement_rows(data):
    """One row per (subset, lab, pair, scope): n, % agree, kappa."""
    rows = []
    for name, items in subsets(data).items():
        for lab in LABS:
            for p, q in PAIRS:
                for scope in ("all posts", "about the lab"):
                    # about the lab = at least one rater did not say not_about
                    use = [i for i in items if scope == "all posts"
                           or not (data[i][p][lab] == data[i][q][lab] == "not_about")]
                    if not use:
                        continue
                    a = [data[i][p][lab] for i in use]
                    b = [data[i][q][lab] for i in use]
                    w = ([float(data[i]["key"]["weight"]) for i in use]
                         if name == "4chan" else None)
                    rows.append({"subset": name, "lab": lab, "pair": f"{p}-{q}", "scope": scope,
                                 "n": len(use), "agree": percent_agree(a, b, w),
                                 "kappa": cohen_kappa(a, b, w)})
    return rows


def direction_rows(data):
    """Model vs each human where both took a side (negative/neutral/positive)."""
    out = []
    for lab in LABS:
        for human in ("om", "atharva"):
            c = Counter()
            for d in data.values():
                h, m = d[human][lab], d["model"][lab]
                if h in SCALE and m in SCALE and h != m:
                    c["model more positive" if SCALE[m] > SCALE[h] else "model more negative"] += 1
            out.append({"lab": lab, "human": human, **c})
    return out


def disagreements(data, agreed=None):
    """Items where the model differs from at least one human, for reading.
    With the agreed labels, adds the agreed label for each row."""
    rows = []
    for i, d in sorted(data.items(), key=lambda kv: int(kv[0])):
        for lab in LABS:
            if d["model"][lab] != d["om"][lab] or d["model"][lab] != d["atharva"][lab]:
                rows.append({"item": i, "source": d["key"]["source"], "lab": lab,
                             "om": d["om"][lab], "atharva": d["atharva"][lab],
                             "model": d["model"][lab],
                             "agreed": agreed[i][lab] if agreed else "", "text": d["om"]["text"],
                             "context": d["om"]["context"]})
    return rows


def load_agreed(path=VALIDATION / "agreed_labels.csv"):
    """{item: {'openai', 'anthropic', 'basis'}}: the labels Om and Atharva agreed on after
    going through their disagreements together. basis is agree (they already matched),
    settled (they differed and settled it), or unresolved (left out of the numbers)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {r["item"]: r for r in csv.DictReader(f)}


def agreed_rows(data, agreed):
    """Model vs the agreed labels: n, % agree, kappa per lab, overall and per platform."""
    rows = []
    for name, items in subsets(data).items():
        use = [i for i in items if agreed[i]["basis"] != "unresolved"]
        for lab in LABS:
            a = [agreed[i][lab] for i in use]
            b = [data[i]["model"][lab] for i in use]
            w = [float(data[i]["key"]["weight"]) for i in use] if name == "4chan" else None
            rows.append({"subset": name, "lab": lab, "pair": "agreed-model", "n": len(use),
                         "agree": percent_agree(a, b, w), "kappa": cohen_kappa(a, b, w)})
    return rows


def count_table(data, items, lab, human, agreed=None):
    """{(hand label, model label): number of posts}, all 16 cells present.
    human is 'om', 'atharva' or 'agreed' (then unresolved items are left out)."""
    table = dict.fromkeys(((h, m) for h in LABELS for m in LABELS), 0)
    for i in items:
        if human == "agreed":
            if agreed[i]["basis"] == "unresolved":
                continue
            hand = agreed[i][lab]
        else:
            hand = data[i][human][lab]
        table[(hand, data[i]["model"][lab])] += 1
    return table


def count_rows(data, agreed):
    """Long-format rows for t3_counts.csv: subset, lab, human, hand, model, n."""
    rows = []
    for name, items in subsets(data).items():
        for lab in LABS:
            for human in ("agreed", "om", "atharva"):
                table = count_table(data, items, lab, human, agreed)
                rows += [{"subset": name, "lab": lab, "human": human, "hand": h, "model": m,
                          "n": n} for (h, m), n in table.items()]
    return rows


def counts_latex(data, agreed):
    """Agreed label x model label counts, one 4x4 block per lab, all validation posts."""
    short = {"positive": "Pos.", "negative": "Neg.", "neutral": "Neu.", "not_about": "Not about"}
    out = ["\\begin{tabular}{@{}ll" + "r" * len(LABELS) + "r@{}}", "\\toprule",
           " & & \\multicolumn{4}{c}{Model label} & \\\\",
           "\\cmidrule(lr){3-6}",
           "Lab & Agreed hand label & " + " & ".join(short[m] for m in LABELS)
           + " & Total \\\\", "\\midrule"]
    for lab in LABS:
        table = count_table(data, list(data), lab, "agreed", agreed)
        for k, h in enumerate(LABELS):
            cells = [table[(h, m)] for m in LABELS]
            out.append(f"{LAB_NAME[lab] if k == 0 else ''} & {short[h]} & "
                       + " & ".join(str(c) for c in cells) + f" & {sum(cells)} \\\\")
        cols = [sum(table[(h, m)] for h in LABELS) for m in LABELS]
        out.append(" & Total & " + " & ".join(str(c) for c in cols)
                   + f" & {sum(cols)} \\\\")
        if lab != LABS[-1]:
            out.append("\\midrule")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def neutralise(row):
    """Post text is untrusted: a cell starting with = + - @ would run as a spreadsheet formula."""
    triggers = ("=", "+", "-", "@", "\t", "\r")
    return {k: "'" + v if k in ("text", "context") and str(v).startswith(triggers) else v
            for k, v in row.items()}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(map(neutralise, rows))


def toxic_kappa(data):
    a = [d["om"]["toxic"] for d in data.values()]
    b = [d["atharva"]["toxic"] for d in data.values()]
    return cohen_kappa(a, b)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    data = load_all()
    rows = agreement_rows(data)
    write_csv(VALIDATION / "t3_agreement.csv", rows)
    write_csv(VALIDATION / "t3_direction.csv", direction_rows(data))
    agreed = load_agreed()
    arows = agreed_rows(data, agreed)
    write_csv(VALIDATION / "t3_agreed.csv", arows)
    print("agreed labels:", dict(Counter(r["basis"] for r in agreed.values())))
    write_csv(VALIDATION / "t3_counts.csv", count_rows(data, agreed))
    COUNTS_TEX.write_text(counts_latex(data, agreed), encoding="utf-8")
    for lab in LABS:
        table = count_table(data, list(data), lab, "agreed", agreed)
        print(f"\n{LAB_NAME[lab]}: agreed hand label (rows) x model label (columns)")
        print(f"{'':>10}" + "".join(f"{m:>10}" for m in LABELS))
        for h in LABELS:
            print(f"{h:>10}" + "".join(f"{table[(h, m)]:>10}" for m in LABELS))
    for r in arows:
        if r["subset"] in ("all", "bluesky", "youtube", "4chan"):
            print(f"agreed-vs-model {r['subset']:8} {r['lab']:10} n={r['n']:>3} "
                  f"{r['agree']:6.1%} kappa={r['kappa']:.3f}")
    print()
    dis = disagreements(data, agreed)
    write_csv(VALIDATION / "disagreements.csv", dis)
    print(f"{'subset':14} {'lab':10} {'pair':16} {'scope':14} {'n':>4} {'%agree':>7} {'kappa':>6}")
    for r in rows:
        if r["subset"] == "all" or r["scope"] == "all posts":
            print(f"{r['subset']:14} {r['lab']:10} {r['pair']:16} {r['scope']:14} {r['n']:>4} "
                  f"{r['agree']:7.1%} {r['kappa']:6.3f}")
    print("\ndirection of model errors:")
    for r in direction_rows(data):
        print(r)
    print(f"\ntoxic kappa Om-Atharva: {toxic_kappa(data):.3f}; disagreement rows: {len(dis)}")


if __name__ == "__main__":
    main()
