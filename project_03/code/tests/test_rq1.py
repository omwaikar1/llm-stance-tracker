import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

import rq1


def make(rows):
    cols = ["source", "author", "thread", "weight", "stratum", "openai", "anthropic"]
    return pd.DataFrame(rows, columns=cols)


def test_apply_cap_by_author_and_thread_fallback():
    rows = [("bluesky", "a", "t1", 1.0, "all", "positive", "not_about")] * 5
    rows += [("bluesky", "b", "t2", 1.0, "all", "positive", "not_about")] * 2
    rows += [("4chan", None, "t9", 1.0, "matched", "negative", "not_about")] * 4
    out = rq1.apply_cap(make(rows), 2, seed=1)
    assert (out.author == "a").sum() == 2
    assert (out.author == "b").sum() == 2
    assert (out.source == "4chan").sum() == 2  # no author: falls back to thread


def test_apply_cap_deterministic_and_does_not_mutate():
    rows = [("youtube", "a", "t", 1.0, "all", "positive", "x")] * 3
    df = make(rows)
    df["post_id"] = [1, 2, 3]
    a = rq1.apply_cap(df, 1, seed=7)
    b = rq1.apply_cap(df, 1, seed=7)
    assert a.post_id.tolist() == b.post_id.tolist()
    assert len(df) == 3


def test_stance_counts_excludes_not_about_and_weights():
    rows = [
        ("bluesky", "a", "t", 1.0, "all", "positive", "x"),
        ("bluesky", "b", "t", 1.0, "all", "not_about", "x"),
        ("4chan", None, "t", 4.0, "random", "negative", "x"),
        ("4chan", None, "t", 4.0, "random", "neutral", "x"),
    ]
    raw = rq1.stance_counts(make(rows), "openai", weighting="raw")
    assert raw.loc["bluesky"].sum() == 1
    assert raw.loc["4chan", "negative"] == 1
    assert list(raw.columns) == ["positive", "negative", "neutral"]
    w = rq1.stance_counts(make(rows), "openai", weighting="weighted")
    assert w.loc["4chan", "negative"] == 4.0


def test_stance_counts_kish_preserves_shares_and_effective_n():
    rows = [("4chan", None, "t", 4.0, "random", "negative", "x")] * 2
    rows += [("4chan", None, "t", 1.0, "matched", "positive", "x")] * 2
    df = make(rows)
    k = rq1.stance_counts(df, "openai", weighting="kish")
    w = rq1.stance_counts(df, "openai", weighting="weighted")
    n_eff = (10.0**2) / (2 * 16 + 2 * 1)
    assert k.loc["4chan"].sum() == pytest.approx(n_eff)
    assert (k.loc["4chan"] / k.loc["4chan"].sum()).tolist() == pytest.approx(
        (w.loc["4chan"] / w.loc["4chan"].sum()).tolist()
    )


def test_chi2_matches_scipy_and_cramers_v():
    counts = pd.DataFrame(
        [[30, 10, 10], [10, 30, 10], [20, 20, 10]],
        index=["bluesky", "4chan", "youtube"],
        columns=["positive", "negative", "neutral"],
    )
    r = rq1.chi2_test(counts)
    assert r["dof"] == 4
    assert r["chi2"] == pytest.approx(chi2_contingency(counts.values, correction=False)[0])
    n = counts.values.sum()
    assert r["cramers_v"] == pytest.approx(np.sqrt(r["chi2"] / (n * 2)))
    assert 0 < r["p"] < 1


def test_chi2_drops_empty_columns_and_handles_degenerate():
    counts = pd.DataFrame([[5, 0, 5], [10, 0, 2]], index=["a", "b"],
                          columns=["positive", "negative", "neutral"])
    assert rq1.chi2_test(counts)["dof"] == 1
    degenerate = pd.DataFrame([[5, 0, 0]], index=["a"], columns=["positive", "negative", "neutral"])
    assert np.isnan(rq1.chi2_test(degenerate)["p"])


def test_holm_known_values():
    adj = rq1.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert rq1.holm([0.9, 0.001]) == pytest.approx([0.9, 0.002])


def test_pairwise_returns_three_pairs_with_holm():
    counts = pd.DataFrame(
        [[50, 10, 10], [10, 50, 10], [30, 30, 10]],
        index=["bluesky", "4chan", "youtube"],
        columns=["positive", "negative", "neutral"],
    )
    pw = rq1.pairwise_tests(counts)
    assert len(pw) == 3
    assert (pw["p_holm"] >= pw["p"] - 1e-12).all()


def test_run_rq1_variants_and_shares():
    rng = np.random.default_rng(0)
    rows = []
    for src, w in [("bluesky", 1.0), ("youtube", 1.0)]:
        for i in range(60):
            rows.append((src, f"{src}{i % 20}", f"t{i}", w, "all",
                         rng.choice(["positive", "negative", "neutral"]), "not_about"))
    for i in range(60):
        rows.append(("4chan", None, f"t{i}", 5.0 if i % 2 else 1.0,
                     "random" if i % 2 else "matched",
                     rng.choice(["positive", "negative", "neutral"]), "not_about"))
    res = rq1.run_rq1(make(rows), seed=0, cap=3)
    assert {"openai", "anthropic"} == set(res.lab.unique())
    assert {"main", "matched_4chan", "raw_unweighted", "capped"} <= set(res.variant.unique())
    assert {"omnibus", "pair", "share"} <= set(res.kind.unique())
    main = res[(res.lab == "openai") & (res.variant == "main") & (res.kind == "omnibus")]
    assert len(main) == 1
