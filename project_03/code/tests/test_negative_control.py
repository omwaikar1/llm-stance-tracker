import pandas as pd
import pytest

import negative_control as nc


def test_swap_entities_both_directions_and_case():
    text = "OpenAI beat Anthropic. Ask ChatGPT or Claude; Sam Altman vs Dario Amodei, openai!"
    out = nc.swap_entities(text)
    assert out == (
        "Anthropic beat OpenAI. Ask Claude or ChatGPT; Dario Amodei vs Sam Altman, anthropic!"
    )


def test_swap_is_involution_and_respects_word_boundaries():
    text = "OpenAI and Claude. Claudette likes Altman."
    assert nc.swap_entities(nc.swap_entities(text)) == text
    assert "Claudette" in nc.swap_entities(text)
    assert nc.swap_entities("nothing here") == "nothing here"


def test_shuffle_keeps_words_and_is_deterministic():
    text = "one two three four five six seven"
    a = nc.shuffle_words(text, seed=1)
    assert sorted(a.split()) == sorted(text.split())
    assert a == nc.shuffle_words(text, seed=1)
    assert any(nc.shuffle_words(text, seed=s) != text for s in range(5))


def toy_posts():
    rows = []
    for src in ("bluesky", "4chan", "youtube"):
        for i in range(10):
            rows.append({"post_id": f"{src}{i}", "source": src, "weight": 1.0,
                         "text": f"OpenAI is good number {i} Claude", "openai": "positive",
                         "anthropic": "negative"})
    return pd.DataFrame(rows)


def test_build_corpus_even_sample_and_two_versions():
    corpus = nc.build_corpus(toy_posts(), per_platform=4, seed=7)
    assert len(corpus) == 3 * 4 * 2
    assert corpus.groupby(["source", "version"]).size().eq(4).all()
    assert set(corpus.version) == {"shuffled", "swapped"}
    assert corpus.post_id.is_unique
    sw = corpus[corpus.version == "swapped"].iloc[0]
    assert "Anthropic is good" in sw.text and sw.text.endswith("ChatGPT")
    # same posts in both versions
    assert set(corpus[corpus.version == "shuffled"].orig_post_id) == set(
        corpus[corpus.version == "swapped"].orig_post_id
    )


def test_build_corpus_small_platform_uses_what_exists():
    df = toy_posts().iloc[:12]  # bluesky 10 + 2 4chan, no youtube
    corpus = nc.build_corpus(df, per_platform=5, seed=1)
    assert corpus[corpus.source == "4chan"].version.value_counts().eq(2).all()


def labeled(version, o_labels, a_labels):
    return pd.DataFrame({"version": version, "openai": o_labels, "anthropic": a_labels})


def test_compare_gap_bias_and_chi2():
    real = labeled("real", ["positive"] * 8 + ["negative"] * 2,
                   ["negative"] * 8 + ["positive"] * 2)
    shuf = labeled("shuffled", ["neutral"] * 9 + ["not_about"], ["neutral"] * 8 + ["not_about"] * 2)
    swap = labeled("swapped", ["negative"] * 8 + ["positive"] * 2,
                   ["positive"] * 8 + ["negative"] * 2)
    res = nc.compare(pd.concat([real, shuf, swap]))
    net = res["net"]
    assert net.loc["real", "openai"] == pytest.approx(0.6)
    assert net.loc["real", "anthropic"] == pytest.approx(-0.6)
    assert net.loc["shuffled", "openai"] == pytest.approx(0.0)
    assert res["gap"]["real"] == pytest.approx(1.2)
    assert res["gap"]["swapped"] == pytest.approx(-1.2)
    assert res["bias_b"] == pytest.approx(0.0)  # fully flips: no name bias
    assert res["chi2"].loc[("shuffled", "openai"), "p"] < 0.01
    assert res["chi2"].loc[("swapped", "openai"), "p"] < 0.05


def test_compare_detects_name_bias():
    # gap stays the same sign after the swap -> b = (g_real + g_swap)/2 > 0
    real = labeled("real", ["positive"] * 5, ["negative"] * 5)
    swap = labeled("swapped", ["positive"] * 5, ["negative"] * 5)
    res = nc.compare(pd.concat([real, swap]))
    assert res["bias_b"] == pytest.approx(2.0)
