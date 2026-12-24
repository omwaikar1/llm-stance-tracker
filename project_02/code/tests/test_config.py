from config import labs_of, matched_terms


def test_matches_whole_words_only():
    assert matched_terms("I asked Claude today") == ["Claude"]
    assert matched_terms("Claudette and OpenAIs") == []


def test_multi_word_names_allow_extra_spaces_and_any_case():
    assert matched_terms("SAM   altman said") == ["Sam Altman"]


def test_empty_or_missing_text():
    assert matched_terms("") == []
    assert matched_terms(None) == []


def test_terms_map_to_labs():
    assert labs_of(["ChatGPT", "Dario Amodei"]) == ["openai", "anthropic"]
    assert labs_of(["Claude", "Anthropic"]) == ["anthropic"]
