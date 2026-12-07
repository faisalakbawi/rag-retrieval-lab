from retrievallab.text import tokenize


def test_lowercases_and_splits_punctuation():
    assert tokenize("The Quick, brown FOX!") == ["the", "quick", "brown", "fox"]


def test_keeps_digits_drops_symbols():
    assert tokenize("v1.1 costs $3.50 (USD)") == ["v1", "1", "costs", "3", "50", "usd"]


def test_empty():
    assert tokenize("") == []
    assert tokenize("!!! ---") == []
