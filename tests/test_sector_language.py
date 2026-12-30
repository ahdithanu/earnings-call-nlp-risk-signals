"""Unit tests for the pure pieces of scripts/analyze_sector_language.py."""

from scripts.analyze_sector_language import (
    SAFE_HARBOR,
    SENT_SPLIT,
    STOP,
    TOKEN,
    topic_grams,
)


def test_token_pattern_drops_contractions():
    toks = TOKEN.findall("we're not sure, don't know, tariffs may bite")
    assert "we're" not in toks and "don't" not in toks
    assert "tariffs" in toks and "may" in toks
    # the contraction stems that do tokenize are stop-listed
    assert "don" in STOP


def test_safe_harbor_sentences_filtered():
    assert SAFE_HARBOR.search("please refer to our forward-looking statements")
    assert SAFE_HARBOR.search("actual results may differ materially")
    assert not SAFE_HARBOR.search("demand in china may soften next quarter")


def test_topic_grams_unigrams_and_bigrams():
    toks = TOKEN.findall("supply chain pressure may persist in china")
    grams = topic_grams(toks, STOP | {"may"})
    assert "supply chain" in grams  # bigram of adjacent content words
    assert "china" in grams
    assert "may" not in grams  # the hedge trigger is not a topic
    # bigram across a skipped word is NOT formed ("persist in china" -> no "persist china")
    assert "persist china" not in grams


def test_sentence_split():
    parts = SENT_SPLIT.split("Demand is fine. Pricing, though? We shall see!")
    assert len(parts) == 3
