from __future__ import annotations

from app.utils.input_classifier import InputKind, classify_input, extract_lookup_candidates


def test_classify_input_detects_single_word() -> None:
    assert classify_input("charge") is InputKind.SINGLE_WORD


def test_classify_input_detects_short_phrase() -> None:
    assert classify_input("power supply") is InputKind.SHORT_PHRASE


def test_classify_input_detects_sentence() -> None:
    assert classify_input("This is a complete sentence.") is InputKind.SENTENCE_OR_PARAGRAPH


def test_extract_lookup_candidates_filters_stopwords() -> None:
    assert extract_lookup_candidates("The current in the power supply is low.") == [
        "current",
        "power",
        "supply",
        "low",
    ]
