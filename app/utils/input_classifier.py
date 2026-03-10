from __future__ import annotations

import re
from enum import Enum

from app.utils.text_cleaner import normalize_text

WORD_PATTERN = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
SENTENCE_PUNCTUATION = {".", "!", "?", ";", ":"}
COMMON_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


class InputKind(str, Enum):
    SINGLE_WORD = "single_word"
    SHORT_PHRASE = "short_phrase"
    SENTENCE_OR_PARAGRAPH = "sentence_or_paragraph"


def classify_input(text: str) -> InputKind:
    normalized_text = normalize_text(text)
    words = WORD_PATTERN.findall(normalized_text)

    if len(words) <= 1 and "\n" not in normalized_text:
        return InputKind.SINGLE_WORD

    if _is_short_phrase(normalized_text, words):
        return InputKind.SHORT_PHRASE

    return InputKind.SENTENCE_OR_PARAGRAPH


def extract_lookup_candidates(text: str, max_candidates: int = 8) -> list[str]:
    normalized_text = normalize_text(text)
    words = [word.lower() for word in WORD_PATTERN.findall(normalized_text)]
    unique_words: list[str] = []

    for word in words:
        if len(word) < 3 or word in COMMON_STOPWORDS:
            continue
        if word in unique_words:
            continue
        unique_words.append(word)
        if len(unique_words) >= max_candidates:
            break

    if not unique_words and normalized_text:
        return [normalized_text]
    return unique_words


def should_prioritize_dictionary(input_kind: InputKind) -> bool:
    return input_kind in {InputKind.SINGLE_WORD, InputKind.SHORT_PHRASE}


def _is_short_phrase(normalized_text: str, words: list[str]) -> bool:
    if not words or len(words) > 4:
        return False
    if "\n" in normalized_text:
        return False
    if any(punctuation in normalized_text for punctuation in SENTENCE_PUNCTUATION):
        return False
    return True
