from __future__ import annotations

import re

INLINE_WHITESPACE_PATTERN = re.compile(r"[ \t]+")
EXCESS_BLANK_LINES_PATTERN = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [
        INLINE_WHITESPACE_PATTERN.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    cleaned_text = "\n".join(cleaned_lines)
    cleaned_text = EXCESS_BLANK_LINES_PATTERN.sub("\n\n", cleaned_text)
    return cleaned_text.strip()
