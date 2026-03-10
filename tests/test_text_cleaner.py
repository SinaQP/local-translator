from __future__ import annotations

from app.utils.text_cleaner import normalize_text


def test_normalize_text_collapses_whitespace_and_blank_lines() -> None:
    assert normalize_text("  Hello   world \r\n\r\n\r\nLine\t\t2  ") == "Hello world\n\nLine 2"


def test_normalize_text_returns_empty_string_for_blank_input() -> None:
    assert normalize_text(" \n\t\r\n ") == ""
