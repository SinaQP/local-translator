from __future__ import annotations

import json

import pytest

from app.core.errors import DictionaryInputError, DictionaryUnsupportedInputError
from app.providers.local_dictionary_provider import LocalDictionaryProvider
from app.services.dictionary_service import DictionaryService


def test_dictionary_service_returns_entries_for_short_phrase(tmp_path) -> None:
    data_path = tmp_path / "dictionary.json"
    data_path.write_text(
        json.dumps(
            [
                {
                    "headword": "take off",
                    "lookup_terms": ["take off"],
                    "variants": ["takes off"],
                    "senses": [
                        {
                            "part_of_speech": "phrasal verb",
                            "meanings": ["بلند شدن", "درآوردن"],
                            "domains": ["aviation", "general"],
                            "examples": ["The plane took off on time."],
                        }
                    ],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    service = DictionaryService(
        providers=[LocalDictionaryProvider(data_path=data_path)],
        max_lookup_results=3,
    )

    result = service.lookup("take off")

    assert result.normalized_query == "take off"
    assert len(result.entries) == 1
    assert result.entries[0].headword == "take off"
    assert result.entries[0].senses[0].meanings == ("بلند شدن", "درآوردن")


def test_dictionary_service_rejects_sentence_input(tmp_path) -> None:
    data_path = tmp_path / "dictionary.json"
    data_path.write_text("[]", encoding="utf-8")
    service = DictionaryService(
        providers=[LocalDictionaryProvider(data_path=data_path)],
        max_lookup_results=3,
    )

    with pytest.raises(DictionaryUnsupportedInputError):
        service.lookup("This sentence should be translated instead.")


def test_dictionary_service_rejects_empty_input(tmp_path) -> None:
    data_path = tmp_path / "dictionary.json"
    data_path.write_text("[]", encoding="utf-8")
    service = DictionaryService(
        providers=[LocalDictionaryProvider(data_path=data_path)],
        max_lookup_results=3,
    )

    with pytest.raises(DictionaryInputError):
        service.lookup(" \n ")
