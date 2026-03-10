from __future__ import annotations

import json
import logging
from pathlib import Path

from app.core.errors import DictionaryDataLoadError, DictionaryLookupFailedError
from app.providers.dictionary_base import DictionaryEntry, DictionaryProvider, DictionarySense
from app.utils.text_cleaner import normalize_text

LOGGER = logging.getLogger(__name__)


class LocalDictionaryProvider(DictionaryProvider):
    def __init__(self, data_path: Path) -> None:
        super().__init__(key="local_dictionary", label="Local structured dictionary")
        self._data_path = data_path
        self._entries_by_key: dict[str, list[DictionaryEntry]] | None = None

    def lookup(self, query: str, max_results: int) -> list[DictionaryEntry]:
        normalized_query = _normalize_lookup_key(query)
        if not normalized_query:
            return []

        try:
            entries_by_key = self._load_entries()
            exact_matches = entries_by_key.get(normalized_query, [])
            if exact_matches:
                return exact_matches[:max_results]

            fallback_matches = [
                entry
                for key, matched_entries in entries_by_key.items()
                if key.startswith(normalized_query) or normalized_query in key
                for entry in matched_entries
            ]
            return _deduplicate_entries(fallback_matches)[:max_results]
        except DictionaryDataLoadError:
            raise
        except Exception as error:
            raise DictionaryLookupFailedError(self.label, str(error)) from error

    def _load_entries(self) -> dict[str, list[DictionaryEntry]]:
        if self._entries_by_key is not None:
            return self._entries_by_key

        LOGGER.info("Loading local dictionary dataset from '%s'.", self._data_path)

        if not self._data_path.exists():
            raise DictionaryDataLoadError(
                self.label,
                f"Dictionary file '{self._data_path}' was not found.",
            )

        try:
            raw_entries = json.loads(self._data_path.read_text(encoding="utf-8"))
            entries_by_key: dict[str, list[DictionaryEntry]] = {}

            for raw_entry in raw_entries:
                entry = DictionaryEntry(
                    headword=raw_entry["headword"],
                    source_label=self.label,
                    variants=tuple(raw_entry.get("variants", [])),
                    senses=tuple(
                        DictionarySense(
                            part_of_speech=sense.get("part_of_speech"),
                            meanings=tuple(sense.get("meanings", [])),
                            domains=tuple(sense.get("domains", [])),
                            examples=tuple(sense.get("examples", [])),
                        )
                        for sense in raw_entry.get("senses", [])
                    ),
                    notes=tuple(raw_entry.get("notes", [])),
                )

                for lookup_term in _collect_lookup_terms(raw_entry):
                    entries_by_key.setdefault(lookup_term, []).append(entry)

            self._entries_by_key = entries_by_key
            return entries_by_key
        except DictionaryDataLoadError:
            raise
        except Exception as error:
            raise DictionaryDataLoadError(self.label, str(error)) from error


def _collect_lookup_terms(raw_entry: dict) -> list[str]:
    lookup_terms = [
        raw_entry["headword"],
        *raw_entry.get("lookup_terms", []),
        *raw_entry.get("variants", []),
    ]
    normalized_terms = [
        _normalize_lookup_key(term)
        for term in lookup_terms
        if _normalize_lookup_key(term)
    ]
    return list(dict.fromkeys(normalized_terms))


def _normalize_lookup_key(value: str) -> str:
    return normalize_text(value).lower()


def _deduplicate_entries(entries: list[DictionaryEntry]) -> list[DictionaryEntry]:
    seen_headwords: set[str] = set()
    unique_entries: list[DictionaryEntry] = []
    for entry in entries:
        normalized_headword = entry.headword.lower()
        if normalized_headword in seen_headwords:
            continue
        seen_headwords.add(normalized_headword)
        unique_entries.append(entry)
    return unique_entries
