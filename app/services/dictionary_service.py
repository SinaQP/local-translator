from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from app.core.errors import (
    AppError,
    DictionaryInputError,
    DictionaryLookupFailedError,
    DictionaryUnsupportedInputError,
)
from app.providers.dictionary_base import DictionaryEntry, DictionaryProvider
from app.utils.input_classifier import InputKind, classify_input
from app.utils.text_cleaner import normalize_text

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DictionaryLookupResult:
    query: str
    normalized_query: str
    input_kind: InputKind
    entries: tuple[DictionaryEntry, ...]


class DictionaryService:
    def __init__(
        self,
        providers: Iterable[DictionaryProvider],
        max_lookup_results: int,
    ) -> None:
        self._providers = tuple(providers)
        self._max_lookup_results = max_lookup_results

        if not self._providers:
            raise ValueError("At least one dictionary provider is required.")
        if self._max_lookup_results <= 0:
            raise ValueError("max_lookup_results must be greater than zero.")

    def lookup(self, query: str) -> DictionaryLookupResult:
        normalized_query = normalize_text(query)
        if not normalized_query:
            raise DictionaryInputError("Please enter one English word or a short English phrase.")

        input_kind = classify_input(normalized_query)
        if input_kind is InputKind.SENTENCE_OR_PARAGRAPH:
            raise DictionaryUnsupportedInputError()

        LOGGER.info("Running dictionary lookup for '%s'.", normalized_query)

        collected_entries: list[DictionaryEntry] = []
        for provider in self._providers:
            try:
                provider_entries = provider.lookup(
                    query=normalized_query,
                    max_results=self._max_lookup_results,
                )
            except AppError:
                raise
            except Exception as error:
                LOGGER.exception(
                    "Unexpected dictionary lookup error from provider '%s'.",
                    provider.key,
                )
                raise DictionaryLookupFailedError(provider.label, str(error)) from error

            collected_entries.extend(provider_entries)
            if len(collected_entries) >= self._max_lookup_results:
                break

        unique_entries = _deduplicate_entries(collected_entries)[: self._max_lookup_results]
        return DictionaryLookupResult(
            query=query,
            normalized_query=normalized_query,
            input_kind=input_kind,
            entries=tuple(unique_entries),
        )


def _deduplicate_entries(entries: list[DictionaryEntry]) -> list[DictionaryEntry]:
    seen: set[tuple[str, str]] = set()
    unique_entries: list[DictionaryEntry] = []
    for entry in entries:
        key = (entry.headword.lower(), entry.source_label)
        if key in seen:
            continue
        seen.add(key)
        unique_entries.append(entry)
    return unique_entries
