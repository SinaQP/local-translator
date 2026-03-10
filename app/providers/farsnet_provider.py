from __future__ import annotations

import logging

from app.providers.dictionary_base import DictionaryEntry, DictionaryProvider

LOGGER = logging.getLogger(__name__)


class FarsNetDictionaryProvider(DictionaryProvider):
    def __init__(self) -> None:
        super().__init__(key="farsnet_future", label="FarsNet sense backend (future)")

    def lookup(self, query: str, max_results: int) -> list[DictionaryEntry]:
        LOGGER.info(
            (
                "FarsNet provider placeholder received lookup for '%s'. "
                "No local implementation is configured yet."
            ),
            query,
        )
        return []
