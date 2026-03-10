from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DictionarySense:
    part_of_speech: str | None
    meanings: tuple[str, ...]
    domains: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DictionaryEntry:
    headword: str
    source_label: str
    variants: tuple[str, ...] = ()
    senses: tuple[DictionarySense, ...] = ()
    notes: tuple[str, ...] = ()


class DictionaryProvider(ABC):
    def __init__(self, key: str, label: str) -> None:
        self._key = key
        self._label = label

    @property
    def key(self) -> str:
        return self._key

    @property
    def label(self) -> str:
        return self._label

    @abstractmethod
    def lookup(self, query: str, max_results: int) -> list[DictionaryEntry]:
        """Look up a word or short phrase."""
