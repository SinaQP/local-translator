from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

from app.core.errors import (
    AppError,
    EmptyInputError,
    InputTooLongError,
    ProviderNotFoundError,
    TranslationFailedError,
)
from app.providers.base import TranslationProvider
from app.utils.device import RuntimeDevice
from app.utils.text_cleaner import normalize_text

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EngineOption:
    key: str
    label: str
    model_name: str


@dataclass(frozen=True, slots=True)
class TranslationResult:
    source_text: str
    translated_text: str
    engine_key: str
    engine_label: str
    runtime_device_label: str


class TranslationService:
    def __init__(
        self,
        providers: Mapping[str, TranslationProvider],
        default_engine: str,
        runtime_device: RuntimeDevice,
        max_input_length: int = 2000,
    ) -> None:
        self._providers = dict(providers)
        self._default_engine = default_engine
        self._runtime_device = runtime_device
        self._max_input_length = max_input_length

        if self._default_engine not in self._providers:
            raise ProviderNotFoundError(self._default_engine)
        if self._max_input_length <= 0:
            raise ValueError("max_input_length must be greater than zero.")

    @property
    def runtime_device_label(self) -> str:
        return self._runtime_device.label

    def list_engines(self) -> list[EngineOption]:
        return [
            EngineOption(
                key=provider.key,
                label=provider.label,
                model_name=provider.model_name,
            )
            for provider in self._providers.values()
        ]

    def translate(self, text: str, engine_key: str | None = None) -> TranslationResult:
        normalized_text = normalize_text(text)
        if not normalized_text:
            raise EmptyInputError()
        if len(normalized_text) > self._max_input_length:
            raise InputTooLongError(
                actual_length=len(normalized_text),
                max_length=self._max_input_length,
            )

        selected_engine = engine_key or self._default_engine
        provider = self._providers.get(selected_engine)
        if provider is None:
            raise ProviderNotFoundError(selected_engine)

        LOGGER.info("Running translation with engine '%s'.", selected_engine)

        try:
            translated_text = provider.translate(normalized_text)
        except AppError:
            raise
        except Exception as error:
            LOGGER.exception(
                "Unexpected inference error from provider '%s'.",
                selected_engine,
            )
            raise TranslationFailedError(provider.label, str(error)) from error

        if not translated_text.strip():
            raise TranslationFailedError(
                provider.label,
                "Provider returned an empty translation.",
            )

        return TranslationResult(
            source_text=normalized_text,
            translated_text=translated_text.strip(),
            engine_key=provider.key,
            engine_label=provider.label,
            runtime_device_label=self._runtime_device.label,
        )
