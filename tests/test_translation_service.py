from __future__ import annotations

import pytest

from app.core.errors import (
    EmptyInputError,
    InputTooLongError,
    ProviderNotFoundError,
    TranslationFailedError,
)
from app.providers.base import ProviderInfo, TranslationProvider
from app.services.translation_service import TranslationService
from app.utils.device import RuntimeDevice

FAKE_TRANSLATION = "\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627"


class FakeProvider(TranslationProvider):
    def __init__(
        self,
        translated_text: str = FAKE_TRANSLATION,
        error: Exception | None = None,
    ) -> None:
        super().__init__(
            info=ProviderInfo(
                key="fake",
                label="Fake Provider",
                model_name="fake-model",
            ),
            runtime_device=RuntimeDevice(
                requested_device="auto",
                torch_device="cpu",
                ctranslate2_device="cpu",
                label="CPU",
                torch_dtype_name="float32",
            ),
        )
        self._translated_text = translated_text
        self._error = error
        self.last_text: str | None = None

    def load(self) -> None:
        return None

    def translate(self, text: str) -> str:
        self.last_text = text
        if self._error is not None:
            raise self._error
        return self._translated_text


def test_translate_normalizes_text_before_provider_call() -> None:
    provider = FakeProvider()
    service = TranslationService(
        providers={provider.key: provider},
        default_engine=provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
    )

    result = service.translate("  Hello   world  \r\n\r\n\r\nSecond\tline  ")

    assert provider.last_text == "Hello world\n\nSecond line"
    assert result.source_text == "Hello world\n\nSecond line"
    assert result.translated_text == FAKE_TRANSLATION
    assert result.engine_key == "fake"


def test_translate_rejects_empty_input() -> None:
    provider = FakeProvider()
    service = TranslationService(
        providers={provider.key: provider},
        default_engine=provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
    )

    with pytest.raises(EmptyInputError):
        service.translate(" \n\t ")


def test_translate_rejects_unknown_engine() -> None:
    provider = FakeProvider()
    service = TranslationService(
        providers={provider.key: provider},
        default_engine=provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
    )

    with pytest.raises(ProviderNotFoundError):
        service.translate("hello", engine_key="missing")


def test_translate_wraps_unexpected_provider_errors() -> None:
    provider = FakeProvider(error=RuntimeError("boom"))
    service = TranslationService(
        providers={provider.key: provider},
        default_engine=provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
    )

    with pytest.raises(TranslationFailedError):
        service.translate("hello")


def test_translate_rejects_input_above_max_length() -> None:
    provider = FakeProvider()
    service = TranslationService(
        providers={provider.key: provider},
        default_engine=provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
        max_input_length=10,
    )

    with pytest.raises(InputTooLongError):
        service.translate("Hello world")
