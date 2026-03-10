from __future__ import annotations

import gradio as gr

from app.core.config import AppConfig, ProviderSettings
from app.providers.base import ProviderInfo, TranslationProvider
from app.providers.dictionary_base import DictionaryEntry, DictionaryProvider, DictionarySense
from app.services.dictionary_service import DictionaryService
from app.services.translation_service import TranslationService
from app.ui.gradio_app import build_app
from app.utils.device import RuntimeDevice


class FakeTranslationProvider(TranslationProvider):
    def __init__(self) -> None:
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

    def load(self) -> None:
        return None

    def translate(self, text: str) -> str:
        return "\u0633\u0644\u0627\u0645"


class FakeDictionaryProvider(DictionaryProvider):
    def __init__(self) -> None:
        super().__init__(key="fake_dictionary", label="Fake Dictionary")

    def lookup(self, query: str, max_results: int) -> list[DictionaryEntry]:
        return [
            DictionaryEntry(
                headword=query,
                source_label=self.label,
                senses=(
                    DictionarySense(
                        part_of_speech="noun",
                        meanings=("\u0645\u0639\u0646\u06cc",),
                    ),
                ),
            )
        ][:max_results]


def test_build_app_returns_gradio_blocks() -> None:
    translation_provider = FakeTranslationProvider()
    config = AppConfig(
        default_engine=translation_provider.key,
        providers={
            translation_provider.key: ProviderSettings(
                key=translation_provider.key,
                label=translation_provider.label,
                model_name=translation_provider.model_name,
            )
        },
    )
    translation_service = TranslationService(
        providers={translation_provider.key: translation_provider},
        default_engine=translation_provider.key,
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
    )
    dictionary_service = DictionaryService(
        providers=[FakeDictionaryProvider()],
        max_lookup_results=3,
    )

    demo = build_app(
        translation_service=translation_service,
        dictionary_service=dictionary_service,
        config=config,
    )

    assert isinstance(demo, gr.Blocks)
