from __future__ import annotations

import gradio as gr

from app.core.config import AppConfig, ProviderSettings
from app.providers.base import ProviderInfo, TranslationProvider
from app.services.translation_service import TranslationService
from app.ui.gradio_app import build_app
from app.utils.device import RuntimeDevice


class FakeProvider(TranslationProvider):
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


def test_build_app_returns_gradio_blocks() -> None:
    provider = FakeProvider()
    config = AppConfig(
        default_engine=provider.key,
        providers={
            provider.key: ProviderSettings(
                key=provider.key,
                label=provider.label,
                model_name=provider.model_name,
            )
        },
    )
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

    demo = build_app(service=service, config=config)

    assert isinstance(demo, gr.Blocks)
