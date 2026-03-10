from __future__ import annotations

import logging

import gradio as gr

from app.core.config import AppConfig, ProviderSettings
from app.core.logger import configure_logging
from app.providers.base import ProviderInfo, ProviderRuntimeSettings, TranslationProvider
from app.providers.ctranslate2_mt5_provider import CTranslate2MT5Provider
from app.providers.ctranslate2_nllb_provider import CTranslate2NLLBProvider
from app.providers.dictionary_base import DictionaryProvider
from app.providers.farsnet_provider import FarsNetDictionaryProvider
from app.providers.hf_mt5_provider import HuggingFaceMT5Provider
from app.providers.hf_nllb_provider import HuggingFaceNLLBProvider
from app.providers.local_dictionary_provider import LocalDictionaryProvider
from app.services.dictionary_service import DictionaryService
from app.services.translation_service import TranslationService
from app.ui.gradio_app import build_app
from app.utils.device import RuntimeDevice, detect_runtime_device

LOGGER = logging.getLogger(__name__)


def create_translation_service(config: AppConfig) -> TranslationService:
    runtime_device = detect_runtime_device(config.device)
    providers = create_translation_providers(config=config, runtime_device=runtime_device)
    return TranslationService(
        providers=providers,
        default_engine=config.default_engine,
        runtime_device=runtime_device,
        max_input_length=config.max_input_length,
    )


def create_dictionary_service(config: AppConfig) -> DictionaryService:
    return DictionaryService(
        providers=create_dictionary_providers(config),
        max_lookup_results=config.max_lookup_results,
    )


def create_translation_providers(
    config: AppConfig,
    runtime_device: RuntimeDevice,
) -> dict[str, TranslationProvider]:
    if config.model_cache_dir is not None and not config.offline_mode:
        config.model_cache_dir.mkdir(parents=True, exist_ok=True)

    runtime_settings = ProviderRuntimeSettings(
        cache_dir=config.model_cache_dir,
        offline_only=config.offline_mode,
        device=config.device,
        compute_type=config.compute_type,
    )

    return {
        engine_key: _build_provider(
            engine_key=engine_key,
            settings=settings,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
        )
        for engine_key, settings in config.providers.items()
    }


def create_dictionary_providers(config: AppConfig) -> list[DictionaryProvider]:
    return [
        LocalDictionaryProvider(data_path=config.dictionary_data_path),
        FarsNetDictionaryProvider(),
    ]


def create_app(config: AppConfig | None = None) -> gr.Blocks:
    app_config = config or AppConfig.from_env()
    configure_logging(app_config.log_level)
    translation_service = create_translation_service(app_config)
    dictionary_service = create_dictionary_service(app_config)
    return build_app(
        translation_service=translation_service,
        dictionary_service=dictionary_service,
        config=app_config,
    )


def main() -> None:
    config = AppConfig.from_env()
    demo = create_app(config)

    LOGGER.info(
        (
            "Starting translator app on http://%s:%s with default engine '%s', "
            "offline_mode=%s, cache_dir=%s, device=%s, compute_type=%s, "
            "max_input_length=%s, dictionary_data_path=%s."
        ),
        config.host,
        config.port,
        config.default_engine,
        config.offline_mode,
        config.model_cache_dir,
        config.device,
        config.compute_type,
        config.max_input_length,
        config.dictionary_data_path,
    )

    demo.launch(
        server_name=config.host,
        server_port=config.port,
        share=config.share,
        inbrowser=config.open_browser,
        show_error=True,
    )


def _build_provider(
    engine_key: str,
    settings: ProviderSettings,
    runtime_device: RuntimeDevice,
    runtime_settings: ProviderRuntimeSettings,
) -> TranslationProvider:
    info = ProviderInfo(
        key=engine_key,
        label=settings.label,
        model_name=settings.model_name,
    )

    if settings.backend == "transformers" and settings.architecture == "mt5":
        return HuggingFaceMT5Provider(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
        )

    if settings.backend == "transformers" and settings.architecture == "nllb":
        return HuggingFaceNLLBProvider(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
        )

    if settings.backend == "ctranslate2" and settings.architecture == "mt5":
        return CTranslate2MT5Provider(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
            converted_model_dir=settings.converted_model_dir,
            tokenizer_source=settings.tokenizer_source or settings.model_name,
        )

    if settings.backend == "ctranslate2" and settings.architecture == "nllb":
        return CTranslate2NLLBProvider(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
            converted_model_dir=settings.converted_model_dir,
            tokenizer_source=settings.tokenizer_source or settings.model_name,
        )

    raise ValueError(f"Unsupported provider key during startup: {engine_key}")


if __name__ == "__main__":
    main()
