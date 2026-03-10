from __future__ import annotations

import logging
from abc import abstractmethod
from pathlib import Path
from typing import Any

from app.core.errors import (
    ConvertedModelNotAvailableError,
    MissingDependencyError,
    ModelLoadError,
    TranslationFailedError,
)
from app.providers.base import ProviderInfo, ProviderRuntimeSettings, TranslationProvider
from app.providers.ctranslate2_conversion import ConversionRecipe
from app.providers.hf_support import build_pretrained_kwargs, raise_model_load_error
from app.utils.device import RuntimeDevice

LOGGER = logging.getLogger(__name__)


class CTranslate2TranslationProvider(TranslationProvider):
    MAX_SOURCE_TOKENS = 512

    def __init__(
        self,
        info: ProviderInfo,
        runtime_device: RuntimeDevice,
        runtime_settings: ProviderRuntimeSettings | None,
        converted_model_dir: Path | None,
        tokenizer_source: str,
    ) -> None:
        super().__init__(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
        )
        self._converted_model_dir = converted_model_dir
        self._tokenizer_source = tokenizer_source
        self._translator: Any | None = None
        self._tokenizer: Any | None = None

    @property
    def runtime_label(self) -> str:
        if self._translator is not None:
            device = str(getattr(self._translator, "device", self.runtime_settings.device))
            return _format_ct2_runtime_label(device)
        if self.runtime_settings.device == "cuda":
            return _format_ct2_runtime_label("cuda")
        if self.runtime_settings.device == "cpu":
            return _format_ct2_runtime_label("cpu")
        return _format_ct2_runtime_label(self.runtime_device.ctranslate2_device)

    def load(self) -> None:
        if self._translator is not None and self._tokenizer is not None:
            return

        converted_model_dir = self._require_converted_model_dir()
        LOGGER.info(
            "Loading CTranslate2 model '%s' from '%s'.",
            self.model_name,
            converted_model_dir,
        )

        try:
            import ctranslate2
        except ImportError as error:
            raise MissingDependencyError("ctranslate2", self.label) from error

        try:
            self._tokenizer = self._create_tokenizer()
            self._translator = ctranslate2.Translator(
                str(converted_model_dir),
                device=self.runtime_device.ctranslate2_device
                if self.runtime_settings.device == "auto"
                else self.runtime_settings.device,
                compute_type=self.runtime_settings.compute_type,
            )
        except TranslationFailedError:
            raise
        except ModelLoadError:
            raise
        except Exception as error:
            raise ModelLoadError(self.label, self.model_name, str(error)) from error

    def translate(self, text: str) -> str:
        self.load()

        try:
            tokenizer = self._require_tokenizer()
            translator = self._require_translator()
            source_tokens = self._encode_source_tokens(text, tokenizer)
            translation_results = translator.translate_batch(
                [source_tokens],
                **self._translation_kwargs(),
            )
            output_tokens = translation_results[0].hypotheses[0]
            translated_text = self._decode_target_tokens(output_tokens, tokenizer)
            return translated_text.strip()
        except TranslationFailedError:
            raise
        except Exception as error:
            raise TranslationFailedError(self.label, str(error)) from error

    def _create_tokenizer(self) -> Any:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self._tokenizer_source,
                **self._tokenizer_init_kwargs(),
                **build_pretrained_kwargs(self.runtime_settings),
            )
            self._on_tokenizer_loaded(tokenizer)
            return tokenizer
        except Exception as error:
            raise_model_load_error(
                provider_label=self.label,
                model_name=self._tokenizer_source,
                runtime_settings=self.runtime_settings,
                error=error,
            )

    def _require_converted_model_dir(self) -> Path:
        if self._converted_model_dir is None:
            raise ConvertedModelNotAvailableError(
                provider_label=self.label,
                converted_model_dir="<unset>",
                conversion_command=self._build_conversion_recipe(Path("<output_dir>")).command,
            )

        model_bin_path = self._converted_model_dir / "model.bin"
        if model_bin_path.exists():
            return self._converted_model_dir

        raise ConvertedModelNotAvailableError(
            provider_label=self.label,
            converted_model_dir=str(self._converted_model_dir),
            conversion_command=self._build_conversion_recipe(self._converted_model_dir).command,
        )

    def _require_tokenizer(self) -> Any:
        if self._tokenizer is None:
            raise TranslationFailedError(self.label, "Tokenizer was not loaded.")
        return self._tokenizer

    def _require_translator(self) -> Any:
        if self._translator is None:
            raise TranslationFailedError(self.label, "CTranslate2 translator was not loaded.")
        return self._translator

    def _on_tokenizer_loaded(self, tokenizer: Any) -> None:
        return None

    def _tokenizer_init_kwargs(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def _build_conversion_recipe(self, output_dir: Path) -> ConversionRecipe:
        """Build a documented conversion recipe for this provider."""

    @abstractmethod
    def _encode_source_tokens(self, text: str, tokenizer: Any) -> list[str]:
        """Convert source text to CTranslate2 input tokens."""

    @abstractmethod
    def _decode_target_tokens(self, output_tokens: list[str], tokenizer: Any) -> str:
        """Convert CTranslate2 output tokens back to text."""

    def _translation_kwargs(self) -> dict[str, Any]:
        return {}


def _format_ct2_runtime_label(device: str) -> str:
    if device == "cuda":
        return "GPU (CUDA via CTranslate2)"
    return "CPU (CTranslate2)"
