from __future__ import annotations

import logging
from typing import Any

from app.core.errors import TranslationFailedError
from app.providers.base import ProviderInfo, ProviderRuntimeSettings, TranslationProvider
from app.providers.hf_support import (
    build_pretrained_kwargs,
    raise_model_load_error,
    resolve_transformers_dtype,
)
from app.utils.device import RuntimeDevice

LOGGER = logging.getLogger(__name__)


class HuggingFaceNLLBProvider(TranslationProvider):
    SOURCE_LANGUAGE = "eng_Latn"
    TARGET_LANGUAGE_CANDIDATES = ("pes_Arab", "fas_Arab")

    def __init__(
        self,
        info: ProviderInfo,
        runtime_device: RuntimeDevice,
        runtime_settings: ProviderRuntimeSettings | None = None,
    ) -> None:
        super().__init__(
            info=info,
            runtime_device=runtime_device,
            runtime_settings=runtime_settings,
        )
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._target_language_code: str | None = None
        self._target_language_token_id: int | None = None

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        LOGGER.info("Loading NLLB model '%s'.", self.model_name)

        try:
            self._tokenizer = self._create_tokenizer()

            lang_code_to_id = getattr(self._tokenizer, "lang_code_to_id", {})
            self._target_language_code = next(
                (
                    candidate
                    for candidate in self.TARGET_LANGUAGE_CANDIDATES
                    if candidate in lang_code_to_id
                ),
                None,
            )

            if self._target_language_code is None:
                raise ValueError("No supported Persian language code was found in the tokenizer.")

            self._target_language_token_id = lang_code_to_id[self._target_language_code]
            self._model = self._create_model()
            self._model.to(self.runtime_device.torch_device)
            self._model.eval()
        except Exception as error:
            raise_model_load_error(
                provider_label=self.label,
                model_name=self.model_name,
                runtime_settings=self.runtime_settings,
                error=error,
            )

    def translate(self, text: str) -> str:
        self.load()

        try:
            import torch

            tokenizer = self._require_tokenizer()
            model = self._require_model()
            target_language_token_id = self._require_target_language_token_id()

            encoded_input = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            encoded_input = {
                key: value.to(model.device)
                for key, value in encoded_input.items()
            }

            with torch.inference_mode():
                generated_tokens = model.generate(
                    **encoded_input,
                    forced_bos_token_id=target_language_token_id,
                    max_new_tokens=256,
                )

            translated_text = tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
            )[0]
            return translated_text.strip()
        except TranslationFailedError:
            raise
        except Exception as error:
            raise TranslationFailedError(self.label, str(error)) from error

    def _require_model(self) -> Any:
        if self._model is None:
            raise TranslationFailedError(self.label, "Model was not loaded.")
        return self._model

    def _require_target_language_token_id(self) -> int:
        if self._target_language_token_id is None:
            raise TranslationFailedError(self.label, "Target language token id is unavailable.")
        return self._target_language_token_id

    def _require_tokenizer(self) -> Any:
        if self._tokenizer is None:
            raise TranslationFailedError(self.label, "Tokenizer was not loaded.")
        return self._tokenizer

    def _create_model(self) -> Any:
        from transformers import AutoModelForSeq2SeqLM

        return AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            dtype=resolve_transformers_dtype(
                runtime_device=self.runtime_device,
                runtime_settings=self.runtime_settings,
                provider_label=self.label,
            ),
            **build_pretrained_kwargs(self.runtime_settings),
        )

    def _create_tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            self.model_name,
            src_lang=self.SOURCE_LANGUAGE,
            **build_pretrained_kwargs(self.runtime_settings),
        )
