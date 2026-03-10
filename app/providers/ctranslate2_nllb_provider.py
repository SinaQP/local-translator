from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.errors import ModelLoadError
from app.providers.base import ProviderInfo, ProviderRuntimeSettings
from app.providers.ctranslate2_base import CTranslate2TranslationProvider
from app.providers.ctranslate2_conversion import ConversionRecipe, build_nllb_conversion_recipe
from app.utils.device import RuntimeDevice


class CTranslate2NLLBProvider(CTranslate2TranslationProvider):
    SOURCE_LANGUAGE = "eng_Latn"
    TARGET_LANGUAGE_CANDIDATES = ("pes_Arab", "fas_Arab")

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
            converted_model_dir=converted_model_dir,
            tokenizer_source=tokenizer_source,
        )
        self._target_language_code: str | None = None

    def _build_conversion_recipe(self, output_dir: Path) -> ConversionRecipe:
        return build_nllb_conversion_recipe(self.model_name, output_dir)

    def _encode_source_tokens(self, text: str, tokenizer: Any) -> list[str]:
        token_ids = tokenizer.encode(
            text,
            truncation=True,
            max_length=self.MAX_SOURCE_TOKENS,
        )
        return tokenizer.convert_ids_to_tokens(token_ids)

    def _decode_target_tokens(self, output_tokens: list[str], tokenizer: Any) -> str:
        target_language_code = self._require_target_language_code()
        if output_tokens and output_tokens[0] == target_language_code:
            output_tokens = output_tokens[1:]
        target_token_ids = tokenizer.convert_tokens_to_ids(output_tokens)
        return tokenizer.decode(target_token_ids, skip_special_tokens=True)

    def _translation_kwargs(self) -> dict[str, Any]:
        return {
            "target_prefix": [[self._require_target_language_code()]],
        }

    def _tokenizer_init_kwargs(self) -> dict[str, Any]:
        return {"src_lang": self.SOURCE_LANGUAGE}

    def _on_tokenizer_loaded(self, tokenizer: Any) -> None:
        lang_code_to_id = getattr(tokenizer, "lang_code_to_id", {})
        self._target_language_code = next(
            (
                candidate
                for candidate in self.TARGET_LANGUAGE_CANDIDATES
                if candidate in lang_code_to_id
            ),
            None,
        )
        if self._target_language_code is None:
            raise ModelLoadError(
                self.label,
                self.model_name,
                "No supported Persian language code was found in the tokenizer.",
            )

    def _require_target_language_code(self) -> str:
        if self._target_language_code is None:
            raise ModelLoadError(
                self.label,
                self.model_name,
                "Target language code is unavailable.",
            )
        return self._target_language_code
