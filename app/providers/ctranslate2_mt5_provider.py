from __future__ import annotations

from pathlib import Path
from typing import Any

from app.providers.base import ProviderInfo, ProviderRuntimeSettings
from app.providers.ctranslate2_base import CTranslate2TranslationProvider
from app.providers.ctranslate2_conversion import ConversionRecipe, build_mt5_conversion_recipe
from app.utils.device import RuntimeDevice


class CTranslate2MT5Provider(CTranslate2TranslationProvider):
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

    def _build_conversion_recipe(self, output_dir: Path) -> ConversionRecipe:
        return build_mt5_conversion_recipe(self.model_name, output_dir)

    def _encode_source_tokens(self, text: str, tokenizer: Any) -> list[str]:
        token_ids = tokenizer.encode(
            text,
            truncation=True,
            max_length=self.MAX_SOURCE_TOKENS,
        )
        return tokenizer.convert_ids_to_tokens(token_ids)

    def _decode_target_tokens(self, output_tokens: list[str], tokenizer: Any) -> str:
        target_token_ids = tokenizer.convert_tokens_to_ids(output_tokens)
        return tokenizer.decode(target_token_ids, skip_special_tokens=True)

    def _tokenizer_init_kwargs(self) -> dict[str, Any]:
        return {
            "legacy": True,
            "use_fast": False,
        }
