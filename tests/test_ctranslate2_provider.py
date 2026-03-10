from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import ConvertedModelNotAvailableError
from app.providers.base import ProviderInfo, ProviderRuntimeSettings
from app.providers.ctranslate2_mt5_provider import CTranslate2MT5Provider
from app.utils.device import RuntimeDevice


def test_ct2_provider_requires_converted_model_directory(tmp_path: Path) -> None:
    provider = CTranslate2MT5Provider(
        info=ProviderInfo(
            key="ct2_mt5",
            label="CTranslate2 mT5 (Parsinlu EN->FA)",
            model_name="persiannlp/mt5-small-parsinlu-translation_en_fa",
        ),
        runtime_device=RuntimeDevice(
            requested_device="auto",
            torch_device="cpu",
            ctranslate2_device="cpu",
            label="CPU",
            torch_dtype_name="float32",
        ),
        runtime_settings=ProviderRuntimeSettings(
            device="auto",
            compute_type="auto",
        ),
        converted_model_dir=tmp_path / "missing-model",
        tokenizer_source="persiannlp/mt5-small-parsinlu-translation_en_fa",
    )

    with pytest.raises(ConvertedModelNotAvailableError):
        provider.load()
