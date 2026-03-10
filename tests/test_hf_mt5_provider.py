from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.core.errors import OfflineModelUnavailableError, UnsupportedRuntimeConfigurationError
from app.providers.base import ProviderInfo, ProviderRuntimeSettings
from app.providers.hf_mt5_provider import HuggingFaceMT5Provider
from app.providers.hf_support import resolve_transformers_dtype
from app.utils.device import RuntimeDevice


class DummyModel:
    def __init__(self) -> None:
        self.device = "cpu"

    def eval(self) -> "DummyModel":
        return self

    def to(self, device: str) -> "DummyModel":
        self.device = device
        return self


class InspectableMT5Provider(HuggingFaceMT5Provider):
    def __init__(
        self,
        runtime_settings: ProviderRuntimeSettings,
        tokenizer_error: Exception | None = None,
    ) -> None:
        super().__init__(
            info=ProviderInfo(
                key="hf_mt5",
                label="HF mT5 (Parsinlu EN->FA)",
                model_name="persiannlp/mt5-small-parsinlu-translation_en_fa",
            ),
            runtime_device=RuntimeDevice(
                requested_device="auto",
                torch_device="cpu",
                ctranslate2_device="cpu",
                label="CPU",
                torch_dtype_name="float32",
            ),
            runtime_settings=runtime_settings,
        )
        self.tokenizer_kwargs: dict[str, Any] | None = None
        self.model_kwargs: dict[str, Any] | None = None
        self._tokenizer_error = tokenizer_error

    def _create_model(self) -> DummyModel:
        self.model_kwargs = self._pretrained_kwargs_snapshot()
        return DummyModel()

    def _create_tokenizer(self) -> object:
        self.tokenizer_kwargs = self._pretrained_kwargs_snapshot()
        if self._tokenizer_error is not None:
            raise self._tokenizer_error
        return object()

    def _pretrained_kwargs_snapshot(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.runtime_settings.cache_dir is not None:
            kwargs["cache_dir"] = str(self.runtime_settings.cache_dir)
        if self.runtime_settings.offline_only:
            kwargs["local_files_only"] = True
        return kwargs


def test_provider_passes_cache_dir_and_offline_mode_to_pretrained_loaders(
    tmp_path: Path,
) -> None:
    provider = InspectableMT5Provider(
        runtime_settings=ProviderRuntimeSettings(
            cache_dir=tmp_path / "hf-cache",
            offline_only=True,
        )
    )

    provider.load()

    assert provider.tokenizer_kwargs == {
        "cache_dir": str(tmp_path / "hf-cache"),
        "local_files_only": True,
    }
    assert provider.model_kwargs == {
        "cache_dir": str(tmp_path / "hf-cache"),
        "local_files_only": True,
    }


def test_provider_raises_clear_error_when_offline_model_is_missing(
    tmp_path: Path,
) -> None:
    provider = InspectableMT5Provider(
        runtime_settings=ProviderRuntimeSettings(
            cache_dir=tmp_path / "hf-cache",
            offline_only=True,
        ),
        tokenizer_error=OSError(
            "Cannot find the requested files in the local cache and outgoing traffic "
            "has been disabled."
        ),
    )

    with pytest.raises(OfflineModelUnavailableError):
        provider.load()


def test_transformers_runtime_rejects_int8_compute_type() -> None:
    with pytest.raises(UnsupportedRuntimeConfigurationError):
        resolve_transformers_dtype(
            runtime_device=RuntimeDevice(
                requested_device="auto",
                torch_device="cpu",
                ctranslate2_device="cpu",
                label="CPU",
                torch_dtype_name="float32",
            ),
            runtime_settings=ProviderRuntimeSettings(compute_type="int8"),
            provider_label="HF mT5 (Parsinlu EN->FA)",
        )


def test_transformers_runtime_rejects_cpu_float16() -> None:
    with pytest.raises(UnsupportedRuntimeConfigurationError):
        resolve_transformers_dtype(
            runtime_device=RuntimeDevice(
                requested_device="auto",
                torch_device="cpu",
                ctranslate2_device="cpu",
                label="CPU",
                torch_dtype_name="float32",
            ),
            runtime_settings=ProviderRuntimeSettings(compute_type="float16"),
            provider_label="HF mT5 (Parsinlu EN->FA)",
        )
