from __future__ import annotations

from typing import Any

from app.core.errors import (
    ModelLoadError,
    OfflineModelUnavailableError,
    UnsupportedRuntimeConfigurationError,
)
from app.providers.base import ProviderRuntimeSettings
from app.utils.device import RuntimeDevice, get_torch_dtype

OFFLINE_CACHE_MISS_MARKERS = (
    "local_files_only",
    "not found in the disk cache",
    "not found in local cache",
    "outgoing traffic has been disabled",
    "couldn't connect to 'https://huggingface.co'",
    "could not locate the requested files",
    "is not the path to a directory containing",
    "no such file or directory",
)


def build_pretrained_kwargs(runtime_settings: ProviderRuntimeSettings) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if runtime_settings.cache_dir is not None:
        kwargs["cache_dir"] = str(runtime_settings.cache_dir)
    if runtime_settings.offline_only:
        kwargs["local_files_only"] = True
    return kwargs


def resolve_transformers_dtype(
    runtime_device: RuntimeDevice,
    runtime_settings: ProviderRuntimeSettings,
    provider_label: str,
) -> Any:
    if runtime_settings.compute_type == "int8":
        raise UnsupportedRuntimeConfigurationError(
            provider_label=provider_label,
            detail="compute_type=int8 is not supported by the Transformers runtime path.",
        )

    try:
        return get_torch_dtype(runtime_device, runtime_settings.compute_type)
    except ValueError as error:
        raise UnsupportedRuntimeConfigurationError(provider_label, str(error)) from error


def raise_model_load_error(
    provider_label: str,
    model_name: str,
    runtime_settings: ProviderRuntimeSettings,
    error: Exception,
) -> None:
    detail = str(error)
    cache_dir = None if runtime_settings.cache_dir is None else str(runtime_settings.cache_dir)

    if runtime_settings.offline_only and _is_probable_cache_miss(detail):
        raise OfflineModelUnavailableError(
            provider_label=provider_label,
            model_name=model_name,
            cache_dir=cache_dir,
        ) from error

    if runtime_settings.offline_only:
        cache_hint = f" Cache directory: {cache_dir}." if cache_dir else ""
        raise ModelLoadError(
            provider_label=provider_label,
            model_name=model_name,
            detail=detail,
            user_message=(
                f"{provider_label} could not load its model while offline mode is enabled."
                f"{cache_hint} If the model is not cached locally, disable offline mode once "
                "to download it."
            ),
        ) from error

    cache_hint = f" Cache directory: {cache_dir}." if cache_dir else ""
    raise ModelLoadError(
        provider_label=provider_label,
        model_name=model_name,
        detail=detail,
        user_message=(
            f"{provider_label} could not load its model.{cache_hint} "
            "Check the model name and internet access for the first run."
        ),
    ) from error


def _is_probable_cache_miss(detail: str) -> bool:
    lowered_detail = detail.lower()
    return any(marker in lowered_detail for marker in OFFLINE_CACHE_MISS_MARKERS)
