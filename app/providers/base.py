from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from app.utils.device import RuntimeDevice


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    key: str
    label: str
    model_name: str


@dataclass(frozen=True, slots=True)
class ProviderRuntimeSettings:
    cache_dir: Path | None = None
    offline_only: bool = False
    device: str = "auto"
    compute_type: str = "auto"


class TranslationProvider(ABC):
    def __init__(
        self,
        info: ProviderInfo,
        runtime_device: RuntimeDevice,
        runtime_settings: ProviderRuntimeSettings | None = None,
    ) -> None:
        self._info = info
        self._runtime_device = runtime_device
        self._runtime_settings = runtime_settings or ProviderRuntimeSettings()

    @property
    def key(self) -> str:
        return self._info.key

    @property
    def label(self) -> str:
        return self._info.label

    @property
    def model_name(self) -> str:
        return self._info.model_name

    @property
    def runtime_device(self) -> RuntimeDevice:
        return self._runtime_device

    @property
    def runtime_settings(self) -> ProviderRuntimeSettings:
        return self._runtime_settings

    @property
    def runtime_label(self) -> str:
        return self.runtime_device.label

    @abstractmethod
    def load(self) -> None:
        """Load the model and tokenizer if needed."""

    @abstractmethod
    def translate(self, text: str) -> str:
        """Translate English text into Persian."""
