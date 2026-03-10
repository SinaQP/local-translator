from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_DEVICE_OPTIONS = {"auto", "cpu", "cuda"}
SUPPORTED_COMPUTE_TYPES = {"auto", "int8", "float16", "float32"}


def _get_bool_env(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        return int(raw_value)
    except ValueError:
        return default


def _get_positive_int_env(name: str, default: int) -> int:
    value = _get_int_env(name, default)
    if value <= 0:
        return default
    return value


def _get_path_env(name: str) -> Path | None:
    raw_value = os.getenv(name)
    if raw_value is None:
        return None

    trimmed_value = raw_value.strip()
    if not trimmed_value:
        return None

    return Path(trimmed_value).expanduser()


def _get_choice_env(name: str, default: str, allowed_values: set[str]) -> str:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in allowed_values:
        return normalized
    return default


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    key: str
    label: str
    model_name: str
    backend: str = "transformers"
    architecture: str = "mt5"
    converted_model_dir: Path | None = None
    tokenizer_source: str | None = None


@dataclass(frozen=True, slots=True)
class AppConfig:
    MT5_ENGINE = "hf_mt5"
    NLLB_ENGINE = "hf_nllb"
    CT2_MT5_ENGINE = "ct2_mt5"
    CT2_NLLB_ENGINE = "ct2_nllb"
    DEFAULT_MAX_INPUT_LENGTH = 2000
    DEFAULT_MAX_LOOKUP_RESULTS = 5

    host: str = "127.0.0.1"
    port: int = 7860
    log_level: str = "INFO"
    default_engine: str = MT5_ENGINE
    model_cache_dir: Path | None = None
    offline_mode: bool = False
    device: str = "auto"
    compute_type: str = "auto"
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    enable_advanced_nllb: bool = True
    dictionary_data_path: Path = field(default_factory=lambda: _default_dictionary_data_path())
    max_lookup_results: int = DEFAULT_MAX_LOOKUP_RESULTS
    open_browser: bool = True
    share: bool = False
    providers: dict[str, ProviderSettings] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "AppConfig":
        _load_dotenv_file()

        providers = {
            cls.MT5_ENGINE: ProviderSettings(
                key=cls.MT5_ENGINE,
                label="HF mT5 Large (Parsinlu EN->FA)",
                model_name=os.getenv(
                    "HF_MT5_MODEL_NAME",
                    "persiannlp/mt5-large-parsinlu-translation_en_fa",
                ),
                backend="transformers",
                architecture="mt5",
            ),
        }
        advanced_nllb_enabled = _get_bool_env("APP_ENABLE_ADVANCED_NLLB", True)

        if advanced_nllb_enabled:
            providers[cls.NLLB_ENGINE] = ProviderSettings(
                key=cls.NLLB_ENGINE,
                label="HF NLLB-200 1.3B (EN->FA)",
                model_name=os.getenv(
                    "HF_NLLB_MODEL_NAME",
                    "facebook/nllb-200-distilled-1.3B",
                ),
                backend="transformers",
                architecture="nllb",
            )
        providers.update(_build_ct2_provider_settings())

        default_engine = (
            os.getenv("APP_DEFAULT_TRANSLATION_MODEL")
            or os.getenv("APP_DEFAULT_MODEL")
            or os.getenv("APP_DEFAULT_ENGINE")
            or cls.MT5_ENGINE
        )
        if default_engine not in providers:
            default_engine = cls.MT5_ENGINE

        return cls(
            host=os.getenv("APP_HOST", "127.0.0.1"),
            port=_get_int_env("APP_PORT", 7860),
            log_level=os.getenv("APP_LOG_LEVEL", "INFO").upper(),
            default_engine=default_engine,
            model_cache_dir=_get_path_env("APP_MODEL_CACHE_DIR"),
            offline_mode=_get_bool_env("APP_OFFLINE_MODE", False),
            device=_get_choice_env(
                "APP_DEVICE",
                "auto",
                SUPPORTED_DEVICE_OPTIONS,
            ),
            compute_type=_get_choice_env(
                "APP_COMPUTE_TYPE",
                "auto",
                SUPPORTED_COMPUTE_TYPES,
            ),
            max_input_length=_get_positive_int_env(
                "APP_MAX_INPUT_LENGTH",
                cls.DEFAULT_MAX_INPUT_LENGTH,
            ),
            enable_advanced_nllb=advanced_nllb_enabled,
            dictionary_data_path=_get_path_env("APP_DICTIONARY_DATA_PATH")
            or _default_dictionary_data_path(),
            max_lookup_results=_get_positive_int_env(
                "APP_MAX_LOOKUP_RESULTS",
                cls.DEFAULT_MAX_LOOKUP_RESULTS,
            ),
            open_browser=_get_bool_env("APP_OPEN_BROWSER", True),
            share=_get_bool_env("APP_SHARE", False),
            providers=providers,
        )


def _load_dotenv_file(dotenv_path: Path = Path(".env")) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, raw_value = line.split("=", 1)
        os.environ.setdefault(key.strip(), raw_value.strip().strip("\"'"))


def _build_ct2_provider_settings() -> dict[str, ProviderSettings]:
    provider_settings: dict[str, ProviderSettings] = {}

    ct2_mt5_model_dir = _get_path_env("CT2_MT5_MODEL_DIR")
    if ct2_mt5_model_dir is not None:
        provider_settings[AppConfig.CT2_MT5_ENGINE] = ProviderSettings(
            key=AppConfig.CT2_MT5_ENGINE,
            label="CTranslate2 mT5 (Parsinlu EN->FA)",
            model_name=os.getenv(
                "HF_MT5_MODEL_NAME",
                "persiannlp/mt5-large-parsinlu-translation_en_fa",
            ),
            backend="ctranslate2",
            architecture="mt5",
            converted_model_dir=ct2_mt5_model_dir,
            tokenizer_source=os.getenv(
                "CT2_MT5_TOKENIZER_SOURCE",
                os.getenv(
                    "HF_MT5_MODEL_NAME",
                    "persiannlp/mt5-large-parsinlu-translation_en_fa",
                ),
            ),
        )

    ct2_nllb_model_dir = _get_path_env("CT2_NLLB_MODEL_DIR")
    if ct2_nllb_model_dir is not None:
        provider_settings[AppConfig.CT2_NLLB_ENGINE] = ProviderSettings(
            key=AppConfig.CT2_NLLB_ENGINE,
            label="CTranslate2 NLLB-200 (EN->FA)",
            model_name=os.getenv(
                "HF_NLLB_MODEL_NAME",
                "facebook/nllb-200-distilled-1.3B",
            ),
            backend="ctranslate2",
            architecture="nllb",
            converted_model_dir=ct2_nllb_model_dir,
            tokenizer_source=os.getenv(
                "CT2_NLLB_TOKENIZER_SOURCE",
                os.getenv(
                    "HF_NLLB_MODEL_NAME",
                    "facebook/nllb-200-distilled-1.3B",
                ),
            ),
        )

    return provider_settings


def _default_dictionary_data_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "dictionary" / "local_dictionary.json"
