from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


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


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    key: str
    label: str
    model_name: str


@dataclass(frozen=True, slots=True)
class AppConfig:
    MT5_ENGINE = "hf_mt5"
    NLLB_ENGINE = "hf_nllb"
    DEFAULT_MAX_INPUT_LENGTH = 2000

    host: str = "127.0.0.1"
    port: int = 7860
    log_level: str = "INFO"
    default_engine: str = MT5_ENGINE
    model_cache_dir: Path | None = None
    offline_mode: bool = False
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    open_browser: bool = True
    share: bool = False
    providers: dict[str, ProviderSettings] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "AppConfig":
        _load_dotenv_file()

        providers = {
            cls.MT5_ENGINE: ProviderSettings(
                key=cls.MT5_ENGINE,
                label="HF mT5 (Parsinlu EN->FA)",
                model_name=os.getenv(
                    "HF_MT5_MODEL_NAME",
                    "persiannlp/mt5-small-parsinlu-translation_en_fa",
                ),
            ),
            cls.NLLB_ENGINE: ProviderSettings(
                key=cls.NLLB_ENGINE,
                label="HF NLLB-200 (EN->FA)",
                model_name=os.getenv(
                    "HF_NLLB_MODEL_NAME",
                    "facebook/nllb-200-distilled-600M",
                ),
            ),
        }

        default_engine = (
            os.getenv("APP_DEFAULT_MODEL")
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
            max_input_length=_get_positive_int_env(
                "APP_MAX_INPUT_LENGTH",
                cls.DEFAULT_MAX_INPUT_LENGTH,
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
