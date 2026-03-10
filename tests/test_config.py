from __future__ import annotations

from app.core.config import AppConfig


def test_from_env_reads_cache_and_translation_settings(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_DEFAULT_MODEL", AppConfig.NLLB_ENGINE)
    monkeypatch.setenv("APP_MODEL_CACHE_DIR", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("APP_OFFLINE_MODE", "true")
    monkeypatch.setenv("APP_DEVICE", "cuda")
    monkeypatch.setenv("APP_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("APP_MAX_INPUT_LENGTH", "123")

    config = AppConfig.from_env()

    assert config.default_engine == AppConfig.NLLB_ENGINE
    assert config.model_cache_dir == tmp_path / "hf-cache"
    assert config.offline_mode is True
    assert config.device == "cuda"
    assert config.compute_type == "float16"
    assert config.max_input_length == 123


def test_from_env_preserves_app_default_engine_compatibility(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_DEFAULT_MODEL", raising=False)
    monkeypatch.setenv("APP_DEFAULT_ENGINE", AppConfig.NLLB_ENGINE)

    config = AppConfig.from_env()

    assert config.default_engine == AppConfig.NLLB_ENGINE


def test_from_env_adds_ct2_provider_when_model_dir_is_configured(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CT2_MT5_MODEL_DIR", str(tmp_path / "ct2-mt5"))
    monkeypatch.setenv("CT2_MT5_TOKENIZER_SOURCE", "custom-mt5-tokenizer")

    config = AppConfig.from_env()

    ct2_provider = config.providers[AppConfig.CT2_MT5_ENGINE]
    assert ct2_provider.backend == "ctranslate2"
    assert ct2_provider.architecture == "mt5"
    assert ct2_provider.converted_model_dir == tmp_path / "ct2-mt5"
    assert ct2_provider.tokenizer_source == "custom-mt5-tokenizer"
