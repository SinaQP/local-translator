from __future__ import annotations

from app.core.config import AppConfig


def test_from_env_reads_translation_and_dictionary_settings(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_ENABLE_ADVANCED_NLLB", "true")
    monkeypatch.setenv("APP_DEFAULT_TRANSLATION_MODEL", AppConfig.NLLB_ENGINE)
    monkeypatch.setenv("APP_MODEL_CACHE_DIR", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("APP_OFFLINE_MODE", "true")
    monkeypatch.setenv("APP_DEVICE", "cuda")
    monkeypatch.setenv("APP_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("APP_MAX_INPUT_LENGTH", "123")
    monkeypatch.setenv("APP_DICTIONARY_DATA_PATH", str(tmp_path / "dictionary.json"))
    monkeypatch.setenv("APP_MAX_LOOKUP_RESULTS", "7")

    config = AppConfig.from_env()

    assert config.default_engine == AppConfig.NLLB_ENGINE
    assert config.model_cache_dir == tmp_path / "hf-cache"
    assert config.offline_mode is True
    assert config.device == "cuda"
    assert config.compute_type == "float16"
    assert config.max_input_length == 123
    assert config.dictionary_data_path == tmp_path / "dictionary.json"
    assert config.max_lookup_results == 7
    assert config.enable_advanced_nllb is True


def test_from_env_preserves_legacy_default_engine_setting(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_DEFAULT_TRANSLATION_MODEL", raising=False)
    monkeypatch.delenv("APP_DEFAULT_MODEL", raising=False)
    monkeypatch.setenv("APP_DEFAULT_ENGINE", AppConfig.MT5_ENGINE)

    config = AppConfig.from_env()

    assert config.default_engine == AppConfig.MT5_ENGINE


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
