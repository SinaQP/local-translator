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
    monkeypatch.setenv("APP_MAX_INPUT_LENGTH", "123")

    config = AppConfig.from_env()

    assert config.default_engine == AppConfig.NLLB_ENGINE
    assert config.model_cache_dir == tmp_path / "hf-cache"
    assert config.offline_mode is True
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
