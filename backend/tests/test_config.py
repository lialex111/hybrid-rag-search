import pytest
from fastapi.testclient import TestClient

from rag_search.config import Settings


def test_settings_read_environment_variables(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test@localhost/test")
    monkeypatch.setenv("CHAT_MODEL", "openai/test-model")
    monkeypatch.setenv("RERANK_MODEL", "cohere/test-rerank")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("MAX_RETRIES", "4")

    settings = Settings(_env_file=None)

    assert settings.openrouter_api_key.get_secret_value() == "test-key"
    assert settings.database_url.get_secret_value() == "postgresql://test@localhost/test"
    assert settings.chat_model == "openai/test-model"
    assert settings.rerank_model == "cohere/test-rerank"
    assert settings.llm_timeout_seconds == 12.5
    assert settings.max_retries == 4


def test_chat_model_defaults_to_gpt_6_luna():
    settings = Settings(_env_file=None)

    assert settings.chat_model == "openai/gpt-6-luna"


def test_api_requirements_report_missing_settings(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(_env_file=None)

    with pytest.raises(
        ValueError,
        match="OPENROUTER_API_KEY, DATABASE_URL",
    ):
        settings.validate_api_requirements()


def test_api_startup_fails_when_required_settings_are_missing(monkeypatch):
    from rag_search.api import app as api_module

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api_module, "get_settings", lambda: Settings(_env_file=None))

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY, DATABASE_URL"):
        with TestClient(api_module.app):
            pass


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("MAX_RETRIES", "-1"),
    ),
)
def test_settings_reject_invalid_limits(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        Settings(_env_file=None)
