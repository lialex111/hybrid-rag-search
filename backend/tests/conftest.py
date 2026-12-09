from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag_search import providers, request_context, store
from rag_search.api import app as api_module
from rag_search.api import generation
from rag_search.config import Settings
from tests.helpers import make_chunk


class FakeLLMClient:
    def __init__(self):
        self.responses = []
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create),
        )

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("The fake LLM client has no queued response.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(**kwargs)
        return response


@pytest.fixture
def fake_llm_client():
    return FakeLLMClient()


@pytest.fixture
def test_settings():
    return Settings(
        _env_file=None,
        openrouter_api_key="test-key",
        database_url="postgresql://test@localhost/test",
        # Pinned so cost assertions do not depend on the configured default.
        chat_model="openai/gpt-4o-mini",
        max_retries=0,
        request_timeout_seconds=5,
    )


@pytest.fixture
def startup_chunks():
    """Chunks the API loads at startup; tests may replace the list contents."""
    return [make_chunk(0), make_chunk(1, source="postgresql", version="18")]


@pytest.fixture
def client(monkeypatch, fake_llm_client, test_settings, startup_chunks):
    monkeypatch.setattr(store, "initialize_database", lambda: None)
    monkeypatch.setattr(store, "load_document_chunks", lambda: list(startup_chunks))
    monkeypatch.setattr(store, "reserve_daily_request", lambda: True)
    for module in (api_module, generation, providers, request_context):
        monkeypatch.setattr(module, "get_settings", lambda: test_settings)
    api_module.app.dependency_overrides[api_module.get_client] = (
        lambda: fake_llm_client
    )
    api_module.app.dependency_overrides[store.get_connection] = lambda: object()
    with TestClient(api_module.app) as test_client:
        yield test_client
    api_module.app.dependency_overrides.clear()
