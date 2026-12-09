from types import SimpleNamespace

import pytest
import httpx2
from openai import APIConnectionError, APITimeoutError, BadRequestError, RateLimitError

from rag_search import providers
from rag_search.config import Settings
from rag_search.models import MODELS
from rag_search.request_context import RequestState, request_state


def test_get_client_uses_root_env_and_openrouter(monkeypatch):
    client_options = {}
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(openrouter_api_key="test-key", llm_timeout_seconds=12),
    )

    def fake_openai(**kwargs):
        client_options.update(kwargs)
        return "client"

    monkeypatch.setattr(providers, "OpenAI", fake_openai)

    assert providers.get_client() == "client"
    assert client_options == {
        "api_key": "test-key",
        "base_url": "https://openrouter.ai/api/v1",
        "timeout": 12,
        "max_retries": 0,
    }


def test_get_client_reports_missing_openrouter_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(providers, "get_settings", lambda: Settings(_env_file=None))

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        providers.get_client()


def test_call_embeddings_orders_vectors_and_reports_usage(monkeypatch):
    request = {}
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.2] * 1536),
            SimpleNamespace(index=0, embedding=[0.1] * 1536),
        ],
        usage=SimpleNamespace(prompt_tokens=14),
    )
    client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **kwargs: request.update(kwargs) or response
        )
    )
    monkeypatch.setattr(providers, "get_client", lambda: client)

    result = providers.call_embeddings(["first", "second"])

    assert request["model"] == "openai/text-embedding-3-small"
    assert request["dimensions"] == 1536
    assert request["input"] == ["first", "second"]
    assert result.vectors[0][0] == 0.1
    assert result.vectors[1][0] == 0.2
    assert result.input_tokens == 14


def test_call_embeddings_requires_provider_usage(monkeypatch):
    response = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[0.1] * 1536)],
        usage=None,
    )
    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **_kwargs: response)
    )
    monkeypatch.setattr(providers, "get_client", lambda: client)

    with pytest.raises(ValueError, match="no input token usage"):
        providers.call_embeddings(["text"])


@pytest.mark.parametrize(
    ("model", "expected_model_id"),
    list(zip(
        MODELS,
        (
            "openai/gpt-6-luna",
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "anthropic/claude-haiku-4.5",
            "anthropic/claude-sonnet-4.6",
        ),
    )),
)
def test_call_model_sends_openrouter_model_and_uses_reported_usage(
    monkeypatch, model, expected_model_id
):
    request = {}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7),
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: request.update(kwargs) or response
            )
        )
    )
    monkeypatch.setattr(providers, "get_client", lambda: client)

    result = providers.call_model(model, "prompt", 0.5)

    assert request["model"] == expected_model_id
    assert request["temperature"] == 0.5
    assert result.input_tokens == 12
    assert result.output_tokens == 7
    assert result.ttft_seconds is None
    assert request["timeout"] > 0


def test_call_model_passes_structured_response_format(monkeypatch):
    request = {}
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "example", "strict": True, "schema": {}},
    }
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: request.update(kwargs) or response
            )
        )
    )
    monkeypatch.setattr(providers, "get_client", lambda: client)

    providers.call_model(
        MODELS[0],
        "prompt",
        0,
        response_format=response_format,
    )

    assert request["response_format"] == response_format


def test_call_model_streaming_measures_first_token_and_total_latency(monkeypatch):
    request = {}
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=" world"))],
            usage=None,
        ),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=2),
        ),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: request.update(kwargs) or iter(chunks)
            )
        )
    )
    timestamps = iter((10.0, 11.0, 13.0))
    monkeypatch.setattr(providers, "get_client", lambda: client)
    monkeypatch.setattr(providers.time, "perf_counter", lambda: next(timestamps))

    result = providers.call_model(MODELS[0], "prompt", 0.0, streaming=True)

    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    assert result.output == "Hello world"
    assert result.input_tokens == 12
    assert result.output_tokens == 2
    assert result.ttft_seconds == 1.0
    assert result.latency_seconds == 3.0


def _status_error(error_type, status_code: int, headers=None):
    response = httpx2.Response(
        status_code,
        headers=headers,
        request=httpx2.Request("POST", "https://example.test"),
    )
    return error_type("provider error", response=response, body=None)


def test_call_with_retries_retries_rate_limits_and_tracks_count(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=2),
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _delay: None)
    state_token = request_state.set(
        RequestState(
            deadline=providers.time.monotonic() + 10,
            request_id="test-request",
            model="openai/gpt-4o-mini",
        )
    )
    outcomes = iter(
        [
            _status_error(RateLimitError, 429, {"retry-after": "0"}),
            _status_error(RateLimitError, 429, {"retry-after": "0"}),
            "success",
        ]
    )
    calls = 0

    def operation(_timeout):
        nonlocal calls
        calls += 1
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    try:
        assert providers.call_with_retries(operation) == "success"
        assert calls == 3
        assert request_state.get().retry_count == 2
    finally:
        request_state.reset(state_token)


def test_call_with_retries_does_not_retry_bad_request(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=2),
    )
    calls = 0

    def operation(_timeout):
        nonlocal calls
        calls += 1
        raise _status_error(BadRequestError, 400)

    with pytest.raises(BadRequestError):
        providers.call_with_retries(operation)
    assert calls == 1


def test_call_with_retries_retries_connection_errors(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=1),
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _delay: None)
    request = httpx2.Request("POST", "https://example.test")
    outcomes = iter(
        [
            APIConnectionError(request=request),
            "success",
        ]
    )

    def operation(_timeout):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert providers.call_with_retries(operation) == "success"


def test_call_with_retries_retries_timeouts(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=1),
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _delay: None)
    request = httpx2.Request("POST", "https://example.test")
    outcomes = iter([APITimeoutError(request=request), "success"])

    def operation(_timeout):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert providers.call_with_retries(operation) == "success"


def test_call_timeout_uses_remaining_request_deadline(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, llm_timeout_seconds=30),
    )
    now = providers.time.monotonic()
    token = request_state.set(
        RequestState(
            deadline=now + 4,
            request_id="test-request",
            model="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr(providers.time, "monotonic", lambda: now)
    try:
        assert providers._call_timeout() == 4
    finally:
        request_state.reset(token)


def test_stream_retries_before_first_token(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=1),
    )
    monkeypatch.setattr(providers.time, "sleep", lambda _delay: None)
    request = httpx2.Request("POST", "https://example.test")
    calls = 0

    def operation(_timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIConnectionError(request=request)
        return iter([SimpleNamespace(choices=[], usage=None)])

    assert len(list(providers.stream_with_retries(operation))) == 1
    assert calls == 2


def test_stream_does_not_retry_after_first_token(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(_env_file=None, max_retries=2),
    )
    request = httpx2.Request("POST", "https://example.test")
    calls = 0

    def failed_stream():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))],
            usage=None,
        )
        raise APIConnectionError(request=request)

    def operation(_timeout):
        nonlocal calls
        calls += 1
        return failed_stream()

    stream = providers.stream_with_retries(operation)
    next(stream)
    with pytest.raises(APIConnectionError):
        next(stream)
    assert calls == 1


def test_retry_after_header_is_used_as_delay():
    error = _status_error(RateLimitError, 429, {"retry-after": "3.5"})

    assert providers._retry_delay(error, 0) == 3.5
