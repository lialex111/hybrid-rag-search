"""The single OpenRouter boundary: client, timeouts, retries, and usage."""

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

from rag_search.config import get_settings
from rag_search.models import Model
from rag_search.request_context import (
    RequestDeadlineExceeded,
    request_state,
)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
Result = TypeVar("Result")


@dataclass(frozen=True)
class CallResult:
    output: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    ttft_seconds: float | None = None


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    input_tokens: int


def get_client() -> OpenAI:
    settings = get_settings()
    api_key = settings.openrouter_api_key
    if api_key is None or not api_key.get_secret_value().strip():
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Set it in the repository-root .env "
            "file or the environment."
        )
    return OpenAI(
        api_key=api_key.get_secret_value(),
        base_url=OPENROUTER_BASE_URL,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )


def _call_timeout() -> float:
    timeout = get_settings().llm_timeout_seconds
    state = request_state.get()
    if state is None:
        return timeout
    remaining = state.deadline - time.monotonic()
    if remaining <= 0:
        raise RequestDeadlineExceeded("Request deadline exceeded.")
    return min(timeout, remaining)


def _retry_after_seconds(error: APIStatusError) -> float | None:
    value = error.response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, RequestDeadlineExceeded):
        return False
    if isinstance(
        error,
        (APITimeoutError, APIConnectionError, TimeoutError, ConnectionError),
    ):
        return True
    return isinstance(error, APIStatusError) and (
        error.status_code == 429 or 500 <= error.status_code <= 599
    )


def _retry_delay(error: Exception, retry_index: int) -> float:
    if isinstance(error, APIStatusError):
        retry_after = _retry_after_seconds(error)
        if retry_after is not None:
            return retry_after
    return random.uniform(0, min(30.0, 0.5 * (2**retry_index)))


def _wait_before_retry(error: Exception, retry_index: int) -> None:
    delay = _retry_delay(error, retry_index)
    state = request_state.get()
    if state is not None and delay >= state.deadline - time.monotonic():
        raise RequestDeadlineExceeded("Request deadline exceeded during retry.") from error
    if state is not None:
        state.retry_count += 1
    time.sleep(delay)


def call_with_retries(operation: Callable[[float], Result]) -> Result:
    max_retries = get_settings().max_retries
    for retry_index in range(max_retries + 1):
        try:
            return operation(_call_timeout())
        except Exception as exc:
            if retry_index >= max_retries or not _is_retryable(exc):
                raise
            _wait_before_retry(exc, retry_index)
    raise RuntimeError("Retry loop ended unexpectedly.")


def stream_with_retries(
    operation: Callable[[float], Iterator[object]],
) -> Iterator[object]:
    """Retry a stream only until its first text token has been yielded."""
    max_retries = get_settings().max_retries
    retry_index = 0
    while True:
        try:
            stream = operation(_call_timeout())
            for chunk in stream:
                choices = getattr(chunk, "choices", ())
                if choices and getattr(choices[0].delta, "content", None):
                    retry_index = max_retries + 1
                yield chunk
            return
        except Exception as exc:
            if retry_index >= max_retries or not _is_retryable(exc):
                raise
            _wait_before_retry(exc, retry_index)
            retry_index += 1


def _call_openrouter(
    model: str,
    prompt: str,
    temperature: float,
    streaming: bool = False,
    response_format: dict[str, object] | None = None,
) -> CallResult:
    request_options: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if response_format is not None:
        request_options["response_format"] = response_format

    if streaming:
        request_options.update(
            {"stream": True, "stream_options": {"include_usage": True}}
        )
        client = get_client()
        start = time.perf_counter()
        output_parts = []
        usage = None
        ttft = None
        stream_options = request_options.copy()

        def create_stream(timeout: float) -> Iterator[object]:
            return iter(
                client.chat.completions.create(
                    **stream_options,
                    timeout=timeout,
                )
            )

        for chunk in stream_with_retries(create_stream):
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.choices:
                text = chunk.choices[0].delta.content
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    output_parts.append(text)
        latency = time.perf_counter() - start
        content = "".join(output_parts)
        if not content:
            raise ValueError(f"OpenRouter returned no text for model {model}.")
        if usage is None:
            raise ValueError(f"OpenRouter returned no token usage for model {model}.")
        if ttft is None:
            raise ValueError(f"OpenRouter returned no first token for model {model}.")
    else:
        start = time.perf_counter()
        client = get_client()
        response = call_with_retries(
            lambda timeout: client.chat.completions.create(
                **request_options,
                timeout=timeout,
            )
        )
        latency = time.perf_counter() - start
        content = response.choices[0].message.content
        usage = response.usage
        ttft = None
        if content is None:
            raise ValueError(f"OpenRouter returned no text for model {model}.")
        if usage is None:
            raise ValueError(f"OpenRouter returned no token usage for model {model}.")

    return CallResult(
        output=content,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        latency_seconds=latency,
        ttft_seconds=ttft,
    )


def call_model(
    model: Model,
    prompt: str,
    temperature: float,
    streaming: bool = False,
    response_format: dict[str, object] | None = None,
) -> CallResult:
    if not 0 <= temperature <= 1:
        raise ValueError("Temperature must be between 0 and 1.")
    if model.provider not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported provider: {model.provider}")
    return _call_openrouter(
        model.name,
        prompt,
        temperature,
        streaming,
        response_format,
    )


def call_embeddings(
    texts: list[str],
    model: str = "openai/text-embedding-3-small",
    dimensions: int = 1536,
) -> EmbeddingResult:
    if not texts:
        return EmbeddingResult(vectors=[], input_tokens=0)
    if dimensions <= 0 or dimensions > 2000:
        raise ValueError("Embedding dimensions must be between 1 and 2000.")

    client = get_client()
    response = call_with_retries(
        lambda timeout: client.embeddings.create(
            model=model,
            input=texts,
            dimensions=dimensions,
            timeout=timeout,
        )
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    vectors = [list(item.embedding) for item in ordered]
    if len(vectors) != len(texts):
        raise ValueError("Embedding provider returned an unexpected vector count.")
    if any(len(vector) != dimensions for vector in vectors):
        raise ValueError("Embedding provider returned an unexpected dimension.")
    usage = getattr(response, "usage", None)
    if usage is None or not hasattr(usage, "prompt_tokens"):
        raise ValueError("Embedding provider returned no input token usage.")
    return EmbeddingResult(vectors=vectors, input_tokens=usage.prompt_tokens)
