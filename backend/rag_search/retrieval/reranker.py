"""Cohere reranking (through OpenRouter) for retrieval candidates."""

from dataclasses import dataclass
import time

import httpx

from rag_search.config import get_settings
from rag_search.ingestion.chunking import DocumentChunk


OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
DEFAULT_RERANK_PRICE_PER_QUERY_USD = 0.002


@dataclass(frozen=True)
class RerankResult:
    chunks: list[DocumentChunk]
    latency_seconds: float
    cost_usd: float
    model: str
    scores: list[float | None] | None = None


def rerank_chunks(
    query: str,
    candidates: list[DocumentChunk],
    top_n: int = 5,
    model: str | None = None,
) -> RerankResult:
    """Rerank candidate chunks with the Cohere Rerank API."""
    settings = get_settings()
    api_key = settings.openrouter_api_key
    if api_key is None or not api_key.get_secret_value().strip():
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Set it in the repository-root .env "
            "or the environment."
        )
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    rerank_model = model or settings.rerank_model
    if not candidates:
        return RerankResult([], 0.0, 0.0, rerank_model, [])

    started = time.perf_counter()
    payload = {
        "model": rerank_model,
        "query": query,
        "documents": [chunk.text for chunk in candidates],
        "top_n": min(top_n, len(candidates)),
    }
    last_error: Exception | None = None
    for retry_index in range(settings.max_retries + 1):
        try:
            response = httpx.post(
                OPENROUTER_RERANK_URL,
                headers={
                    "Authorization": f"Bearer {api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=settings.llm_timeout_seconds,
            )
            if response.status_code == 429 or 500 <= response.status_code <= 599:
                if retry_index >= settings.max_retries:
                    response.raise_for_status()
                time.sleep(min(30.0, 0.5 * (2**retry_index)))
                continue
            response.raise_for_status()
            break
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_error = exc
            if retry_index >= settings.max_retries:
                raise
            time.sleep(min(30.0, 0.5 * (2**retry_index)))
    else:
        if last_error is not None:
            raise last_error
        raise RuntimeError("Cohere rerank retry loop ended unexpectedly.")

    latency = time.perf_counter() - started
    data = response.json()
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("Cohere rerank returned an unexpected response.")

    reranked: list[DocumentChunk] = []
    scores: list[float | None] = []
    for row in raw_results:
        if not isinstance(row, dict):
            raise ValueError("Cohere rerank returned an invalid result.")
        index = row.get("index")
        if not isinstance(index, int) or not 0 <= index < len(candidates):
            raise ValueError("Cohere rerank returned an invalid document index.")
        reranked.append(candidates[index])
        score = row.get("relevance_score")
        scores.append(float(score) if isinstance(score, (int, float)) else None)

    return RerankResult(
        chunks=reranked[:top_n],
        latency_seconds=latency,
        cost_usd=DEFAULT_RERANK_PRICE_PER_QUERY_USD,
        model=rerank_model,
        scores=scores[:top_n],
    )
