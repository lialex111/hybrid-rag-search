from types import SimpleNamespace

import httpx

from rag_search.retrieval import reranker
from rag_search.ingestion.chunking import DocumentChunk


def _chunk(index: int) -> DocumentChunk:
    return DocumentChunk(
        text=f"Candidate {index}",
        source="python",
        section=f"Section {index}",
        version="3.15",
        path=f"section-{index}.html",
        chunk_index=0,
    )


def test_rerank_chunks_orders_candidates_by_cohere_index(monkeypatch):
    chunks = [_chunk(0), _chunk(1), _chunk(2)]

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        reranker,
        "DEFAULT_RERANK_PRICE_PER_QUERY_USD",
        0.001,
    )

    def fake_post(url, *, headers, json, timeout):
        assert url == reranker.OPENROUTER_RERANK_URL
        assert headers["Authorization"] == "Bearer test-key"
        assert json["documents"] == ["Candidate 0", "Candidate 1", "Candidate 2"]
        assert json["top_n"] == 2
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "results": [
                    {"index": 2, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.4},
                ]
            },
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(reranker.httpx, "post", fake_post)

    result = reranker.rerank_chunks("PostgreSQL query", chunks, top_n=2)

    assert result.chunks == [chunks[2], chunks[0]]
    assert result.latency_seconds >= 0
    assert result.cost_usd == 0.001
    assert result.model == "cohere/rerank-v3.5"
