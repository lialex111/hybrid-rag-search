from typing import cast

import httpx
import psycopg
import pytest

from rag_search.models import get_model
from rag_search.providers import EmbeddingResult
from rag_search.retrieval import pipeline
from rag_search.retrieval.filters import RetrievalFilters
from rag_search.retrieval.query_rewriter import QueryRewriteResult
from rag_search.retrieval.reranker import RerankResult
from rag_search.retrieval.retriever import CANDIDATE_K, RankedChunk
from rag_search.retrieval.pipeline import SearchOptions, search
from tests.helpers import make_chunk


CONNECTION = cast(psycopg.Connection, object())
MODEL = get_model("openai/gpt-4o-mini")


class FakeRetriever:
    def __init__(self, ranked: list[RankedChunk]):
        self.ranked = ranked
        self.calls = []

    def retrieve_ranked(self, connection, query, mode, k, query_embedding, filters):
        self.calls.append(
            {"query": query, "mode": mode, "k": k, "embedding": query_embedding, "filters": filters}
        )
        return self.ranked[:k]


def _ranked(count: int) -> list[RankedChunk]:
    return [
        RankedChunk(chunk=make_chunk(index), score=1 / (index + 1), bm25_rank=index + 1, vector_rank=None)
        for index in range(count)
    ]


def _embedder(calls: list[str] | None = None):
    def embed(text: str) -> EmbeddingResult:
        if calls is not None:
            calls.append(text)
        return EmbeddingResult(vectors=[[0.1] * 1536], input_tokens=10)

    return embed


def _rewriter(query: str, model):
    return QueryRewriteResult(
        query=f"rewritten {query}",
        input_tokens=5,
        output_tokens=3,
        latency_seconds=0.01,
        cost_usd=0.0001,
        filters=RetrievalFilters(source="python", section=None, version=None),
    )


def _reverse_reranker(query, candidates, top_n):
    chunks = list(reversed(candidates))[:top_n]
    return RerankResult(
        chunks=chunks,
        latency_seconds=0.01,
        cost_usd=0.002,
        model="cohere/rerank-v3.5",
        scores=[0.9 - index * 0.1 for index in range(len(chunks))],
    )


def test_default_pipeline_rewrites_retrieves_candidates_and_reranks():
    retriever = FakeRetriever(_ranked(8))
    embedded: list[str] = []

    result = search(
        retriever,
        CONNECTION,
        "  how do I sort a list?  ",
        rewrite_model=MODEL,
        rewriter=_rewriter,
        reranker=_reverse_reranker,
        embedder=_embedder(embedded),
    )

    assert result.query == "how do I sort a list?"
    assert result.retrieval_query == "rewritten how do I sort a list?"
    assert embedded == ["rewritten how do I sort a list?"]
    assert retriever.calls[0]["k"] == CANDIDATE_K
    assert retriever.calls[0]["query"] == "rewritten how do I sort a list?"
    # Filters inferred by the rewriter are not applied.
    assert retriever.calls[0]["filters"] is None
    assert [hit.chunk.chunk_id for hit in result.hits] == [
        make_chunk(index).chunk_id for index in (7, 6, 5, 4, 3)
    ]
    first = result.hits[0]
    assert (first.rank, first.retrieval_rank, first.bm25_rank) == (1, 8, 8)
    assert first.rerank_score == pytest.approx(0.9)
    assert result.cost_usd == pytest.approx(0.0001 + 0.002 + 10 * 0.02 / 1_000_000)
    assert set(result.timings_ms) == {"rewrite", "embed", "retrieve", "rerank", "total"}
    assert result.warnings == []


def test_bm25_without_options_skips_embedding_rewrite_and_rerank():
    retriever = FakeRetriever(_ranked(8))

    result = search(
        retriever,
        CONNECTION,
        "sort",
        SearchOptions(mode="bm25", rerank=False, rewrite=False, k=3),
        rewriter=lambda *_: pytest.fail("rewriter must not run"),
        reranker=lambda *_args, **_kwargs: pytest.fail("reranker must not run"),
        embedder=lambda _text: pytest.fail("BM25 must not embed"),
    )

    assert retriever.calls[0]["k"] == 3
    assert retriever.calls[0]["embedding"] is None
    assert [hit.rank for hit in result.hits] == [1, 2, 3]
    assert all(hit.rerank_score is None for hit in result.hits)
    assert set(result.timings_ms) == {"retrieve", "total"}


def test_explicit_filters_are_passed_to_retrieval():
    retriever = FakeRetriever(_ranked(2))
    filters = RetrievalFilters(source="postgresql", section=None, version="18")

    search(
        retriever,
        CONNECTION,
        "index types",
        SearchOptions(rerank=False, rewrite=False, filters=filters),
        embedder=_embedder(),
    )

    assert retriever.calls[0]["filters"] == filters


def test_failed_rewrite_falls_back_to_original_query():
    retriever = FakeRetriever(_ranked(2))

    def failing_rewriter(query, model):
        raise ValueError("bad structured output")

    result = search(
        retriever,
        CONNECTION,
        "original",
        SearchOptions(rerank=False),
        rewrite_model=MODEL,
        rewriter=failing_rewriter,
        embedder=_embedder(),
    )

    assert result.retrieval_query == "original"
    assert retriever.calls[0]["query"] == "original"
    assert result.warnings == ["Query rewriting failed, so the original query was used."]


def test_failed_rerank_keeps_retrieval_order():
    retriever = FakeRetriever(_ranked(8))

    def failing_reranker(query, candidates, top_n):
        raise httpx.ConnectError("offline")

    result = search(
        retriever,
        CONNECTION,
        "query",
        SearchOptions(rewrite=False),
        reranker=failing_reranker,
        embedder=_embedder(),
    )

    assert [hit.retrieval_rank for hit in result.hits] == [1, 2, 3, 4, 5]
    assert result.warnings == ["Reranking failed, so results are in retrieval order."]


def test_rerank_is_skipped_when_nothing_was_retrieved():
    result = search(
        FakeRetriever([]),
        CONNECTION,
        "query",
        SearchOptions(rewrite=False),
        reranker=lambda *_args, **_kwargs: pytest.fail("nothing to rerank"),
        embedder=_embedder(),
    )

    assert result.hits == []
    assert "rerank" not in result.timings_ms


@pytest.mark.parametrize("k", [0, pipeline.MAX_RESULT_K + 1])
def test_search_options_validate_k(k):
    with pytest.raises(ValueError, match="k must be between"):
        SearchOptions(k=k)


def test_blank_query_is_rejected():
    with pytest.raises(ValueError, match="blank"):
        search(FakeRetriever([]), CONNECTION, "   ")
