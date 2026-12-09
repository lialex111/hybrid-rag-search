from dataclasses import replace
from typing import cast
from types import SimpleNamespace

import pytest
import psycopg

from rag_search.retrieval import retriever as retriever_module
from rag_search.ingestion.chunking import DocumentChunk
from rag_search.retrieval.retriever import (
    CANDIDATE_K,
    DEFAULT_RESULT_K,
    DocumentRetriever,
    RRF_K,
    RetrievalMode,
)
from rag_search.retrieval.filters import RetrievalFilters


def _chunks(count: int) -> list[DocumentChunk]:
    return [
        DocumentChunk(
            text=f"Document chunk {index}",
            source="python",
            section=f"Section {index}",
            version="3.15",
            path=f"section-{index}.html",
            chunk_index=0,
        )
        for index in range(count)
    ]


def _connection() -> psycopg.Connection:
    return cast(psycopg.Connection, object())


def test_hybrid_retrieval_fuses_top_50_results_with_rrf(monkeypatch):
    chunks = _chunks(100)
    retriever = DocumentRetriever.build(chunks)
    bm25_hits = [
        (chunk.chunk_id, float(100 - rank))
        for rank, chunk in enumerate(chunks[:CANDIDATE_K])
    ]
    vector_hits = [
        {"id": chunk.chunk_id}
        for chunk in [*chunks[50:52], chunks[0], chunks[1], *chunks[52:98]]
    ]
    bm25_calls = []
    embedding_calls = []
    vector_calls = []
    monkeypatch.setattr(
        retriever.bm25,
        "retrieve",
        lambda query, k: bm25_calls.append((query, k)) or bm25_hits,
    )
    monkeypatch.setattr(
        retriever_module,
        "call_embeddings",
        lambda texts, dimensions: embedding_calls.append((texts, dimensions))
        or SimpleNamespace(vectors=[[0.1] * dimensions]),
    )
    monkeypatch.setattr(
        retriever_module.store,
        "search_similar_chunks",
        lambda connection, vector, limit: vector_calls.append(
            (connection, vector, limit)
        )
        or vector_hits,
    )
    connection = _connection()

    results = retriever.retrieve(
        connection,
        "sample query",
        mode="hybrid",
        k=DEFAULT_RESULT_K,
    )

    expected_ids = [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
        chunks[50].chunk_id,
        chunks[51].chunk_id,
        chunks[2].chunk_id,
    ]
    assert [chunk.chunk_id for chunk in results] == expected_ids
    assert bm25_calls == [("sample query", CANDIDATE_K)]
    assert embedding_calls == [(["sample query"], 1536)]
    assert vector_calls == [(connection, [0.1] * 1536, CANDIDATE_K)]
    assert RRF_K == 60


def test_bm25_mode_skips_vector_search(monkeypatch):
    chunks = _chunks(2)
    retriever = DocumentRetriever.build(chunks)
    bm25_calls = []
    monkeypatch.setattr(
        retriever.bm25,
        "retrieve",
        lambda query, k: bm25_calls.append((query, k))
        or [(chunks[1].chunk_id, 0.5)],
    )
    monkeypatch.setattr(
        retriever_module,
        "call_embeddings",
        lambda *args, **kwargs: pytest.fail(
            f"BM25 mode must not embed the query: {args!r} {kwargs!r}"
        ),
    )

    results = retriever.retrieve(_connection(), "sample query", mode="bm25")

    assert results == [chunks[1]]
    assert bm25_calls == [("sample query", CANDIDATE_K)]


def test_vector_mode_skips_bm25(monkeypatch):
    chunks = _chunks(2)
    retriever = DocumentRetriever.build(chunks)
    embedding_calls = []
    vector_calls = []
    monkeypatch.setattr(
        retriever.bm25,
        "retrieve",
        lambda *args, **kwargs: pytest.fail(
            f"Vector mode must not query BM25: {args!r} {kwargs!r}"
        ),
    )
    monkeypatch.setattr(
        retriever_module,
        "call_embeddings",
        lambda texts, dimensions: embedding_calls.append((texts, dimensions))
        or SimpleNamespace(vectors=[[0.1] * dimensions]),
    )
    monkeypatch.setattr(
        retriever_module.store,
        "search_similar_chunks",
        lambda connection, vector, limit: vector_calls.append(
            (connection, vector, limit)
        )
        or [{"id": chunks[1].chunk_id}],
    )

    connection = _connection()
    results = retriever.retrieve(connection, "sample query", mode="vector")

    assert results == [chunks[1]]
    assert embedding_calls == [(["sample query"], 1536)]
    assert vector_calls == [(connection, [0.1] * 1536, CANDIDATE_K)]


def test_retrieve_with_embedding_reuses_supplied_vector(monkeypatch):
    chunks = _chunks(2)
    retriever = DocumentRetriever.build(chunks)
    embedding = [0.1] * 1536
    monkeypatch.setattr(
        retriever_module,
        "call_embeddings",
        lambda *args, **kwargs: pytest.fail(
            f"Supplied embeddings should be reused: {args!r} {kwargs!r}"
        ),
    )

    def search(_connection, vector, limit):
        assert _connection is not None
        assert vector == embedding
        assert limit == CANDIDATE_K
        return [{"id": chunks[0].chunk_id}]

    monkeypatch.setattr(retriever_module.store, "search_similar_chunks", search)

    results = retriever.retrieve_with_embedding(
        _connection(),
        "sample query",
        mode="vector",
        query_embedding=embedding,
    )

    assert results == [chunks[0]]


def test_filtered_bm25_overfetches_before_dropping_nonmatches(monkeypatch):
    chunks = _chunks(100)
    chunks = [
        replace(chunk, source="postgresql") if index >= 40 else chunk
        for index, chunk in enumerate(chunks)
    ]
    retriever = DocumentRetriever.build(chunks)
    ranked = [(chunk.chunk_id, float(100 - index)) for index, chunk in enumerate(chunks)]
    calls = []
    monkeypatch.setattr(
        retriever.bm25,
        "retrieve",
        lambda query, k: calls.append((query, k)) or ranked[:k],
    )
    filters = RetrievalFilters(source="postgresql", section=None, version=None)

    results = retriever.retrieve(
        _connection(),
        "sample query",
        mode="bm25",
        filters=filters,
    )

    assert calls == [("sample query", CANDIDATE_K), ("sample query", 100)]
    assert len(results) == DEFAULT_RESULT_K
    assert all(chunk.source == "postgresql" for chunk in results)


def test_vector_retrieval_passes_metadata_filters_to_store(monkeypatch):
    chunks = _chunks(2)
    retriever = DocumentRetriever.build(chunks)
    filters = RetrievalFilters(source="python", section="Section 1", version="3.15")
    calls = []
    monkeypatch.setattr(
        retriever_module,
        "call_embeddings",
        lambda texts, dimensions: SimpleNamespace(vectors=[[0.1] * dimensions]),
    )
    monkeypatch.setattr(
        retriever_module.store,
        "search_similar_chunks",
        lambda connection, vector, limit, filters: calls.append(filters)
        or [{"id": chunks[1].chunk_id}],
    )

    results = retriever.retrieve(
        _connection(),
        "sample query",
        mode="vector",
        filters=filters,
    )

    assert results == [chunks[1]]
    assert calls == [filters]


@pytest.mark.parametrize("mode", ["invalid", ""])
def test_retrieve_rejects_unknown_mode(mode):
    retriever = DocumentRetriever.build(_chunks(1))

    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        retriever.retrieve(
            _connection(),
            "sample query",
            mode=cast(RetrievalMode, mode),
        )
