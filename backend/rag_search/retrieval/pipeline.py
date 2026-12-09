"""The search pipeline: query -> (rewrite) -> retrieve -> (rerank) -> top-k.

Query rewriting and reranking are on by default. If either optional stage
fails, the pipeline falls back (original query / retrieval order) and reports
a warning instead of failing the whole request. Filters inferred by the
rewriter are deliberately *not* applied: in evaluation they lowered recall.
Only filters the caller passes explicitly are used.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import time

import httpx
import psycopg
from openai import OpenAIError

from rag_search.config import get_settings
from rag_search.ingestion.chunking import DocumentChunk
from rag_search.ingestion.embeddings import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    EMBEDDING_PRICE_PER_MILLION_TOKENS,
)
from rag_search.models import Model, get_model
from rag_search.providers import EmbeddingResult, call_embeddings
from rag_search.request_context import request_state
from rag_search.retrieval.filters import RetrievalFilters
from rag_search.retrieval.query_rewriter import QueryRewriteResult, rewrite_query
from rag_search.retrieval.reranker import RerankResult, rerank_chunks
from rag_search.retrieval.retriever import (
    CANDIDATE_K,
    DEFAULT_RESULT_K,
    RETRIEVAL_MODES,
    DocumentRetriever,
    RetrievalMode,
)


logger = logging.getLogger(__name__)

MAX_RESULT_K = 10

Embedder = Callable[[str], EmbeddingResult]
Rewriter = Callable[[str, Model], QueryRewriteResult]
Reranker = Callable[..., RerankResult]


@dataclass(frozen=True)
class SearchOptions:
    mode: RetrievalMode = "hybrid"
    rerank: bool = True
    rewrite: bool = True
    k: int = DEFAULT_RESULT_K
    filters: RetrievalFilters | None = None

    def __post_init__(self) -> None:
        if self.mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")
        if not 1 <= self.k <= MAX_RESULT_K:
            raise ValueError(f"k must be between 1 and {MAX_RESULT_K}.")


@dataclass(frozen=True)
class SearchHit:
    chunk: DocumentChunk
    rank: int
    retrieval_rank: int
    retrieval_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class SearchResult:
    query: str
    retrieval_query: str
    options: SearchOptions
    hits: list[SearchHit]
    timings_ms: dict[str, float]
    cost_usd: float
    warnings: list[str] = field(default_factory=list)

    @property
    def chunks(self) -> list[DocumentChunk]:
        return [hit.chunk for hit in self.hits]


def embed_query(text: str) -> EmbeddingResult:
    return call_embeddings(
        [text],
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
    )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def search(
    retriever: DocumentRetriever,
    connection: psycopg.Connection,
    query: str,
    options: SearchOptions | None = None,
    *,
    rewrite_model: Model | None = None,
    rewriter: Rewriter = rewrite_query,
    reranker: Reranker = rerank_chunks,
    embedder: Embedder = embed_query,
) -> SearchResult:
    options = options or SearchOptions()
    query = query.strip()
    if not query:
        raise ValueError("Query must not be blank.")

    started = time.perf_counter()
    timings_ms: dict[str, float] = {}
    warnings: list[str] = []
    # Rewrite cost is recorded on the request state by the rewriter itself;
    # embedding and rerank costs are recorded here.
    rewrite_cost = 0.0
    other_cost = 0.0

    retrieval_query = query
    if options.rewrite:
        stage_started = time.perf_counter()
        model = rewrite_model or get_model(get_settings().rewrite_model)
        try:
            rewritten = rewriter(query, model)
        except (OpenAIError, ValueError) as exc:
            logger.warning("Query rewriting failed: %s", type(exc).__name__)
            warnings.append(
                "Query rewriting failed, so the original query was used."
            )
        else:
            retrieval_query = rewritten.query
            rewrite_cost = rewritten.cost_usd
        timings_ms["rewrite"] = _elapsed_ms(stage_started)

    query_embedding: list[float] | None = None
    if options.mode in {"vector", "hybrid"}:
        stage_started = time.perf_counter()
        embedding = embedder(retrieval_query)
        if len(embedding.vectors) != 1:
            raise ValueError("Embedding provider returned an unexpected vector count.")
        query_embedding = embedding.vectors[0]
        other_cost += (
            embedding.input_tokens * EMBEDDING_PRICE_PER_MILLION_TOKENS / 1_000_000
        )
        timings_ms["embed"] = _elapsed_ms(stage_started)

    stage_started = time.perf_counter()
    candidates = retriever.retrieve_ranked(
        connection,
        retrieval_query,
        options.mode,
        k=CANDIDATE_K if options.rerank else options.k,
        query_embedding=query_embedding,
        filters=options.filters,
    )
    timings_ms["retrieve"] = _elapsed_ms(stage_started)

    hits = [
        SearchHit(
            chunk=candidate.chunk,
            rank=rank,
            retrieval_rank=rank,
            retrieval_score=candidate.score,
            bm25_rank=candidate.bm25_rank,
            vector_rank=candidate.vector_rank,
        )
        for rank, candidate in enumerate(candidates[: options.k], start=1)
    ]

    if options.rerank and candidates:
        stage_started = time.perf_counter()
        try:
            reranked = reranker(
                retrieval_query,
                [candidate.chunk for candidate in candidates],
                top_n=options.k,
            )
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Reranking failed: %s", type(exc).__name__)
            warnings.append("Reranking failed, so results are in retrieval order.")
        else:
            other_cost += reranked.cost_usd
            positions = {
                candidate.chunk.chunk_id: (rank, candidate)
                for rank, candidate in enumerate(candidates, start=1)
            }
            scores = reranked.scores or []
            hits = []
            for rank, chunk in enumerate(reranked.chunks[: options.k], start=1):
                retrieval_rank, candidate = positions[chunk.chunk_id]
                hits.append(
                    SearchHit(
                        chunk=chunk,
                        rank=rank,
                        retrieval_rank=retrieval_rank,
                        retrieval_score=candidate.score,
                        bm25_rank=candidate.bm25_rank,
                        vector_rank=candidate.vector_rank,
                        rerank_score=scores[rank - 1] if rank <= len(scores) else None,
                    )
                )
        timings_ms["rerank"] = _elapsed_ms(stage_started)

    timings_ms["total"] = _elapsed_ms(started)
    state = request_state.get()
    if state is not None:
        state.record_cost(other_cost)

    return SearchResult(
        query=query,
        retrieval_query=retrieval_query,
        options=options,
        hits=hits,
        timings_ms=timings_ms,
        cost_usd=rewrite_cost + other_cost,
        warnings=warnings,
    )
