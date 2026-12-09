"""BM25, vector, and reciprocal-rank-fusion document retrieval."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import psycopg

from rag_search import store
from rag_search.ingestion.chunking import DocumentChunk
from rag_search.ingestion.embeddings import EMBEDDING_DIMENSIONS
from rag_search.providers import call_embeddings
from rag_search.retrieval.bm25 import BM25Retriever
from rag_search.retrieval.filters import RetrievalFilters


RetrievalMode = Literal["bm25", "vector", "hybrid"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("bm25", "vector", "hybrid")

CANDIDATE_K = 50
RRF_K = 60
DEFAULT_RESULT_K = 5


@dataclass(frozen=True)
class RankedChunk:
    """A retrieved chunk plus where it ranked in each underlying search.

    ``score`` is the BM25 score, cosine similarity, or fused RRF score,
    depending on the retrieval mode.
    """

    chunk: DocumentChunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass
class DocumentRetriever:
    bm25: BM25Retriever
    chunks_by_id: dict[str, DocumentChunk]

    @classmethod
    def build(cls, chunks: list[DocumentChunk]) -> "DocumentRetriever":
        return cls(
            bm25=BM25Retriever.build(chunks),
            chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        )

    def retrieve(
        self,
        connection: psycopg.Connection,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int = DEFAULT_RESULT_K,
        filters: RetrievalFilters | None = None,
    ) -> list[DocumentChunk]:
        return [
            ranked.chunk
            for ranked in self.retrieve_ranked(
                connection,
                query,
                mode,
                k,
                filters=filters,
            )
        ]

    def retrieve_with_embedding(
        self,
        connection: psycopg.Connection,
        query: str,
        mode: RetrievalMode,
        query_embedding: list[float],
        k: int = DEFAULT_RESULT_K,
        filters: RetrievalFilters | None = None,
    ) -> list[DocumentChunk]:
        return [
            ranked.chunk
            for ranked in self.retrieve_ranked(
                connection,
                query,
                mode,
                k,
                query_embedding=query_embedding,
                filters=filters,
            )
        ]

    def retrieve_ranked(
        self,
        connection: psycopg.Connection,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int = DEFAULT_RESULT_K,
        query_embedding: list[float] | None = None,
        filters: RetrievalFilters | None = None,
    ) -> list[RankedChunk]:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if k <= 0:
            raise ValueError("k must be positive.")

        bm25_results = (
            self._retrieve_bm25(query, filters)
            if mode in {"bm25", "hybrid"}
            else []
        )
        vector_results: list[dict[str, object]] = []
        if mode in {"vector", "hybrid"}:
            if query_embedding is None:
                embedding = call_embeddings(
                    [query],
                    dimensions=EMBEDDING_DIMENSIONS,
                )
                if len(embedding.vectors) != 1:
                    raise ValueError(
                        "Embedding provider returned an unexpected vector count."
                    )
                query_embedding = embedding.vectors[0]
            elif len(query_embedding) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Query embedding must have {EMBEDDING_DIMENSIONS} dimensions."
                )
            if filters is not None and filters.is_active:
                vector_results = store.search_similar_chunks(
                    connection,
                    query_embedding,
                    limit=CANDIDATE_K,
                    filters=filters,
                )
            else:
                vector_results = store.search_similar_chunks(
                    connection,
                    query_embedding,
                    limit=CANDIDATE_K,
                )

        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        for rank, (chunk_id, score) in enumerate(bm25_results, start=1):
            bm25_ranks.setdefault(chunk_id, rank)
            bm25_scores.setdefault(chunk_id, score)
        vector_ranks: dict[str, int] = {}
        vector_scores: dict[str, float] = {}
        for rank, result in enumerate(vector_results, start=1):
            chunk_id = self._vector_id(result)
            vector_ranks.setdefault(chunk_id, rank)
            similarity = result.get("similarity")
            vector_scores.setdefault(
                chunk_id,
                float(similarity) if isinstance(similarity, (int, float)) else 0.0,
            )

        if mode == "bm25":
            ranked_ids = list(bm25_ranks)
            scores = bm25_scores
        elif mode == "vector":
            ranked_ids = list(vector_ranks)
            scores = vector_scores
        else:
            fused_scores: dict[str, float] = defaultdict(float)
            for chunk_id, rank in bm25_ranks.items():
                fused_scores[chunk_id] += 1 / (RRF_K + rank)
            for chunk_id, rank in vector_ranks.items():
                fused_scores[chunk_id] += 1 / (RRF_K + rank)
            ranked_ids = sorted(
                fused_scores,
                key=fused_scores.__getitem__,
                reverse=True,
            )
            scores = fused_scores

        results: list[RankedChunk] = []
        for chunk_id in ranked_ids[:k]:
            chunk = self.chunks_by_id.get(chunk_id)
            if chunk is None:
                raise RuntimeError(f"Retriever returned unknown chunk ID: {chunk_id}")
            results.append(
                RankedChunk(
                    chunk=chunk,
                    score=scores[chunk_id],
                    bm25_rank=bm25_ranks.get(chunk_id),
                    vector_rank=vector_ranks.get(chunk_id),
                )
            )
        return results

    def _retrieve_bm25(
        self,
        query: str,
        filters: RetrievalFilters | None,
    ) -> list[tuple[str, float]]:
        if filters is None or not filters.is_active:
            return self.bm25.retrieve(query, k=CANDIDATE_K)

        # BM25 cannot filter inside the index, so over-fetch until enough
        # matching candidates survive (or the whole corpus has been scanned).
        total = len(self.bm25.chunk_ids)
        fetch_k = min(CANDIDATE_K, total)
        while True:
            results = [
                (chunk_id, score)
                for chunk_id, score in self.bm25.retrieve(query, k=fetch_k)
                if self._matches_filters(self.chunks_by_id[chunk_id], filters)
            ]
            if len(results) >= CANDIDATE_K or fetch_k >= total:
                return results[:CANDIDATE_K]
            fetch_k = min(total, fetch_k * 2)

    @staticmethod
    def _matches_filters(
        chunk: DocumentChunk,
        filters: RetrievalFilters,
    ) -> bool:
        return (
            (filters.source is None or chunk.source == filters.source)
            and (filters.section is None or chunk.section == filters.section)
            and (filters.version is None or chunk.version == filters.version)
        )

    @staticmethod
    def _vector_id(result: dict[str, object]) -> str:
        chunk_id = result.get("id")
        if not isinstance(chunk_id, str):
            raise RuntimeError("Vector search returned a result without a chunk ID.")
        return chunk_id
