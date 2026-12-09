from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_search.retrieval.filters import FilterValue, RetrievalFilters
from rag_search.retrieval.pipeline import (
    MAX_RESULT_K,
    SearchHit,
    SearchOptions,
    SearchResult,
)
from rag_search.retrieval.retriever import DEFAULT_RESULT_K, RetrievalMode


class SearchRequest(BaseModel):
    """Used by both /api/search and /api/chat/stream."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_000)
    mode: RetrievalMode = "hybrid"
    rerank: bool = True
    rewrite: bool = True
    k: int = Field(default=DEFAULT_RESULT_K, ge=1, le=MAX_RESULT_K)
    source: FilterValue | None = None
    section: FilterValue | None = None
    version: FilterValue | None = None

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank.")
        return value

    def search_options(self) -> SearchOptions:
        filters = RetrievalFilters(
            source=self.source,
            section=self.section,
            version=self.version,
        )
        return SearchOptions(
            mode=self.mode,
            rerank=self.rerank,
            rewrite=self.rewrite,
            k=self.k,
            filters=filters if filters.is_active else None,
        )


class HitModel(BaseModel):
    id: str
    rank: int
    retrieval_rank: int
    source: str
    section: str
    version: str
    path: str
    text: str
    retrieval_score: float
    bm25_rank: int | None
    vector_rank: int | None
    rerank_score: float | None

    @classmethod
    def from_hit(cls, hit: SearchHit) -> "HitModel":
        chunk = hit.chunk
        return cls(
            id=chunk.chunk_id,
            rank=hit.rank,
            retrieval_rank=hit.retrieval_rank,
            source=chunk.source,
            section=chunk.section,
            version=chunk.version,
            path=chunk.path,
            text=chunk.text,
            retrieval_score=hit.retrieval_score,
            bm25_rank=hit.bm25_rank,
            vector_rank=hit.vector_rank,
            rerank_score=hit.rerank_score,
        )


class SearchResponse(BaseModel):
    query: str
    retrieval_query: str
    mode: RetrievalMode
    rerank: bool
    rewrite: bool
    hits: list[HitModel]
    timings_ms: dict[str, float]
    cost_usd: float
    warnings: list[str]

    @classmethod
    def from_result(cls, result: SearchResult) -> "SearchResponse":
        return cls(
            query=result.query,
            retrieval_query=result.retrieval_query,
            mode=result.options.mode,
            rerank=result.options.rerank,
            rewrite=result.options.rewrite,
            hits=[HitModel.from_hit(hit) for hit in result.hits],
            timings_ms=result.timings_ms,
            cost_usd=result.cost_usd,
            warnings=result.warnings,
        )


class SourceSummary(BaseModel):
    source: str
    version: str
    chunks: int


class HealthResponse(BaseModel):
    status: str
    chunks: int
