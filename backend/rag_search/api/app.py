from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
import json
import logging
import time

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI, OpenAIError
from starlette.responses import StreamingResponse

from rag_search import store
from rag_search.api.generation import (
    ChatStreamingError,
    CitationFilter,
    build_grounded_chat_prompt,
    cited_ids,
    stream_chat,
)
from rag_search.api.schemas import (
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SourceSummary,
)
from rag_search.config import get_settings
from rag_search.ingestion.chunking import DocumentChunk
from rag_search.models import get_model
from rag_search.providers import get_client
from rag_search.request_context import RequestDeadlineExceeded, RequestDeadlineMiddleware
from rag_search.retrieval.pipeline import SearchOptions, SearchResult, search
from rag_search.retrieval.retriever import DocumentRetriever


Searcher = Callable[[psycopg.Connection, str, SearchOptions], SearchResult]

NO_RESULTS_MESSAGE = (
    "No matching documentation was found for this question. Try rephrasing "
    "it or removing the source filter."
)
logger = logging.getLogger(__name__)


def summarize_sources(chunks: list[DocumentChunk]) -> list[SourceSummary]:
    counts = Counter((chunk.source, chunk.version) for chunk in chunks)
    return [
        SourceSummary(source=source, version=version, chunks=count)
        for (source, version), count in sorted(counts.items())
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings().validate_api_requirements()
    store.initialize_database()
    chunks = store.load_document_chunks()
    # The BM25 index lives in memory and is rebuilt from PostgreSQL on start.
    app.state.retriever = DocumentRetriever.build(chunks)
    app.state.sources = summarize_sources(chunks)
    yield


app = FastAPI(title="Hybrid RAG Search", lifespan=lifespan)
app.add_middleware(RequestDeadlineMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://hybrid-rag-search-xi.vercel.app",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_searcher(request: Request) -> Searcher:
    retriever: DocumentRetriever = request.app.state.retriever

    def run(
        connection: psycopg.Connection,
        query: str,
        options: SearchOptions,
    ) -> SearchResult:
        return search(retriever, connection, query, options)

    return run


def enforce_global_daily_limit() -> None:
    try:
        allowed = store.reserve_daily_request()
    except (psycopg.Error, RuntimeError) as exc:
        logger.error("Global daily quota check failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Daily request limit is unavailable.",
        ) from exc
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Daily limit reached. Try again after midnight UTC.",
        )


def _sse_event(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    retriever: DocumentRetriever = request.app.state.retriever
    return HealthResponse(status="ok", chunks=len(retriever.chunks_by_id))


@app.get("/api/sources", response_model=list[SourceSummary])
def sources(request: Request) -> list[SourceSummary]:
    return request.app.state.sources


@app.post(
    "/api/search",
    response_model=SearchResponse,
    dependencies=[Depends(enforce_global_daily_limit)],
)
def search_documents(
    body: SearchRequest,
    connection: psycopg.Connection = Depends(store.get_connection),
    searcher: Searcher = Depends(get_searcher),
) -> SearchResponse:
    try:
        result = searcher(connection, body.query, body.search_options())
    except RequestDeadlineExceeded as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except OpenAIError as exc:
        raise HTTPException(
            status_code=502,
            detail="The embedding provider request failed.",
        ) from exc
    return SearchResponse.from_result(result)


@app.post(
    "/api/chat/stream",
    dependencies=[Depends(enforce_global_daily_limit)],
)
def chat_stream(
    body: SearchRequest,
    connection: psycopg.Connection = Depends(store.get_connection),
    client: OpenAI = Depends(get_client),
    searcher: Searcher = Depends(get_searcher),
) -> StreamingResponse:
    """Stream SSE events: retrieval, token*, citations, done (or error)."""

    def events() -> Iterator[str]:
        started = time.perf_counter()
        input_tokens: int | None = None
        output_tokens: int | None = None
        first_token_ms: float | None = None
        answer_parts: list[str] = []
        try:
            result = searcher(connection, body.query, body.search_options())
            yield _sse_event(
                "retrieval",
                SearchResponse.from_result(result).model_dump(),
            )
            hits_by_id = {hit.chunk.chunk_id: hit for hit in result.hits}

            if not result.hits:
                answer_parts.append(NO_RESULTS_MESSAGE)
                yield _sse_event("token", {"text": NO_RESULTS_MESSAGE})
            else:
                citation_filter = CitationFilter(set(hits_by_id))
                prompt = build_grounded_chat_prompt(body.query, result.chunks)
                for chunk in stream_chat(prompt, client):
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        input_tokens = usage.prompt_tokens
                        output_tokens = usage.completion_tokens
                    choices = getattr(chunk, "choices", ())
                    if choices:
                        text = choices[0].delta.content
                        if text:
                            filtered = citation_filter.feed(text)
                            if filtered:
                                if first_token_ms is None:
                                    first_token_ms = round(
                                        (time.perf_counter() - started) * 1000, 1
                                    )
                                answer_parts.append(filtered)
                                yield _sse_event("token", {"text": filtered})
                remaining = citation_filter.feed("", final=True)
                if remaining:
                    answer_parts.append(remaining)
                    yield _sse_event("token", {"text": remaining})
        except (
            ChatStreamingError,
            OpenAIError,
            RequestDeadlineExceeded,
            ValueError,
        ) as exc:
            yield _sse_event("error", {"message": str(exc)})
            return
        except psycopg.Error:
            yield _sse_event("error", {"message": "The database query failed."})
            return

        yield _sse_event(
            "citations",
            {
                "citations": [
                    {
                        "id": chunk_id,
                        "rank": hits_by_id[chunk_id].rank,
                        "source": hits_by_id[chunk_id].chunk.source,
                        "section": hits_by_id[chunk_id].chunk.section,
                    }
                    for chunk_id in cited_ids("".join(answer_parts))
                    if chunk_id in hits_by_id
                ]
            },
        )
        generation_cost = 0.0
        if input_tokens is not None and output_tokens is not None:
            try:
                model = get_model(get_settings().chat_model)
            except ValueError:
                model = None
            if model is not None:
                generation_cost = (
                    input_tokens * model.input_price_per_million
                    + output_tokens * model.output_price_per_million
                ) / 1_000_000
        yield _sse_event(
            "done",
            {
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
                "timings_ms": {
                    "first_token": first_token_ms,
                    "total": round((time.perf_counter() - started) * 1000, 1),
                },
                "cost_usd": result.cost_usd + generation_cost,
            },
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
