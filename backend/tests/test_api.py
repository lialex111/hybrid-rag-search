import json
from types import SimpleNamespace

import psycopg
import pytest
from openai import APIConnectionError
import httpx2

from rag_search import store
from rag_search.api import app as api_module
from rag_search.api.generation import CitationFilter
from rag_search.retrieval.filters import RetrievalFilters
from rag_search.retrieval.pipeline import SearchHit, SearchOptions, SearchResult
from tests.helpers import make_chunk


def _stream_chunk(text: str | None = None, usage=None):
    choices = (
        [SimpleNamespace(delta=SimpleNamespace(content=text))]
        if text is not None
        else []
    )
    return SimpleNamespace(choices=choices, usage=usage)


def _events(response_text: str) -> list[tuple[str, dict]]:
    parsed = []
    for event in response_text.strip().split("\n\n"):
        lines = event.splitlines()
        parsed.append(
            (
                lines[0].removeprefix("event: "),
                json.loads(lines[1].removeprefix("data: ")),
            )
        )
    return parsed


def _result(query: str, options: SearchOptions, chunks) -> SearchResult:
    return SearchResult(
        query=query,
        retrieval_query=f"rewritten {query}",
        options=options,
        hits=[
            SearchHit(
                chunk=chunk,
                rank=rank,
                retrieval_rank=rank + 1,
                retrieval_score=0.5,
                bm25_rank=rank,
                vector_rank=None,
                rerank_score=0.8,
            )
            for rank, chunk in enumerate(chunks, start=1)
        ],
        timings_ms={"retrieve": 3.0, "total": 4.0},
        cost_usd=0.002,
        warnings=[],
    )


def _use_searcher(chunks, calls=None):
    def searcher(connection, query, options):
        if calls is not None:
            calls.append((query, options))
        return _result(query, options, chunks)

    api_module.app.dependency_overrides[api_module.get_searcher] = lambda: searcher


def test_health_reports_loaded_chunk_count(client):
    assert client.get("/api/health").json() == {"status": "ok", "chunks": 2}


def test_sources_summarize_loaded_chunks(client):
    assert client.get("/api/sources").json() == [
        {"source": "postgresql", "version": "18", "chunks": 1},
        {"source": "python", "version": "3.15", "chunks": 1},
    ]


def test_search_returns_hits_with_provenance(client):
    calls = []
    chunk = make_chunk(3)
    _use_searcher([chunk], calls)

    response = client.post(
        "/api/search",
        json={"query": " sort a list ", "mode": "bm25", "rerank": False, "k": 3, "source": "python"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_query"] == "rewritten sort a list"
    assert body["mode"] == "bm25"
    assert body["hits"][0] == {
        "id": chunk.chunk_id,
        "rank": 1,
        "retrieval_rank": 2,
        "source": "python",
        "section": "Section 3",
        "version": "3.15",
        "path": "section-3.html",
        "text": "Document chunk 3",
        "retrieval_score": 0.5,
        "bm25_rank": 1,
        "vector_rank": None,
        "rerank_score": 0.8,
    }
    query, options = calls[0]
    assert query == "sort a list"
    assert options == SearchOptions(
        mode="bm25",
        rerank=False,
        rewrite=True,
        k=3,
        filters=RetrievalFilters(source="python", section=None, version=None),
    )


def test_search_maps_embedding_failure_to_bad_gateway(client):
    def searcher(connection, query, options):
        raise APIConnectionError(request=httpx2.Request("POST", "https://example.test"))

    api_module.app.dependency_overrides[api_module.get_searcher] = lambda: searcher

    response = client.post("/api/search", json={"query": "x"})

    assert response.status_code == 502


@pytest.mark.parametrize("path", ["/api/search", "/api/chat/stream"])
def test_post_routes_reject_requests_after_global_daily_limit(client, monkeypatch, path):
    monkeypatch.setattr(store, "reserve_daily_request", lambda: False)

    response = client.post(path, json={"query": "x"})

    assert response.status_code == 429
    assert response.json() == {
        "detail": "Daily limit reached. Try again after midnight UTC."
    }


def test_post_routes_fail_closed_when_global_daily_limit_is_unavailable(
    client,
    monkeypatch,
):
    def unavailable():
        raise psycopg.OperationalError("database unavailable")

    monkeypatch.setattr(store, "reserve_daily_request", unavailable)

    response = client.post("/api/search", json={"query": "x"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Daily request limit is unavailable."}


@pytest.mark.parametrize(
    "payload",
    [{"query": "   "}, {"query": "x", "mode": "fuzzy"}, {"query": "x", "k": 11}, {"query": "x", "extra": 1}],
)
def test_search_rejects_invalid_requests(client, payload):
    assert client.post("/api/search", json=payload).status_code == 422


def test_chat_stream_emits_retrieval_tokens_citations_and_done(client, fake_llm_client):
    retrieved = make_chunk(0, source="postgresql", version="18", section="Indexes > B-tree")
    _use_searcher([retrieved])
    hallucinated_id = "f" * 24

    def answer_stream(**kwargs):
        assert kwargs["stream"] is True
        return iter(
            [
                _stream_chunk("A B-tree is used ["),
                _stream_chunk(f"{retrieved.chunk_id.upper()}];"),
                _stream_chunk(" unsupported ["),
                _stream_chunk(f"{hallucinated_id}]"),
                _stream_chunk(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100)),
            ]
        )

    fake_llm_client.responses.append(answer_stream)

    response = client.post("/api/chat/stream", json={"query": "What index?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    names = [name for name, _ in events]
    assert names == ["retrieval", "token", "token", "token", "citations", "done"]

    retrieval = events[0][1]
    assert retrieval["retrieval_query"] == "rewritten What index?"
    assert retrieval["hits"][0]["id"] == retrieved.chunk_id

    assert [data["text"] for name, data in events if name == "token"] == [
        "A B-tree is used ",
        f"[{retrieved.chunk_id}];",
        " unsupported ",
    ]
    assert events[4][1] == {
        "citations": [
            {"id": retrieved.chunk_id, "rank": 1, "source": "postgresql", "section": "Indexes > B-tree"}
        ]
    }
    done = events[5][1]
    assert done["usage"] == {"input_tokens": 1000, "output_tokens": 100}
    assert done["timings_ms"]["first_token"] is not None
    # Search cost plus gpt-4o-mini generation cost.
    assert done["cost_usd"] == pytest.approx(0.002 + (1000 * 0.15 + 100 * 0.60) / 1_000_000)

    prompt = fake_llm_client.calls[0]["messages"][0]["content"]
    assert f"ID: {retrieved.chunk_id}" in prompt
    assert "Source: postgresql 18" in prompt
    assert retrieved.text in prompt


def test_chat_stream_without_hits_skips_the_model(client, fake_llm_client):
    _use_searcher([])

    events = _events(client.post("/api/chat/stream", json={"query": "nothing"}).text)

    assert [name for name, _ in events] == ["retrieval", "token", "citations", "done"]
    assert events[1][1]["text"] == api_module.NO_RESULTS_MESSAGE
    assert fake_llm_client.calls == []


def test_chat_stream_reports_search_errors_as_sse(client):
    def searcher(connection, query, options):
        raise ValueError("Embedding provider returned an unexpected vector count.")

    api_module.app.dependency_overrides[api_module.get_searcher] = lambda: searcher

    events = _events(client.post("/api/chat/stream", json={"query": "x"}).text)

    assert events == [
        ("error", {"message": "Embedding provider returned an unexpected vector count."})
    ]


def test_chat_stream_reports_error_after_tokens(client, fake_llm_client):
    _use_searcher([make_chunk(0)])

    def broken_stream(**_kwargs):
        yield _stream_chunk("Partial")
        raise APIConnectionError(request=httpx2.Request("POST", "https://example.test"))

    fake_llm_client.responses.append(broken_stream)

    events = _events(client.post("/api/chat/stream", json={"query": "x"}).text)

    assert [name for name, _ in events] == ["retrieval", "token", "error"]
    assert events[1][1] == {"text": "Partial"}


def test_cors_allows_vite_dev_origin(client):
    response = client.options(
        "/api/chat/stream",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_allows_production_frontend_origin(client):
    response = client.options(
        "/api/chat/stream",
        headers={
            "Origin": "https://hybrid-rag-search-xi.vercel.app",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert (
        response.headers["access-control-allow-origin"]
        == "https://hybrid-rag-search-xi.vercel.app"
    )


def test_citation_filter_holds_split_ids_and_drops_unknown_ones():
    known = "a" * 24
    citation_filter = CitationFilter({known})

    assert citation_filter.feed("See [aaaa") == "See "
    assert citation_filter.feed("aaaaaaaaaaaaaaaaaaaa] and [") == f"[{known}] and "
    assert citation_filter.feed("b" * 24 + "] [note]") == " [note]"
    assert citation_filter.feed("[abc", final=True) == "[abc"
