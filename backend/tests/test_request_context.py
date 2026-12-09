import asyncio
import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

from rag_search import request_context
from rag_search.config import Settings
from rag_search.request_context import RequestDeadlineMiddleware, request_state


def _app(monkeypatch, timeout: float = 0.05) -> FastAPI:
    monkeypatch.setattr(
        request_context,
        "get_settings",
        lambda: Settings(_env_file=None, request_timeout_seconds=timeout),
    )
    app = FastAPI()
    app.add_middleware(RequestDeadlineMiddleware)
    return app


def test_request_deadline_returns_gateway_timeout(monkeypatch):
    app = _app(monkeypatch)

    @app.get("/slow")
    async def slow():
        await asyncio.sleep(1)

    response = TestClient(app).get("/slow")

    assert response.status_code == 504
    assert response.json() == {"detail": "Request deadline exceeded."}


def test_request_deadline_emits_sse_error_after_stream_starts(monkeypatch):
    app = _app(monkeypatch)

    @app.get("/stream")
    async def stream():
        async def events():
            yield "event: token\ndata: {\"text\":\"hi\"}\n\n"
            await asyncio.sleep(1)

        return StreamingResponse(events(), media_type="text/event-stream")

    response = TestClient(app).get("/stream")

    assert response.status_code == 200
    assert response.text.endswith(
        'event: error\ndata: {"message":"Request deadline exceeded."}\n\n'
    )


def test_request_logs_one_json_record_with_usage_and_cost(monkeypatch, caplog):
    app = _app(monkeypatch, timeout=5)

    @app.get("/work")
    def work():
        state = request_state.get()
        state.record_generation("openai/gpt-4o-mini", 1_000_000, 0)
        state.record_cost(0.002)
        return {"ok": True}

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        response = TestClient(app).get("/work")

    assert response.headers["x-request-id"]
    records = [json.loads(record.message) for record in caplog.records]
    assert len(records) == 1
    assert records[0]["route"] == "/work"
    assert records[0]["status"] == 200
    assert records[0]["input_tokens"] == 1_000_000
    assert records[0]["cost_usd"] == 0.152
