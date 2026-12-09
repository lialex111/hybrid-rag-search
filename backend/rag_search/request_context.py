"""Per-request deadline, usage accounting, and one structured log line."""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
import json
import logging
import time
from uuid import uuid4

from starlette.responses import JSONResponse

from rag_search.config import get_settings
from rag_search.models import get_model


logger = logging.getLogger("uvicorn.error")


@dataclass
class RequestState:
    deadline: float
    request_id: str
    model: str | None
    route: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    ttft_seconds: float | None = None
    cost_usd: float | None = 0.0
    status: int = 500
    retry_count: int = 0

    def record_generation(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        ttft_seconds: float | None = None,
    ) -> None:
        self.model = model
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if self.ttft_seconds is None and ttft_seconds is not None:
            self.ttft_seconds = ttft_seconds
        try:
            model_details = get_model(model)
        except ValueError:
            self.cost_usd = None
            return
        if self.cost_usd is not None:
            self.cost_usd += (
                input_tokens * model_details.input_price_per_million
                + output_tokens * model_details.output_price_per_million
            ) / 1_000_000

    def record_cost(self, cost_usd: float) -> None:
        if self.cost_usd is not None:
            self.cost_usd += cost_usd


request_state: ContextVar[RequestState | None] = ContextVar(
    "request_state",
    default=None,
)


class RequestDeadlineExceeded(TimeoutError):
    pass


class RequestDeadlineMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        settings = get_settings()
        timeout = settings.request_timeout_seconds
        started_at = time.monotonic()
        state = RequestState(
            deadline=started_at + timeout,
            request_id=str(uuid4()),
            model=settings.chat_model,
            route=scope.get("path", ""),
        )
        state_token = request_state.set(state)
        response_started = False
        is_event_stream = False

        async def send_with_tracking(message):
            nonlocal response_started, is_event_stream
            if message["type"] == "http.response.start":
                response_started = True
                state.status = message["status"]
                headers = dict(message.get("headers", ()))
                is_event_stream = headers.get(b"content-type", b"").startswith(
                    b"text/event-stream"
                )
                response_headers = list(message.get("headers", ()))
                response_headers.append(
                    (b"x-request-id", state.request_id.encode("ascii"))
                )
                message["headers"] = response_headers
            await send(message)

        timeout_context = asyncio.timeout(timeout)
        try:
            try:
                async with timeout_context:
                    await self.app(scope, receive, send_with_tracking)
            except TimeoutError:
                if not timeout_context.expired():
                    raise
                if not response_started:
                    response = JSONResponse(
                        status_code=504,
                        content={"detail": "Request deadline exceeded."},
                    )
                    state.status = 504
                    await response(scope, receive, send)
                elif is_event_stream:
                    await send(
                        {
                            "type": "http.response.body",
                            "body": (
                                b'event: error\ndata: '
                                b'{"message":"Request deadline exceeded."}\n\n'
                            ),
                            "more_body": False,
                        }
                    )
        finally:
            route = scope.get("route")
            state.route = getattr(route, "path", state.route)
            logger.info(
                json.dumps(
                    {
                        "request_id": state.request_id,
                        "route": state.route,
                        "model": state.model,
                        "input_tokens": state.input_tokens,
                        "output_tokens": state.output_tokens,
                        "latency_seconds": round(time.monotonic() - started_at, 6),
                        "ttft_seconds": (
                            round(state.ttft_seconds, 6)
                            if state.ttft_seconds is not None
                            else None
                        ),
                        "cost_usd": (
                            round(state.cost_usd, 10)
                            if state.cost_usd is not None
                            else None
                        ),
                        "status": state.status,
                        "retry_count": state.retry_count,
                    },
                    separators=(",", ":"),
                )
            )
            request_state.reset(state_token)
