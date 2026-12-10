"""Configurable streaming OpenAI-compatible stand-in for load testing.

Default timing/failure values are placeholders, not calibrated observations. Set them
from the real Groq probe before using stand-in results in the report.
"""

import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class StandInConfig:
    rpm: int = 30
    rpd: int = 1_000
    tpm: int = 8_000
    tpd: int = 200_000
    concurrency: int = 8
    base_latency_ms: int = 350
    load_delay_ms: int = 75
    chunk_delay_ms: int = 20
    failure_probability: float = 0.0
    slow_success_probability: float = 0.0
    slow_success_multiplier: float = 3.0
    seed: int = 17
    response_text: str = "Stand-in response generated for load testing."
    initial_requests_today: int = 0
    initial_tokens_today: int = 0


class LimitHit(Exception):
    def __init__(self, scope: str, retry_after: int):
        self.scope = scope
        self.retry_after = retry_after


class StandInLimiter:
    """Deterministic fixed-window approximation of provider quotas."""

    def __init__(self, config: StandInConfig):
        self.config = config
        self.minute = int(time.time() // 60)
        self.minute_requests = 0
        self.minute_tokens = 0
        self.day = datetime.now(UTC).date()
        self.day_requests = config.initial_requests_today
        self.day_tokens = config.initial_tokens_today

    def admit(self, estimated_tokens: int) -> None:
        now = datetime.now(UTC)
        minute = int(now.timestamp() // 60)
        if minute != self.minute:
            self.minute = minute
            self.minute_requests = 0
            self.minute_tokens = 0
        if now.date() != self.day:
            self.day = now.date()
            self.day_requests = 0
            self.day_tokens = 0
        minute_retry = max(1, int((self.minute + 1) * 60 - now.timestamp()))
        day_retry = max(
            1,
            int(
                (
                    datetime.combine(self.day + timedelta(days=1), datetime.min.time(), UTC) - now
                ).total_seconds()
            ),
        )
        if (
            self.day_requests >= self.config.rpd
            or self.day_tokens + estimated_tokens > self.config.tpd
        ):
            raise LimitHit("daily", day_retry)
        if (
            self.minute_requests >= self.config.rpm
            or self.minute_tokens + estimated_tokens > self.config.tpm
        ):
            raise LimitHit("minute", minute_retry)
        self.minute_requests += 1
        self.day_requests += 1
        self.minute_tokens += estimated_tokens
        self.day_tokens += estimated_tokens


def create_app(config: StandInConfig | None = None):
    """Build the Starlette app lazily so core tests need no web dependencies."""
    try:
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to run the stand-in service.") from exc

    cfg = config or StandInConfig()
    limiter = StandInLimiter(cfg)
    semaphore = __import__("asyncio").Semaphore(cfg.concurrency)
    rng = random.Random(cfg.seed)
    metrics = {"requests": 0, "in_flight": 0, "peak_queue": 0, "queue": 0}
    app = Starlette(debug=False)

    async def health(request: Request):
        return JSONResponse({"status": "ok", "calibrated": False})

    async def get_metrics(request: Request):
        return JSONResponse(dict(metrics))

    async def chat_completions(request: Request):
        body = await request.json()
        if not body.get("stream", False):
            return JSONResponse(status_code=400, content={"error": "stream=true is required"})

        metrics["requests"] += 1
        prompt = " ".join(str(message.get("content", "")) for message in body.get("messages", []))
        estimated_input = max(1, len(prompt.split()))
        estimated_output = max(1, len(cfg.response_text.split()))
        try:
            limiter.admit(estimated_input + estimated_output)
        except LimitHit as exc:
            remaining_requests = max(0, cfg.rpd - limiter.day_requests)
            remaining_tokens = max(0, cfg.tpm - limiter.minute_tokens)
            return JSONResponse(
                status_code=429,
                content={"error": {"type": "rate_limit_exceeded", "scope": exc.scope}},
                headers={
                    "Retry-After": str(exc.retry_after),
                    "x-ratelimit-limit-requests": str(cfg.rpd),
                    "x-ratelimit-remaining-requests": str(remaining_requests),
                    "x-ratelimit-limit-tokens": str(cfg.tpm),
                    "x-ratelimit-remaining-tokens": str(remaining_tokens),
                },
            )

        if rng.random() < cfg.failure_probability:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "injected_failure"}},
                headers={"Retry-After": "1"},
            )

        async def stream() -> AsyncIterator[str]:
            import asyncio

            metrics["queue"] += 1
            metrics["peak_queue"] = max(metrics["peak_queue"], metrics["queue"])
            acquired = False
            try:
                await semaphore.acquire()
                acquired = True
                metrics["queue"] -= 1
                metrics["in_flight"] += 1
                active = metrics["in_flight"]
                latency = cfg.base_latency_ms
                latency += max(0, active - 1) * cfg.load_delay_ms
                if rng.random() < cfg.slow_success_probability:
                    latency = int(latency * cfg.slow_success_multiplier)
                await asyncio.sleep(max(0, latency) / 1000)
                response_id = f"chatcmpl-{uuid4().hex}"
                for word in cfg.response_text.split(" "):
                    yield _sse_delta(response_id, word + " ")
                    await asyncio.sleep(max(0, cfg.chunk_delay_ms) / 1000)
                yield _sse_delta(response_id, "", finish_reason="stop")
                yield _sse_usage(estimated_input, estimated_output)
                yield "data: [DONE]\n\n"
            finally:
                if acquired:
                    metrics["in_flight"] -= 1
                    semaphore.release()
                else:
                    metrics["queue"] -= 1

        return StreamingResponse(stream(), media_type="text/event-stream")

    app.router.routes.extend(
        [
            Route("/health", health, methods=["GET"]),
            Route("/metrics", get_metrics, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )
    return app


def _sse_delta(response_id: str, text: str, *, finish_reason: str | None = None) -> str:
    import json

    event = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"content": text} if text else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(event)}\n\n"


def _sse_usage(tokens_in: int, tokens_out: int) -> str:
    import json

    event = {
        "choices": [],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    }
    return f"data: {json.dumps(event)}\n\n"
