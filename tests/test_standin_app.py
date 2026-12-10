"""In-process integration checks for the OpenAI-compatible stand-in."""

import asyncio
import sys
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.config import Settings
from relay.provider import GroqProvider
from relay.standin import StandInConfig, create_app


class StandInAppTests(unittest.TestCase):
    def test_streaming_completion_has_sse_deltas_and_usage(self) -> None:
        app = create_app(
            StandInConfig(
                response_text="small stand-in answer",
                base_latency_ms=0,
                chunk_delay_ms=0,
                rpm=30,
                rpd=100,
                tpm=1000,
                tpd=10000,
            )
        )
        response = asyncio.run(
            self._post(app, {"stream": True, "messages": [{"role": "user", "content": "hello"}]})
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn('"content": "small "', response.text)
        self.assertIn('"prompt_tokens":', response.text)
        self.assertIn("data: [DONE]", response.text)

    def test_exhausted_daily_budget_returns_429_and_retry_after(self) -> None:
        app = create_app(StandInConfig(rpd=1, initial_requests_today=1))
        response = asyncio.run(
            self._post(app, {"stream": True, "messages": [{"role": "user", "content": "hello"}]})
        )

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["error"]["scope"], "daily")
        self.assertGreaterEqual(int(response.headers["retry-after"]), 1)

    def test_metrics_endpoint_reports_request_counters(self) -> None:
        app = create_app(StandInConfig())
        response = asyncio.run(self._get(app, "/metrics"))

        self.assertEqual(response.status_code, 200)
        self.assertIn("requests", response.json())

    def test_groq_stream_client_parses_standin_deltas_and_usage(self) -> None:
        app = create_app(
            StandInConfig(
                response_text="provider adapter works",
                base_latency_ms=0,
                chunk_delay_ms=0,
            )
        )
        provider = GroqProvider(
            Settings("not-a-real-secret", groq_base_url="http://test/v1"),
            transport=httpx.ASGITransport(app=app),
        )

        async def collect():
            events = []
            async for event in provider.stream_chat([{"role": "user", "content": "test question"}]):
                events.append(event)
            return events

        events = asyncio.run(collect())
        self.assertIn("provider adapter works", "".join(event.text for event in events))
        self.assertTrue(any(event.tokens_in is not None for event in events))
        self.assertTrue(any(event.tokens_out is not None for event in events))

    @staticmethod
    async def _post(app, body: dict) -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/v1/chat/completions", json=body)

    @staticmethod
    async def _get(app, path: str) -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)


if __name__ == "__main__":
    unittest.main()
