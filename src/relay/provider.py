"""Groq's OpenAI-compatible streaming chat-completion client."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .config import Settings


@dataclass(frozen=True, slots=True)
class ChatStreamEvent:
    text: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GroqProvider:
    def __init__(self, settings: Settings, *, transport: Any = None):
        self.settings = settings
        self.transport = transport

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[ChatStreamEvent]:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "httpx is required for Groq calls; install the project dependencies."
            ) from exc

        url = f"{self.settings.groq_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.groq_model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": 512,
            "reasoning_effort": "low",
            "citation_options": "disabled",
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        try:
            async with (
                httpx.AsyncClient(
                    timeout=self.settings.request_timeout_seconds,
                    transport=self.transport,
                ) as client,
                client.stream("POST", url, headers=headers, json=payload) as response,
            ):
                if response.status_code >= 400:
                    error_text = (await response.aread()).decode("utf-8", "replace")
                    raise ProviderError(
                        f"Groq returned HTTP {response.status_code}: {error_text[:500]}",
                        status_code=response.status_code,
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    usage = event.get("usage") or {}
                    tokens_in = usage.get("prompt_tokens")
                    tokens_out = usage.get("completion_tokens")
                    choices = event.get("choices") or []
                    delta = ""
                    if choices:
                        delta_value = (choices[0].get("delta") or {}).get("content")
                        if isinstance(delta_value, str):
                            delta = delta_value
                    if delta or tokens_in is not None or tokens_out is not None:
                        yield ChatStreamEvent(
                            text=delta,
                            tokens_in=tokens_in,
                            tokens_out=tokens_out,
                        )
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError("Groq request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Groq transport error: {type(exc).__name__}") from exc
