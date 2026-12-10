"""Configuration loading without ever printing or logging secret values."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    request_timeout_seconds: float = 60.0


def load_settings(env_file: Path | None = None) -> Settings:
    """Load optional .env values, with existing process environment taking priority."""
    path = env_file or Path(".env")
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip("\"'")
            if key and not os.environ.get(key):
                os.environ[key] = value

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your key locally."
        )
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    return Settings(groq_api_key=api_key, groq_model=model, groq_base_url=base_url)
