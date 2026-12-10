"""Ask the paper assistant using the locally configured Groq key."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.assistant import RelayAssistant
from relay.config import load_settings
from relay.papers import load_library
from relay.provider import GroqProvider
from relay.results import ResultLogger
from relay.retrieval import SETTINGS


async def run(query: str, setting_name: str, scenario: str, source: str) -> None:
    settings = load_settings(ROOT / ".env")
    pages = load_library(ROOT / "data" / "papers")
    assistant = RelayAssistant(
        pages,
        SETTINGS[setting_name],
        GroqProvider(settings),
        ResultLogger(ROOT / "results" / "results.csv"),
    )
    result = await assistant.answer(query, scenario=scenario, source=source)
    print(result.answer)
    print(f"\nstatus={result.status}, retries={result.retries}, request_id={result.request_id}")
    if result.citation_check:
        print(f"citation_check={result.citation_check}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--setting", choices=SETTINGS, default="focused")
    parser.add_argument("--scenario", default="single_request")
    parser.add_argument("--source", choices=["real", "stand-in"], default="real")
    args = parser.parse_args()
    asyncio.run(run(args.query, args.setting, args.scenario, args.source))


if __name__ == "__main__":
    main()
