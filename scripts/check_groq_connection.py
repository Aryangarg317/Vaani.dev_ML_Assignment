"""Check Groq access without printing credentials or response bodies."""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.assistant import RelayAssistant
from relay.config import load_settings
from relay.papers import load_library
from relay.provider import GroqProvider, ProviderError
from relay.retrieval import SETTINGS, BM25Index, chunk_pages


async def main(question_id: str | None) -> None:
    provider = GroqProvider(load_settings(ROOT / ".env"))
    prompt = "Reply with the word ready."
    if question_id:
        with (ROOT / "data" / "eval" / "questions.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            questions = {row["question_id"]: row["question"] for row in csv.DictReader(stream)}
        prompt = questions[question_id]
        page_library = load_library(ROOT / "data" / "papers")
        index = BM25Index(chunk_pages(page_library, SETTINGS["small"]))
        passages = index.search(prompt, top_k=SETTINGS["small"].top_k)
        messages = RelayAssistant._messages(prompt, passages)
    else:
        messages = [{"role": "user", "content": prompt}]
    try:
        async for _ in provider.stream_chat(messages):
            pass
    except ProviderError as error:
        status = error.status_code if error.status_code is not None else "transport"
        print(f"Groq check failed; status={status}; response details and key suppressed.")
        return
    print("Groq check succeeded; key suppressed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id")
    arguments = parser.parse_args()
    asyncio.run(main(arguments.question_id))
