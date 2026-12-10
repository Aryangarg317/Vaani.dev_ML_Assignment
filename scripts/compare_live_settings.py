"""Compare selected draft questions with focused and balanced live retrieval."""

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
from relay.provider import GroqProvider
from relay.results import ResultLogger
from relay.retrieval import SETTINGS


async def compare(question_ids: list[str], interval_seconds: float, scenario_prefix: str) -> None:
    with (ROOT / "data" / "eval" / "draft_questions_for_review.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        questions = {row["question_id"]: row for row in csv.DictReader(source)}
    missing = [question_id for question_id in question_ids if question_id not in questions]
    if missing:
        raise ValueError(f"Unknown draft question IDs: {', '.join(missing)}")

    settings = load_settings(ROOT / ".env")
    pages = load_library(ROOT / "data" / "papers")
    provider = GroqProvider(settings)
    logger = ResultLogger(ROOT / "results" / "results.csv")
    runs = [
        (question_id, setting_name)
        for question_id in question_ids
        for setting_name in ("focused", "balanced")
    ]

    for index, (question_id, setting_name) in enumerate(runs):
        assistant = RelayAssistant(pages, SETTINGS[setting_name], provider, logger)
        result = await assistant.answer(
            questions[question_id]["question"],
            scenario=f"{scenario_prefix}_{question_id}_{setting_name}",
            source="real",
        )
        print(
            f"{question_id}/{setting_name}: status={result.status}, "
            f"retries={result.retries}, "
            f"tokens={result.tokens_in}/{result.tokens_out}, "
            f"citation_check={result.citation_check or 'passed'}"
        )
        if index + 1 < len(runs):
            await asyncio.sleep(interval_seconds)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-ids", nargs="+", default=["D08", "D10"])
    parser.add_argument("--interval-seconds", type=float, default=25.0)
    parser.add_argument("--scenario-prefix", default="setting_compare")
    args = parser.parse_args()
    asyncio.run(compare(args.question_ids, args.interval_seconds, args.scenario_prefix))


if __name__ == "__main__":
    main()
