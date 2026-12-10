"""Run assistant-written draft questions slowly through the real answer pipeline."""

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


async def run_questions(input_path: Path, interval_seconds: float) -> None:
    settings = load_settings(ROOT / ".env")
    with input_path.open(newline="", encoding="utf-8") as source:
        questions = list(csv.DictReader(source))
    pages = load_library(ROOT / "data" / "papers")
    assistant = RelayAssistant(
        pages,
        SETTINGS["small"],
        GroqProvider(settings),
        ResultLogger(ROOT / "results" / "results.csv"),
    )

    for index, question in enumerate(questions):
        result = await assistant.answer(
            question["question"],
            scenario=f"draft_eval_{question['question_id']}_small",
            source="real",
        )
        print(
            f"{question['question_id']}: status={result.status}, retries={result.retries}, "
            f"tokens={result.tokens_in}/{result.tokens_out}, citation_check="
            f"{result.citation_check or 'passed'}"
        )
        if index + 1 < len(questions):
            await asyncio.sleep(interval_seconds)


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "eval" / "draft_questions_for_review.csv",
    )
    parser.add_argument("--interval-seconds", type=float, default=25.0)
    args = parser.parse_args()
    asyncio.run(run_questions(args.input, args.interval_seconds))


if __name__ == "__main__":
    main()
