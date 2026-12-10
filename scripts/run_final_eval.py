"""Run the official question set once under each live retrieval setting."""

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

DEFAULT_DELAYS = {"small": 12, "focused": 15, "balanced": 20, "broad": 60}


async def run(delay_scale: float) -> None:
    with (ROOT / "data" / "eval" / "questions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        questions = list(csv.DictReader(stream))
    results_path = ROOT / "results" / "results.csv"
    if results_path.exists():
        with results_path.open(newline="", encoding="utf-8-sig") as stream:
            existing = list(csv.DictReader(stream))
    else:
        existing = []
    completed = {row["scenario"] for row in existing if row["status"] == "ok"}

    settings = load_settings(ROOT / ".env")
    pages = load_library(ROOT / "data" / "papers")
    provider = GroqProvider(settings)
    logger = ResultLogger(results_path)

    setting_items = list(SETTINGS.items())
    for setting_index, (setting_name, setting) in enumerate(setting_items):
        delay = DEFAULT_DELAYS[setting_name] * delay_scale
        for question_index, question in enumerate(questions):
            scenario = f"final_eval_{question['question_id']}_{setting_name}"
            if scenario in completed:
                print(f"SKIP {scenario}: already present in results.csv", flush=True)
                continue
            assistant = RelayAssistant(pages, setting, provider, logger)
            result = await assistant.answer(
                question["question"], scenario=scenario, source="real"
            )
            print(
                f"{scenario}: status={result.status}; retries={result.retries}; "
                f"tokens={result.tokens_in}/{result.tokens_out}; "
                f"TTFT/total logged in results.csv",
                flush=True,
            )
            if result.status != "ok":
                print(
                    f"Stopping after provider status {result.status}; inspect this single row before resuming.",
                    flush=True,
                )
                return
            remaining = not (
                setting_index == len(setting_items) - 1
                and question_index == len(questions) - 1
            )
            if remaining and delay:
                await asyncio.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--delay-scale",
        type=float,
        default=1.0,
        help="Multiply conservative per-setting request spacing (default: 1.0).",
    )
    args = parser.parse_args()
    if args.delay_scale <= 0:
        parser.error("--delay-scale must be positive")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(run(args.delay_scale))


if __name__ == "__main__":
    main()
