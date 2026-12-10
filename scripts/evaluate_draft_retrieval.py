"""Check draft-question citation coverage against all configured local settings."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.papers import load_library
from relay.retrieval import SETTINGS, BM25Index, chunk_pages

GOLD_CITATION_RE = re.compile(r"arXiv:(\d+\.\d+)v(\d+);\s*p\.\s*(\d+)")


def parse_gold_citations(value: str) -> set[tuple[str, int, int]]:
    return {
        (arxiv_id, int(version), int(page))
        for arxiv_id, version, page in GOLD_CITATION_RE.findall(value)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "eval" / "draft_questions_for_review.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "draft_question_retrieval.csv",
    )
    args = parser.parse_args()

    with args.input.open(newline="", encoding="utf-8") as source:
        questions = list(csv.DictReader(source))
    pages = load_library(ROOT / "data" / "papers")
    rows: list[dict[str, str]] = []

    for setting in SETTINGS.values():
        index = BM25Index(chunk_pages(pages, setting))
        for question in questions:
            results = index.search(question["question"], top_k=setting.top_k)
            retrieved = {
                (result.chunk.arxiv_id, result.chunk.version, result.chunk.page_number)
                for result in results
            }
            expected = question["expected_disposition"]
            gold = parse_gold_citations(question["gold_citations"])
            found = gold & retrieved
            gold_papers = {(arxiv_id, version) for arxiv_id, version, _ in gold}
            found_papers = {(arxiv_id, version) for arxiv_id, version, _ in retrieved} & gold_papers

            if expected == "refuse":
                outcome = "no_passage" if not results else "candidate_found; refusal_still_required"
            elif not results:
                outcome = "no_passage_for_answerable_question"
            elif found == gold:
                outcome = "all_gold_pages_found"
            elif found:
                outcome = "partial_gold_pages_found"
            else:
                outcome = "gold_pages_missed"

            rows.append(
                {
                    "question_id": question["question_id"],
                    "scenario_type": question["scenario_type"],
                    "expected_disposition": expected,
                    "setting": setting.name,
                    "retrieved_count": str(len(results)),
                    "gold_citations_required": str(len(gold)),
                    "gold_citations_found": str(len(found)),
                    "gold_papers_required": str(len(gold_papers)),
                    "gold_papers_found": str(len(found_papers)),
                    "outcome": outcome,
                    "top_citations": " | ".join(result.citation for result in results),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for setting in SETTINGS:
        setting_rows = [row for row in rows if row["setting"] == setting]
        answerable = [row for row in setting_rows if row["expected_disposition"] == "answer"]
        all_found = sum(row["outcome"] == "all_gold_pages_found" for row in answerable)
        papers_found = sum(
            row["gold_papers_found"] == row["gold_papers_required"] for row in answerable
        )
        false_candidates = sum(
            row["outcome"] == "candidate_found; refusal_still_required"
            for row in setting_rows
            if row["expected_disposition"] == "refuse"
        )
        print(
            f"{setting}: all expected pages found for {all_found}/{len(answerable)} answerable; "
            f"all expected papers represented for {papers_found}/{len(answerable)}; "
            f"unanswerable questions with lexical candidates {false_candidates}/4"
        )
    print(f"Wrote {len(rows)} checks to {args.output}")


if __name__ == "__main__":
    main()
