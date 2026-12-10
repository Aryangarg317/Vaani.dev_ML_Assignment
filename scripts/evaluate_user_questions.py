"""Run offline retrieval checks against the official authored evaluation CSV."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.papers import load_library
from relay.retrieval import SETTINGS, BM25Index, chunk_pages


def split_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


def gold_set(row: dict[str, str]) -> set[tuple[str, int, int]]:
    paper_ids = split_list(row["gold_paper_id"])
    versions = split_list(row["gold_version"])
    pages = split_list(row["gold_pages"])
    if not paper_ids and not versions and not pages:
        return set()
    if not (len(paper_ids) == len(versions) == len(pages)):
        raise ValueError(f"Mismatched gold paper/version/page lists for {row['question_id']}")
    return {(paper, int(version), int(page)) for paper, version, page in zip(paper_ids, versions, pages, strict=True)}


def main() -> None:
    input_path = ROOT / "data" / "eval" / "questions.csv"
    output_path = ROOT / "results" / "user_question_retrieval.csv"
    with input_path.open(newline="", encoding="utf-8") as stream:
        questions = list(csv.DictReader(stream))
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
            expected = gold_set(question)
            found = expected & retrieved
            expected_papers = {(paper, version) for paper, version, _ in expected}
            found_papers = {(paper, version) for paper, version, _ in retrieved} & expected_papers
            rows.append(
                {
                    "question_id": question["question_id"],
                    "expected_disposition": question["expected_disposition"],
                    "setting": setting.name,
                    "gold_pages_required": str(len(expected)),
                    "gold_pages_found": str(len(found)),
                    "gold_papers_required": str(len(expected_papers)),
                    "gold_papers_found": str(len(found_papers)),
                    "lexical_candidates": str(bool(results)).lower(),
                    "top_citations": " | ".join(result.citation for result in results),
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for setting in SETTINGS:
        setting_rows = [row for row in rows if row["setting"] == setting]
        answerable = [row for row in setting_rows if row["expected_disposition"] == "answer"]
        found = sum(row["gold_pages_found"] == row["gold_pages_required"] for row in answerable)
        papers = sum(row["gold_papers_found"] == row["gold_papers_required"] for row in answerable)
        refused_candidates = sum(
            row["lexical_candidates"] == "true"
            for row in setting_rows
            if row["expected_disposition"] == "refuse"
        )
        print(
            f"{setting}: all gold pages {found}/{len(answerable)}; "
            f"expected papers represented {papers}/{len(answerable)}; "
            f"refusal items with lexical candidates {refused_candidates}/4"
        )
    print(f"Wrote {len(rows)} checks to {output_path}")


if __name__ == "__main__":
    main()
