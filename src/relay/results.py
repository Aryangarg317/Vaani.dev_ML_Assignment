"""Thread-safe append-only writer for the assignment's raw per-request CSV."""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path
from typing import Any

RESULT_FIELDS = [
    "request_id",
    "scenario",
    "source",
    "start_time",
    "first_token_ms",
    "total_ms",
    "status",
    "retries",
    "tokens_in",
    "tokens_out",
    "retrieval_setting",
    "answer_grade",
]


class ResultLogger:
    def __init__(self, output_path: Path):
        self.output_path = output_path
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        missing = set(RESULT_FIELDS) - set(row)
        extra = set(row) - set(RESULT_FIELDS)
        if missing or extra:
            raise ValueError(
                f"Invalid result row; missing={sorted(missing)}, extra={sorted(extra)}"
            )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            needs_header = not self.output_path.exists() or self.output_path.stat().st_size == 0
            with self.output_path.open("a", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=RESULT_FIELDS)
                if needs_header:
                    writer.writeheader()
                writer.writerow(row)

    def append_answer(
        self,
        *,
        request_id: str,
        query: str,
        answer: str,
        citations: list[str],
        citation_check: str,
        attempts: list[str] | None = None,
    ) -> None:
        """Keep answer text for manual grading; statistics still come from results.csv."""
        trace_path = self.output_path.with_name("answers.jsonl")
        record = {
            "request_id": request_id,
            "query": query,
            "answer": answer,
            "citations": citations,
            "citation_check": citation_check,
            "attempts": attempts or [],
        }
        with self._lock:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
