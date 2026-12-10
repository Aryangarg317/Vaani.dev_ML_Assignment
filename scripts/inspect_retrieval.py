"""Inspect the local BM25 results without making any model API calls."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.papers import load_library
from relay.retrieval import SETTINGS, BM25Index, chunk_pages


def main() -> None:
    # Extracted PDFs contain symbols outside the Windows legacy console code page.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question or search query")
    parser.add_argument("--setting", choices=SETTINGS, default="balanced")
    args = parser.parse_args()

    pages = load_library(ROOT / "data" / "papers")
    setting = SETTINGS[args.setting]
    index = BM25Index(chunk_pages(pages, setting))
    results = index.search(args.query, top_k=setting.top_k)
    if not results:
        print("No matching passage found; treat this as unsupported, not as evidence of absence.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"[{rank}] score={result.score:.3f} | {result.citation}")
        print(result.chunk.text)
        print()


if __name__ == "__main__":
    main()
