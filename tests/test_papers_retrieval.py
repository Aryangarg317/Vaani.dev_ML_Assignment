"""Tests for page citations, chunk boundaries, and lexical retrieval."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.papers import PaperPage, load_library
from relay.retrieval import (
    BM25Index,
    PaperChunk,
    RetrievalSetting,
    chunk_pages,
)


class PaperLoadingTests(unittest.TestCase):
    def test_all_exact_paper_files_extract_page_cited_text(self) -> None:
        pages = load_library(ROOT / "data" / "papers")
        self.assertGreater(len(pages), 100)
        self.assertEqual(
            {(page.arxiv_id, page.version) for page in pages},
            {("1706.03762", 7), ("2410.00037", 1), ("2507.07955", 2)},
        )
        self.assertTrue(all(page.page_number >= 1 and page.text for page in pages))


class RetrievalTests(unittest.TestCase):
    def test_chunking_preserves_page_and_has_bounded_overlap(self) -> None:
        page = PaperPage(
            arxiv_id="x",
            version=1,
            title="Example",
            page_number=3,
            text="one two three four five six seven eight nine ten",
        )
        setting = RetrievalSetting("test", chunk_words=4, overlap_words=1, top_k=2)
        chunks = chunk_pages([page], setting)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "one two three four",
                "four five six seven",
                "seven eight nine ten",
            ],
        )
        self.assertTrue(all(chunk.page_number == 3 for chunk in chunks))
        self.assertIn(":p3:", chunks[0].chunk_id)

    def test_bm25_prefers_query_term_match_and_returns_citation(self) -> None:
        chunks = [
            PaperChunk(
                "a",
                "1706.03762",
                7,
                "Attention Is All You Need",
                3,
                "self attention parallel computation",
            ),
            PaperChunk("b", "2410.00037", 1, "Moshi", 4, "audio dialogue streaming speech"),
        ]
        result = BM25Index(chunks).search("attention computation", top_k=1)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].chunk.chunk_id, "a")
        self.assertIn("arXiv:1706.03762v7, p. 3", result[0].citation)

    def test_blank_query_has_no_results(self) -> None:
        chunks = [PaperChunk("a", "id", 1, "Example", 1, "some text")]
        self.assertEqual(BM25Index(chunks).search(" ... "), [])

    def test_cross_paper_query_reserves_a_passage_from_each_named_paper(self) -> None:
        chunks = [
            PaperChunk("transformer", "1706.03762", 7, "Attention Is All You Need", 1,
                       "Transformer attention architecture"),
            PaperChunk("moshi", "2410.00037", 1, "Moshi", 2,
                       "Moshi streaming audio dialogue"),
            PaperChunk("noise", "2507.07955", 2, "Dynamic Chunking", 3,
                       "unrelated sequence segmentation"),
        ]

        results = BM25Index(chunks).search("Compare Transformer and Moshi", top_k=2)

        self.assertEqual(
            {result.chunk.arxiv_id for result in results},
            {"1706.03762", "2410.00037"},
        )

    def test_named_papers_never_expand_results_past_top_k(self) -> None:
        chunks = [
            PaperChunk("transformer", "1706.03762", 7, "Attention Is All You Need", 1,
                       "Transformer uses a subword vocabulary"),
            PaperChunk("moshi", "2410.00037", 1, "Moshi", 2,
                       "Moshi uses a learned audio codec"),
            PaperChunk("dynamic1", "2507.07955", 2, "Dynamic Chunking", 3,
                       "H-Net processes raw bytes"),
            PaperChunk("dynamic2", "2507.07955", 2, "Dynamic Chunking", 4,
                       "Raw bytes form another matching passage"),
        ]
        query = (
            "Across Attention Is All You Need, Moshi, and Dynamic Chunking, "
            "which uses raw bytes, audio codec, and subword vocabulary?"
        )

        results = BM25Index(chunks).search(query, top_k=3)

        self.assertEqual(len(results), 3)
        self.assertEqual(
            {result.chunk.arxiv_id for result in results},
            {"1706.03762", "2410.00037", "2507.07955"},
        )

    def test_search_prefers_unique_pages_before_duplicate_chunks(self) -> None:
        chunks = [
            PaperChunk("a1", "1706.03762", 7, "Attention", 1, "attention parallel"),
            PaperChunk("a2", "1706.03762", 7, "Attention", 1, "attention computation"),
            PaperChunk("b1", "1706.03762", 2, "Attention", 2, "attention parallel computation"),
        ]

        results = BM25Index(chunks).search("attention parallel computation", top_k=2)

        self.assertEqual(len({result.chunk.page_number for result in results}), 2)


if __name__ == "__main__":
    unittest.main()
