"""Offline tests for the answer branch, citations, retries, and raw logging."""

import asyncio
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.assistant import RelayAssistant
from relay.papers import PaperPage
from relay.provider import ChatStreamEvent
from relay.results import ResultLogger
from relay.retrieval import RetrievalSetting


class FakeProvider:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.calls = 0

    async def stream_chat(self, messages: list[dict[str, str]]):
        text = self.answers[self.calls]
        self.calls += 1
        yield ChatStreamEvent(text=text, tokens_in=25, tokens_out=9)


class AssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = PaperPage(
            arxiv_id="1706.03762",
            version=7,
            title="Attention Is All You Need",
            page_number=3,
            text=(
                "multi head attention uses scaled dot product attention "
                "and allows the model to jointly attend to information "
                "from different representation subspaces " * 8
            ),
        )
        self.setting = RetrievalSetting("test", chunk_words=80, overlap_words=10, top_k=2)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.result_path = Path(self.temp_dir.name) / "results.csv"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _assistant(self, provider: FakeProvider, *, min_score: float = 0) -> RelayAssistant:
        return RelayAssistant(
            [self.page], self.setting, provider, ResultLogger(self.result_path), min_score=min_score
        )

    def test_retrieval_miss_refuses_without_calling_model(self) -> None:
        provider = FakeProvider([])
        assistant = self._assistant(provider)

        result = asyncio.run(assistant.answer("How do quasar telescopes work?"))

        self.assertEqual(result.status, "ok")
        self.assertIn("cannot answer", result.answer)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(len(self._rows()), 1)

    def test_valid_answer_cites_source_and_logs_usage(self) -> None:
        provider = FakeProvider(
            ["Multi-head attention uses several projections [P1706.03762:p3]."]
        )
        assistant = self._assistant(provider)

        result = asyncio.run(assistant.answer("How does multi head attention work?"))

        self.assertEqual(result.status, "ok")
        self.assertIn(
            "[P1706.03762:p3] Attention Is All You Need (arXiv:1706.03762v7, p. 3)",
            result.answer,
        )
        row = self._rows()[0]
        self.assertEqual(row["tokens_in"], "25")
        self.assertEqual(row["tokens_out"], "9")
        self.assertEqual(row["answer_grade"], "")
        trace = (Path(self.temp_dir.name) / "answers.jsonl").read_text(encoding="utf-8")
        self.assertIn("How does multi head attention work?", trace)
        self.assertIn("Multi-head attention uses several projections", trace)

    def test_bad_source_id_gets_one_repair_attempt(self) -> None:
        provider = FakeProvider(
            [
                "It uses attention [P9999.99999:p9].",
                "It uses several projections [P1706.03762:p3].",
            ]
        )
        assistant = self._assistant(provider)

        result = asyncio.run(assistant.answer("How does multi head attention work?"))

        self.assertEqual(provider.calls, 2)
        self.assertEqual(result.retries, 1)
        self.assertIn("[P1706.03762:p3]", result.answer)
        self.assertEqual(self._rows()[0]["retries"], "1")
        trace = (Path(self.temp_dir.name) / "answers.jsonl").read_text(encoding="utf-8")
        self.assertIn('"attempts": ["It uses attention [P9999.99999:p9]."', trace)

    def test_uncited_paragraph_gets_one_repair_attempt(self) -> None:
        provider = FakeProvider(
            [
                (
                    "Multi-head attention uses projections [P1706.03762:p3].\n\n"
                    "It runs in parallel without a citation."
                ),
                "Multi-head attention uses projections [P1706.03762:p3].",
            ]
        )
        result = asyncio.run(
            self._assistant(provider).answer("How does multi head attention work?")
        )

        self.assertEqual(provider.calls, 2)
        self.assertEqual(result.retries, 1)
        self.assertIn("Multi-head attention uses projections [P1706.03762:p3].", result.answer)
        self.assertIn("Sources:\n[P1706.03762:p3]", result.answer)

    def _rows(self) -> list[dict[str, str]]:
        with self.result_path.open(newline="", encoding="utf-8") as csv_file:
            return list(csv.DictReader(csv_file))


if __name__ == "__main__":
    unittest.main()
