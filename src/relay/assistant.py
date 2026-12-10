"""Retrieval-first, citation-constrained answer pipeline."""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from .papers import PaperPage
from .provider import ChatStreamEvent, ProviderError
from .results import ResultLogger
from .retrieval import BM25Index, RetrievalSetting, RetrievedPassage, chunk_pages


class ChatProvider(Protocol):
    async def stream_chat(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[ChatStreamEvent]: ...


@dataclass(frozen=True, slots=True)
class AnswerResult:
    request_id: str
    answer: str
    citations: tuple[str, ...]
    status: str
    retries: int
    tokens_in: int | None
    tokens_out: int | None
    retrieval_setting: str
    answer_grade: str = ""
    citation_check: str = ""


_CITATION_RE = re.compile(r"\[(P\d{4}\.\d{5}:p\d+)\]")
_REFUSAL_PREFIXES = (
    "i cannot answer from the provided papers",
    "the provided papers do not say",
    "the retrieved passages do not support",
    "i don't have enough evidence in the provided passages",
)


class RelayAssistant:
    """BM25 retrieve, branch on empty evidence, stream draft, validate, retry once."""

    def __init__(
        self,
        pages: Sequence[PaperPage],
        setting: RetrievalSetting,
        provider: ChatProvider,
        results: ResultLogger,
        *,
        min_score: float = 0.0,
    ):
        self.setting = setting
        self.provider = provider
        self.results = results
        self.index = BM25Index(chunk_pages(list(pages), setting))
        self.min_score = min_score

    async def answer(
        self,
        query: str,
        *,
        request_id: str | None = None,
        scenario: str = "single_request",
        source: str = "real",
    ) -> AnswerResult:
        request_id = request_id or str(uuid4())
        start_wall = datetime.now(UTC).isoformat()
        started = time.perf_counter()
        retrieval = self.index.search(query, top_k=self.setting.top_k)
        if self.min_score > 0:
            retrieval = [item for item in retrieval if item.score >= self.min_score]

        if not retrieval:
            answer = (
                "I cannot answer from the provided papers: no supporting passage was retrieved."
            )
            self.results.append_answer(
                request_id=request_id,
                query=query,
                answer=answer,
                citations=[],
                citation_check="",
                attempts=[],
            )
            self._log(
                request_id,
                scenario,
                source,
                start_wall,
                started,
                first_token_ms=None,
                status="ok",
                retries=0,
                tokens_in=0,
                tokens_out=0,
            )
            return AnswerResult(request_id, answer, (), "ok", 0, 0, 0, self.setting.name)

        messages = self._messages(query, retrieval)
        first_token_ms: int | None = None
        total_input = 0
        total_output = 0
        usage_seen = False
        retry_count = 0
        validation_notes: list[str] = []
        drafts: list[str] = []
        final_text = ""
        try:
            for attempt in range(2):
                draft, token_in, token_out, first_token_at = await self._collect(messages)
                drafts.append(draft)
                if first_token_ms is None and first_token_at is not None:
                    first_token_ms = int((first_token_at - started) * 1000)
                if token_in is not None:
                    total_input += token_in
                    usage_seen = True
                if token_out is not None:
                    total_output += token_out
                    usage_seen = True

                valid, reason, citations = self._validate_citations(draft, retrieval)
                if valid:
                    final_text = self._append_source_list(draft, citations, retrieval)
                    break
                validation_notes.append(reason)
                if attempt == 0:
                    retry_count = 1
                    messages = self._repair_messages(messages, reason)
                else:
                    final_text = (
                        "I cannot provide a reliable answer: the generated citations did "
                        "not match the retrieved passages."
                    )
            status = "ok"
        except ProviderError as exc:
            status = (
                "rate_limited"
                if exc.status_code == 429
                else "timeout"
                if "timed out" in str(exc)
                else "error"
            )
            final_text = "The answer service did not complete this request. Please retry later."
        except (RuntimeError, TypeError, ValueError):
            status = "error"
            final_text = "The answer service did not complete this request. Please retry later."

        self._log(
            request_id,
            scenario,
            source,
            start_wall,
            started,
            first_token_ms=first_token_ms,
            status=status,
            retries=retry_count,
            tokens_in=total_input if usage_seen else "",
            tokens_out=total_output if usage_seen else "",
        )
        citation_ids = tuple(dict.fromkeys(_CITATION_RE.findall(final_text)))
        self.results.append_answer(
            request_id=request_id,
            query=query,
            answer=final_text,
            citations=list(citation_ids),
            citation_check="; ".join(validation_notes),
            attempts=drafts,
        )
        return AnswerResult(
            request_id=request_id,
            answer=final_text,
            citations=citation_ids,
            status=status,
            retries=retry_count,
            tokens_in=total_input if usage_seen else None,
            tokens_out=total_output if usage_seen else None,
            retrieval_setting=self.setting.name,
            citation_check="; ".join(validation_notes),
        )

    async def _collect(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, int | None, int | None, float | None]:
        fragments: list[str] = []
        tokens_in: int | None = None
        tokens_out: int | None = None
        first_token_at: float | None = None
        async for event in self.provider.stream_chat(messages):
            if not isinstance(event, ChatStreamEvent):
                raise TypeError("Provider must yield ChatStreamEvent values")
            if event.text:
                fragments.append(event.text)
                if first_token_at is None:
                    first_token_at = time.perf_counter()
            if event.tokens_in is not None:
                tokens_in = event.tokens_in
            if event.tokens_out is not None:
                tokens_out = event.tokens_out
        return "".join(fragments).strip(), tokens_in, tokens_out, first_token_at

    @staticmethod
    def _messages(query: str, passages: list[RetrievedPassage]) -> list[dict[str, str]]:
        source_text = "\n\n".join(
            f"[{_source_label(passage)}] {passage.citation}\n{passage.chunk.text}"
            for passage in passages
        )
        return [
            {
                "role": "system",
                "content": (
                    "Answer the question only from the supplied paper passages. "
                    "Give a direct answer in one concise paragraph of 1 to 3 sentences. "
                    "End the paragraph with the exact paper-and-page label(s) for its "
                    "claims, such as [P1706.03762:p3]. Never copy a label from another "
                    "paper. Do not use headings, bullets, or a Sources section. Cover "
                    "each part of a multi-part question. "
                    "If the passages do not support an answer, reply exactly: 'I cannot answer "
                    "from the provided papers.' Do not guess. "
                    "Do not invent sources or page numbers."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{query}\n\nPaper passages:\n{source_text}",
            },
        ]

    @staticmethod
    def _validate_citations(
        answer: str, passages: list[RetrievedPassage]
    ) -> tuple[bool, str, list[str]]:
        known = {_source_label(passage) for passage in passages}
        cited = list(dict.fromkeys(_CITATION_RE.findall(answer)))
        invalid = [source for source in cited if source not in known]
        if invalid:
            return False, f"Citation does not identify a retrieved paper/page: {', '.join(invalid)}", cited
        if cited:
            uncited = _uncited_answer_paragraphs(answer)
            if uncited:
                return False, f"Uncited answer paragraph(s): {len(uncited)}", cited
            return True, "", cited
        normalized = answer.strip().casefold()
        paragraphs = _answer_paragraphs(answer)
        if len(paragraphs) == 1 and any(
            normalized.startswith(prefix) for prefix in _REFUSAL_PREFIXES
        ):
            return True, "", []
        return False, "The answer has no source citations.", []

    @staticmethod
    def _repair_messages(messages: list[dict[str, str]], reason: str) -> list[dict[str, str]]:
        revised_user = dict(messages[1])
        revised_user["content"] += (
            f"\n\nCorrection required: {reason}. Redraft as one concise paragraph of "
            "1 to 3 sentences, ending it with the exact supplied paper/page citation "
            "label(s). Do not use headings, bullets, or a Sources section. Refuse if "
            "the passages do not support an answer."
        )
        return [messages[0], revised_user]

    @staticmethod
    def _append_source_list(
        answer: str, citations: list[str], passages: list[RetrievedPassage]
    ) -> str:
        if not citations:
            return answer
        lines = ["Sources:"]
        passage_by_label = {_source_label(passage): passage for passage in passages}
        for source in citations:
            lines.append(f"[{source}] {passage_by_label[source].citation}")
        return f"{answer}\n\n" + "\n".join(lines)
    def _log(
        self,
        request_id: str,
        scenario: str,
        source: str,
        start_time: str,
        started: float,
        *,
        first_token_ms: int | None,
        status: str,
        retries: int,
        tokens_in: int | str,
        tokens_out: int | str,
    ) -> None:
        self.results.append(
            {
                "request_id": request_id,
                "scenario": scenario,
                "source": source,
                "start_time": start_time,
                "first_token_ms": "" if first_token_ms is None else first_token_ms,
                "total_ms": int((time.perf_counter() - started) * 1000),
                "status": status,
                "retries": retries,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "retrieval_setting": self.setting.name,
                # Evaluation fills this after a human compares the response to gold labels.
                "answer_grade": "",
            }
        )


def _source_label(passage: RetrievedPassage) -> str:
    return f"P{passage.chunk.arxiv_id}:p{passage.chunk.page_number}"


def _answer_paragraphs(answer: str) -> list[str]:
    body = answer.split("\n\nSources:", maxsplit=1)[0]
    return [paragraph.strip() for paragraph in re.split(r"\n\s*\n", body.strip())]


def _uncited_answer_paragraphs(answer: str) -> list[str]:
    """Return factual answer paragraphs without inline citations."""
    return [
        paragraph
        for paragraph in _answer_paragraphs(answer)
        if paragraph
        and not any(paragraph.casefold().startswith(prefix) for prefix in _REFUSAL_PREFIXES)
        and not _CITATION_RE.search(paragraph)
    ]
