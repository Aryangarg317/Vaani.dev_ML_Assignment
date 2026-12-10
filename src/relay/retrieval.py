"""Small, dependency-light BM25 retrieval over page-cited paper chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .papers import PaperPage


@dataclass(frozen=True, slots=True)
class RetrievalSetting:
    name: str
    chunk_words: int
    overlap_words: int
    top_k: int


@dataclass(frozen=True, slots=True)
class PaperChunk:
    chunk_id: str
    arxiv_id: str
    version: int
    title: str
    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    chunk: PaperChunk
    score: float

    @property
    def citation(self) -> str:
        return f"{self.chunk.title} (arXiv:{self.chunk.arxiv_id}v{self.chunk.version}, p. {self.chunk.page_number})"


SETTINGS: dict[str, RetrievalSetting] = {
    "small": RetrievalSetting("small", chunk_words=120, overlap_words=24, top_k=3),
    "focused": RetrievalSetting("focused", chunk_words=220, overlap_words=40, top_k=3),
    "balanced": RetrievalSetting("balanced", chunk_words=220, overlap_words=40, top_k=4),
    "broad": RetrievalSetting("broad", chunk_words=360, overlap_words=60, top_k=6),
}

_TOKEN_RE = re.compile(r"[\w]+(?:[-'][\w]+)*", flags=re.UNICODE)
_PAPER_ALIASES: dict[str, tuple[str, ...]] = {
    "1706.03762": ("attention is all you need", "transformer"),
    "2410.00037": ("moshi", "mimi"),
    "2507.07955": ("dynamic chunking", "h-net", "hnet"),
}


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(text)]


def chunk_pages(pages: list[PaperPage], setting: RetrievalSetting) -> list[PaperChunk]:
    if setting.chunk_words < 1 or setting.overlap_words < 0:
        raise ValueError("chunk_words must be positive and overlap_words non-negative")
    if setting.overlap_words >= setting.chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    chunks: list[PaperChunk] = []
    step = setting.chunk_words - setting.overlap_words
    for page in pages:
        words = page.text.split()
        for chunk_index, start in enumerate(range(0, len(words), step), start=1):
            text = " ".join(words[start : start + setting.chunk_words]).strip()
            if not text:
                continue
            chunk_id = f"{page.arxiv_id}v{page.version}:p{page.page_number}:c{chunk_index}"
            chunks.append(
                PaperChunk(
                    chunk_id=chunk_id,
                    arxiv_id=page.arxiv_id,
                    version=page.version,
                    title=page.title,
                    page_number=page.page_number,
                    text=text,
                )
            )
            if start + setting.chunk_words >= len(words):
                break
    return chunks


class BM25Index:
    """Okapi BM25 index with deterministic score and tie ordering."""

    def __init__(self, chunks: list[PaperChunk], *, k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tokens = [tokenize(chunk.text) for chunk in chunks]
        self._term_counts = [Counter(tokens) for tokens in self._tokens]
        self._doc_lengths = [len(tokens) for tokens in self._tokens]
        self._avgdl = sum(self._doc_lengths) / max(1, len(self._doc_lengths))
        self._document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            self._document_frequency.update(counts.keys())

    def search(self, query: str, *, top_k: int = 4) -> list[RetrievedPassage]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_terms = tokenize(query)
        if not query_terms:
            return []

        n_docs = len(self.chunks)
        results: list[RetrievedPassage] = []
        for index, (chunk, counts, doc_length) in enumerate(
            zip(self.chunks, self._term_counts, self._doc_lengths)
        ):
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                df = self._document_frequency[term]
                inverse_frequency = math.log1p((n_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self._avgdl, 1)
                )
                score += inverse_frequency * frequency * (self.k1 + 1) / denominator
            if score > 0:
                results.append(RetrievedPassage(chunk=chunk, score=score))

        results.sort(key=lambda result: (-result.score, result.chunk.chunk_id))
        return self._select_diverse(query, results, top_k)

    @staticmethod
    def _select_diverse(
        query: str, ranked: list[RetrievedPassage], top_k: int
    ) -> list[RetrievedPassage]:
        """Prefer distinct pages and reserve evidence for explicitly named papers."""
        query_text = query.casefold()
        mentioned_ids = [
            arxiv_id
            for arxiv_id, aliases in _PAPER_ALIASES.items()
            if any(alias in query_text for alias in aliases)
        ]
        selected: list[RetrievedPassage] = []
        selected_pages: set[tuple[str, int]] = set()

        for arxiv_id in mentioned_ids:
            match = next(
                (
                    item
                    for item in ranked
                    if item.chunk.arxiv_id == arxiv_id
                    and (item.chunk.arxiv_id, item.chunk.page_number) not in selected_pages
                ),
                None,
            )
            if match is not None and len(selected) < top_k:
                selected.append(match)
                selected_pages.add((match.chunk.arxiv_id, match.chunk.page_number))

        for item in ranked:
            if len(selected) >= top_k:
                break
            page_key = (item.chunk.arxiv_id, item.chunk.page_number)
            if page_key in selected_pages:
                continue
            selected.append(item)
            selected_pages.add(page_key)

        # A single long page can contain several useful chunks. Use those only when
        # there are not enough distinct retrieved pages to fill the requested slots.
        if len(selected) < top_k:
            selected_ids = {item.chunk.chunk_id for item in selected}
            selected.extend(item for item in ranked if item.chunk.chunk_id not in selected_ids)
            selected = selected[:top_k]
        return selected


def retrieve(
    pages: list[PaperPage], query: str, setting: RetrievalSetting
) -> list[RetrievedPassage]:
    """One-call retrieval tool used by the answer pipeline."""
    return BM25Index(chunk_pages(pages, setting)).search(query, top_k=setting.top_k)
