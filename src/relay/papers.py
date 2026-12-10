"""Read the fixed paper library while retaining page-level citation locations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True, slots=True)
class PaperSpec:
    arxiv_id: str
    version: int
    title: str
    filename: str


@dataclass(frozen=True, slots=True)
class PaperPage:
    arxiv_id: str
    version: int
    title: str
    page_number: int
    text: str


PAPER_LIBRARY: tuple[PaperSpec, ...] = (
    PaperSpec(
        arxiv_id="1706.03762",
        version=7,
        title="Attention Is All You Need",
        filename="attention-is-all-you-need-1706.03762v7.pdf",
    ),
    PaperSpec(
        arxiv_id="2410.00037",
        version=1,
        title="Moshi: a speech-text foundation model for real-time dialogue",
        filename="moshi-2410.00037v1.pdf",
    ),
    PaperSpec(
        arxiv_id="2507.07955",
        version=2,
        title="Dynamic Chunking for End-to-End Hierarchical Sequence Modeling",
        filename="dynamic-chunking-2507.07955v2.pdf",
    ),
)


def extract_pdf_pages(pdf_path: Path, spec: PaperSpec) -> list[PaperPage]:
    """Extract non-empty pages from one pinned PDF; page numbers are one-based."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Missing paper PDF: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        raise ValueError(f"Encrypted paper PDF cannot be read: {pdf_path}")

    pages: list[PaperPage] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _normalize_text(page.extract_text() or "")
        if text:
            pages.append(
                PaperPage(
                    arxiv_id=spec.arxiv_id,
                    version=spec.version,
                    title=spec.title,
                    page_number=page_number,
                    text=text,
                )
            )
    if not pages:
        raise ValueError(f"No extractable text found in {pdf_path}")
    return pages


def load_library(papers_dir: Path) -> list[PaperPage]:
    """Load the three assignment PDFs in the order specified by the brief."""
    pages: list[PaperPage] = []
    for spec in PAPER_LIBRARY:
        pages.extend(extract_pdf_pages(papers_dir / spec.filename, spec))
    return pages


def _normalize_text(text: str) -> str:
    # Preserve punctuation and math symbols; collapse extraction whitespace only.
    return re.sub(r"\s+", " ", text).strip()
