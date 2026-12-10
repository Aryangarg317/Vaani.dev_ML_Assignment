"""Print matching source pages for the user's draft evaluation claims."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".venv" / "Lib" / "site-packages"))

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TERMS = {
    "attention-is-all-you-need-1706.03762v7.pdf": [
        "4000 warmup", "inverse square root", "28.4", "6 layers", "eight attention heads", "64",
    ],
    "moshi-2410.00037v1.pdf": [
        "12.5 Hz", "1.1 kbps", "160 ms", "200 ms", "Inner Monologue", "Hindi",
        "speaker separation", "separation",
    ],
    "dynamic-chunking-2507.07955v2.pdf": [
        "cosine similarity", "smoothing", "ratio loss", "byte", "WMT 2014",
    ],
}

for filename, terms in TERMS.items():
    reader = PdfReader(ROOT / "data" / "papers" / filename)
    texts = [(page.extract_text() or "").casefold() for page in reader.pages]
    print(f"\n### {filename}")
    for term in terms:
        pages = [index for index, text in enumerate(texts, 1) if term.casefold() in text]
        print(f"{term}: {pages}")
