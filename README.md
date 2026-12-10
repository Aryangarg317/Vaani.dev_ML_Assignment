# The Relay

Working repository for the Vaani ML intern assignment. The implementation and report should be driven by measurements from the real Groq service and the local stand-in.

## Assignment constraints

- Answer only from the three specified arXiv versions; cite paper locations and refuse unsupported questions.
- Build a Python, C++, or Go pipeline with at least four steps, at least one tool call, and at least one branch or loop. One step retrieves passages from the paper library.
- Probe Groq modestly, then run at least steady, burst, sustained-overload, half-per-minute-limit, and exhausted-daily-budget scenarios. Use the stand-in where real service capacity is insufficient.
- Compare at least three retrieval settings and evaluate at least 15 questions written by the student.
- Keep one `results.csv` row per request with all required raw fields. Derive every report table from this file; mark unmeasured values as `not measured`.
- Submit a maximum two-page write-up plus code, raw results, and the real assistant conversation history. Never include the API key or evade provider limits.

## Repository map

```text
src/relay/       Pipeline, retrieval, provider and stand-in implementation
data/papers/     Exact-version paper PDFs and extracted text (not committed by default)
data/eval/       Student-authored evaluation questions and gold references
results/         Raw results.csv and generated tables
scripts/         Probe, load-run, and report analysis entry points
docs/            Measurement plan, limits, decisions, and final write-up
```

## Setup

Use Python 3.11 or newer. Create a virtual environment, install the project, then copy `.env.example` to `.env` and add your own Groq key locally.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python -m pytest -q
```

Do not commit `.env`. Account limits observed on 10 November 2026 are recorded in `docs/groq-account.md`. The initial model candidate is `openai/gpt-oss-20b`; confirm the daily request budget before a real probe.

## Inspect local retrieval

The exact-version paper PDFs are kept in `data/papers/` and ignored by Git. They are loaded page by page, and every passage citation keeps its arXiv version and page number.

```powershell
python scripts/inspect_retrieval.py "How does multi-head attention work?" --setting balanced
python scripts/evaluate_draft_retrieval.py
python scripts/run_standin.py --help
python scripts/ask.py "How does multi-head attention work?" --setting balanced
```

The stand-in's default timing and failure settings are placeholders. Calibrate them from real Groq measurements before citing stand-in results. To route `ask.py` to the stand-in, set `GROQ_BASE_URL=http://127.0.0.1:8001/v1` in a local `.env` and set a non-empty placeholder `GROQ_API_KEY`; the stand-in does not authenticate or forward that value. Use `--source stand-in` so raw rows identify the source correctly. The answer pipeline uses `openai/gpt-oss-20b`, low reasoning effort, and a 512-token completion cap by default; record any changes before comparing results. `results/answers.jsonl` keeps request and answer text for manual grading; `results/results.csv` remains the required statistics source.

## Library (exact versions required)

- Attention Is All You Need — arXiv:1706.03762, version 7
- Moshi: a speech-text foundation model for real-time dialogue — arXiv:2410.00037, version 1
- Dynamic Chunking for End-to-End Hierarchical Sequence Modeling — arXiv:2507.07955, version 2

## Current status

The page-cited PDF loader, four-setting BM25 retriever, citation-checked answer pipeline, and configurable streaming stand-in are implemented. Retrieval prefers distinct pages and covers explicitly named papers in cross-paper queries. The latest pipeline uses paper-ID/page citation labels, paragraph-level citation validation, concise answers, and a shorter repair prompt; see `docs/citation-design.md` and `docs/retrieval-notes.md`. `scripts/ask.py` defaults to `focused`, a provisional compromise between `small` and `balanced`. Raw requests, answers, and stand-in load-test rows are recorded in `results/results.csv` and `results/answers.jsonl`; the initial Groq probe is described in `docs/groq-probe.md`. The user-authored final evaluation set and verified gold facts are in `data/eval/questions.csv`; answer/page checks are in `docs/evaluation_verification.md`. Run `python scripts/evaluate_user_questions.py` to reproduce offline retrieval, and `python scripts/summarize_final_eval.py` to regenerate the manual-grade ledger and live token/latency summary from logged results. The final set has one live response per question and setting; inspect `results/final_eval_grades.csv` and `results/final_eval_summary.csv` for scores and the limitations of this small sample.
