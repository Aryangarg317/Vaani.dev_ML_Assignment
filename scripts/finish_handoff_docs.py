"""Refresh handoff documentation after the user supplied the final eval set."""

from pathlib import Path

root = Path(__file__).resolve().parents[1]
writeup_path = root / "docs" / "final_writeup.md"
text = writeup_path.read_text(encoding="utf-8")

text = text.replace(
    "**Status: draft for review.** The 15-question evaluation set is still being reviewed. "
    "D01 is user-directed and AI-revised; the remaining questions are assistant drafts pending "
    "the user's review. The user's firsthand Vaani feedback appears in section 8. Do not present "
    "unreviewed drafts as solely user-authored.",
    "**Status: final handoff draft.** The user supplied the 15-question set and expected-answer "
    "notes. Their claims were checked against the pinned PDFs; wording clarifications are "
    "documented in `docs/evaluation_verification.md`. No live answer-quality run has been made "
    "on this final set.",
)

start = text.index("Manual review of the initial `small` smoke run")
end = text.index("## 8. Vaani product feedback", start)
text = text[:start] + (
    "The earlier assistant-generated smoke set had 5 correct and cited out of 14 (35.7%), "
    "5 wrong or wrongly refused (35.7%), and 4 correctly refused (28.6%); D01 was excluded "
    "after its wording changed. This diagnoses an earlier prompt/citation format, not a score "
    "for the user's final questions. The final set has no live answer-quality run yet. Historical "
    "grades and rationale are in `results/draft_answer_review.csv`.\n\n"
    + text[end:]
)

start = text.index("The assistant helped inspect the brief", text.index("## 9. Assistant collaboration"))
end = text.index("## 10. Reproduction and submission status", start)
text = text[:start] + (
    "The assistant helped inspect the brief, implement and revise retrieval/citation code, run "
    "the Groq probe and stand-in scenarios, verify expected answers and gold pages, and prepare "
    "this write-up. The user supplied the 15-question set and answer notes, account-limit "
    "screenshots, working-drive constraint, and firsthand Vaani feedback. Q01's answer key "
    "clarifies six layers in each Transformer stack; Q10 names the papers for a precise "
    "cross-paper test; Q14 requests an absent score to make it a true refusal case. The visible "
    "conversation transcript is included at `docs/conversation_history.md`.\n\n"
    + text[end:]
)

start = text.index("Run tests with `python -m pytest -q`", text.index("## 10. Reproduction and submission status"))
text = text[:start] + (
    "Run tests with `python -m pytest -q`; lint with `ruff check .`. Reproduce the offline "
    "retrieval comparison with `python scripts/evaluate_user_questions.py`. Run live Groq probes "
    "only with a valid local `.env` and available account quota. Raw request evidence is "
    "`results/results.csv`; no API key is included. The final set has verified answer outlines "
    "and gold pages, but live answer-quality scoring on it is not measured. Read the report in "
    "your own words before submission.\n"
)
writeup_path.write_text(text, encoding="utf-8")

status = """# Submission status

The user supplied their 15-question evaluation set with expected answers. I verified the answer claims and gold pages against the pinned PDFs and packaged a final handoff draft. It has not been submitted.

- The official `data/eval/questions.csv` contains the user's set. Q14 was narrowly reworded to request an absent speech-recognition score, preserving the intended refusal test. See `docs/evaluation_verification.md` for the answer/page audit.
- Offline retrieval was evaluated on the final set; results are in `results/user_question_retrieval.csv`. Final-set live answer quality, tokens, and latency were not measured. Historical results for the prior assistant-drafted smoke set are identified as such.
- The Vaani feedback in `docs/final_writeup.md` was supplied by the user after their own site visit.
- Live Groq probe and five local stand-in load scenarios are recorded in `results/results.csv` and summarized in `results/load_scenario_summary.csv`.
- Automated verification: 21 tests passed; Ruff passed, including the report and evaluation scripts.
- A compact report PDF is in `output/pdf/Relay_Final_Report.pdf`; unmeasured comparisons are labeled.
- `.env` and the API key are deliberately excluded. Add a local `.env` to run live API requests.

Read `docs/final_writeup.md` and decide whether to run live answer-quality evaluation on the final questions before submission.
"""
(root / "SUBMISSION_STATUS.md").write_text(status, encoding="utf-8")

readme_path = root / "README.md"
readme = readme_path.read_text(encoding="utf-8")
start = readme.index("The page-cited PDF loader")
readme = readme[:start] + (
    "The page-cited PDF loader, four-setting BM25 retriever, citation-checked answer pipeline, "
    "and configurable streaming stand-in are implemented. Retrieval prefers distinct pages and "
    "covers explicitly named papers in cross-paper queries. The latest pipeline uses paper-ID/page "
    "citation labels, paragraph-level citation validation, concise answers, and a shorter repair "
    "prompt; see `docs/citation-design.md` and `docs/retrieval-notes.md`. `scripts/ask.py` defaults "
    "to `focused`, a provisional compromise between `small` and `balanced`. The raw log contains "
    "26 real request rows and 75 stand-in load-test rows; see `results/results.csv`, "
    "`results/answers.jsonl`, and `docs/groq-probe.md`. The user-authored final evaluation set and "
    "verified gold facts are in `data/eval/questions.csv`; answer/page checks are in "
    "`docs/evaluation_verification.md`. Run `python scripts/evaluate_user_questions.py` to "
    "reproduce the offline retrieval comparison. The final questions have not had a live "
    "answer-quality run; historical assistant-draft diagnostics are kept separate.\n"
)
readme_path.write_text(readme, encoding="utf-8")
