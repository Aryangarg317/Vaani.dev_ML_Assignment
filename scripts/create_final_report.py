"""Create a compact two-page PDF handoff report from the measured project state."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "Relay_Final_Report.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

PAGE = landscape(A4)
PAGE_W, PAGE_H = PAGE
MARGIN_X = 12 * mm
MARGIN_Y = 13 * mm
GUTTER = 8 * mm
COL_W = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2
FRAME_H = PAGE_H - 2 * MARGIN_Y


def paint_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#1c3557"))
    canvas.rect(0, PAGE_H - 7 * mm, PAGE_W, 7 * mm, fill=1, stroke=0)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#566579"))
    canvas.drawString(MARGIN_X, 6 * mm, "THE RELAY | Final report | 14 November 2026")
    canvas.drawRightString(PAGE_W - MARGIN_X, 6 * mm, f"Page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(
    str(OUT),
    pagesize=PAGE,
    leftMargin=MARGIN_X,
    rightMargin=MARGIN_X,
    topMargin=MARGIN_Y,
    bottomMargin=MARGIN_Y,
    title="The Relay - Assignment Handoff",
    author="Student with AI assistance",
)
frames = [
    Frame(MARGIN_X, MARGIN_Y, COL_W, FRAME_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    Frame(MARGIN_X + COL_W + GUTTER, MARGIN_Y, COL_W, FRAME_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
]
doc.addPageTemplates([PageTemplate(id="two-column", frames=frames, onPage=paint_page)])

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleSmall", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15, leading=17, textColor=colors.HexColor("#17365D"), alignment=TA_CENTER, spaceAfter=4))
styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=7.5, leading=9, textColor=colors.HexColor("#425466"), alignment=TA_CENTER, spaceAfter=6))
styles.add(ParagraphStyle(name="Sec", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=8.5, leading=10, textColor=colors.HexColor("#174A7E"), spaceBefore=5, spaceAfter=2, keepWithNext=True))
styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.1, leading=8.8, spaceAfter=3))
styles.add(ParagraphStyle(name="Tiny", parent=styles["BodyText"], fontName="Helvetica", fontSize=6.2, leading=7.4))
styles.add(ParagraphStyle(name="TinyHead", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=6.1, leading=7.2, textColor=colors.white))


def p(text, style="BodySmall"):
    return Paragraph(text, styles[style])


def section(title, body):
    return [p(title, "Sec"), p(body)]


def table(rows, widths):
    data = [[p(str(v), "TinyHead") for v in rows[0]]]
    data += [[p(str(v), "Tiny") for v in row] for row in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174A7E")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CFD8E3")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


story = [p("THE RELAY", "TitleSmall"), p("Measured research-paper assistant | Final report | 14 November 2026", "Sub")]
story += section("1. Pipeline and design", "Five stages: parse question and named papers; retrieve page-level evidence; branch to refusal if evidence is insufficient; stream a cited response; validate source identifiers and quoted support, then repair once before a safe fallback. BM25 searches local PDFs. The provisional <b>focused</b> setting uses 220-word chunks, 40-word overlap, and top 3 passages. Citation validation checks source presence, not full semantic entailment.")
story += section("2. Corpus and citation limits", "Pinned PDFs: Attention Is All You Need (arXiv:1706.03762v7), Moshi (arXiv:2410.00037v1), and Dynamic Chunking (arXiv:2507.07955v2). Citations use one-based PDF pages. pypdf extraction can lose equation and table glyphs; visually inspect such claims. PDFs are in the handoff archive.")
story += section("3. Groq account limits and probe", "Dashboard screenshot (organization-level, 10 Nov 2026). Project-specific limits and behavior at exhaustion were not measured. Probe: 26 request rows, 38 model attempts including retries, all completed. Mixed-request TTFT p50/p95: 765/1,649 ms; total latency p50/p95: 1,269/2,601 ms. This is not a controlled load test.")
story.append(table([
    ["Model", "RPM", "RPD", "TPM", "TPD", "Hit-limit / recovery"],
    ["openai/gpt-oss-20b", "30", "1K", "8K", "200K", "Not measured"],
], [96, 35, 35, 35, 35, COL_W - 236]))
story += [Spacer(1, 2), p("4. Stand-in load results (latency)", "Sec")]
story.append(table([
    ["Scenario", "N", "Offer/min", "TTFT p50/p95 ms", "Total p50/p95 ms"],
    ["Steady", "6", "31.6", "782 / 843", "1,349 / 1,373"],
    ["Burst", "12", "124.5", "2,549 / 5,141", "3,110 / 5,685"],
    ["Sustained overload", "36", "169.2", "6,803 / 11,878", "7,373 / 12,449"],
    ["Half RPM", "20", "185.2", "3,604 / 5,843", "4,175 / 6,446"],
    ["Daily budget exhausted", "1", "Not meaningful", "Not measured", "Not measured"],
], [81, 22, 42, 94, COL_W - 239]))
story += [Spacer(1, 2), p("Stand-in outcomes", "Sec")]
story.append(table([
    ["Scenario", "OK", "429", "Errors", "Retries/req", "Peak queue", "Tokens/answer"],
    ["Steady", "6", "0", "0", "0", "0", "9"],
    ["Burst", "12", "0", "0", "0", "8", "9"],
    ["Sustained overload", "30", "6", "0", "0", "26", "9"],
    ["Half RPM", "15", "5", "0", "0", "11", "9"],
    ["Daily budget exhausted", "0", "1", "0", "0", "0", "Not measured"],
], [81, 22, 22, 28, 53, 52, COL_W - 258]))
story += [Spacer(1, 2)]
story += section("5. Stand-in calibration and interpretation", "Base latency uses measured median TTFT (765 ms). Slow-success probability/multiplier (5%, 2.16x) approximate p95/median. 85 ms chunk delay and 75 ms load delay are assumptions; failure injection is disabled because no real failures were observed. These are service-level stand-in requests, not concurrent end-to-end Relay inference. Load rows and summaries are in results/results.csv and results/load_scenario_summary.csv.")
story.append(p("6. Retrieval comparison", "Sec"))
story.append(table([
    ["Setting", "Chunk / ovlp", "k", "Gold pages", "Acc. (15)", "Mean tok. in/out", "Total ms p50/p95"],
    ["small", "120 / 24", "3", "3/11", "9/15 (60%)", "835 / 94", "847 / 1,526"],
    ["focused", "220 / 40", "3", "5/11", "11/15 (73%)", "1,350 / 107", "717 / 1,200"],
    ["balanced", "220 / 40", "4", "5/11", "10/15 (67%)", "1,586 / 91", "663 / 1,056"],
    ["broad", "360 / 60", "6", "6/11", "12/15 (80%)", "3,742 / 152", "1,008 / 2,043"],
], [37, 48, 17, 43, 48, 61, COL_W - 254]))
story.append(p("Four settings x 15 questions, one final successful live run per item. Accuracy is a manual binary grade against the verified answer key; correct refusals count as correct. Mean input/output tokens and total response latency p50/p95 are shown. These are single-run sample estimates, not confidence intervals. Offline paper coverage was 11/11 in every setting; all four refusal items still had lexical candidates, so BM25 alone cannot decide answerability.", "Tiny"))
story += section("7. Naive retriever and trade-off", "Naive BM25 ranks passages independently, which can return redundant pages or omit a named paper. Page diversification and named-paper reservation address those risks. Focused is a provisional context/latency compromise; two paired draft prompts used 1,166-2,426 input tokens focused versus 3,073-3,133 balanced, but sample size and latency variance do not establish a general speed improvement. One D08 validator change yielded a cited answer in one call (1,214 input, 133 output tokens; 1,166 ms TTFT, 1,283 ms total); single-case evidence only.")
story += section("8. Final-set evaluation", "One live run per question and setting (60 final successful responses). Manual binary accuracy, counting correct refusals: small 9/15, focused 11/15, balanced 10/15, broad 12/15. Balanced had the lowest median total latency (663 ms); focused was 717 ms and used fewer mean tokens (1,457 vs. 1,677). Broad scored highest but used the most tokens (3,895 mean total) and had a 1,008 ms median. Small refused several answerable questions. See results/final_eval_grades.csv and results/final_eval_summary.csv. One run per item is a small, nondeterministic sample.")
story += section("9. Historical answer-quality diagnostic", "The earlier assistant-generated smoke set had 5/14 correct and cited, 5/14 wrong or wrongly refused, and 4/14 correctly refused; D01 was excluded after revision. This is separate from the final-set evaluation above.")
story += section("10. Vaani feedback (user-provided)", "Teacher AI stood out because a customer can build a voice agent for their own product instead of building voice AI from scratch. After signup, pre-made assistants were shown without side-by-side comparison, leaving it unclear which to choose. The user's suggested improvement is a first-page 'help me choose' chat that asks what the user is building, recommends an assistant, and explains pricing.")
story += section("11. Assistant collaboration", "The assistant helped inspect the brief, implement and revise retrieval/citation code, run the Groq probe and stand-in scenarios, verify expected answers and gold pages, and prepare this report. The user supplied the 15 questions and answer notes, account limits, working-drive constraint, and firsthand Vaani feedback. Q10 names the papers; Q14 requests an absent score for a clear refusal test. The visible conversation transcript is included.")
story += section("12. Handoff and reproduction", "The final package is prepared for submission and includes the user's checked question set and measured results. Tests: 22 passed; Ruff passed. Re-run tests with python -m pytest -q and lint with ruff check .; reproduce retrieval with python scripts/evaluate_user_questions.py. Reproduce the final live evaluation only with a valid local .env and available Groq quota; the key is excluded from the package.")

doc.build(story)
print(OUT)
