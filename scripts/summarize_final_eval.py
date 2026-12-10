"""Grade the live final-set run and summarize per-setting latency and tokens.

Grades are a manual binary review against the verified facts/refusal labels in
data/eval/questions.csv. Correct means factually sufficient and cited for an
answerable question, or an appropriate refusal for an unanswerable question.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("small", "focused", "balanced", "broad")
# Q01 focused is accepted: “six encoder-decoder layers” is interpreted as six
# layers in each stack, consistent with the verified paper. Other omissions or
# mismatches are scored incorrect.
CORRECT = {
    "small": {"Q03", "Q07", "Q08", "Q09", "Q10", "Q12", "Q13", "Q14", "Q15"},
    "focused": {"Q01", "Q03", "Q04", "Q07", "Q08", "Q09", "Q10", "Q12", "Q13", "Q14", "Q15"},
    "balanced": {"Q03", "Q04", "Q06", "Q07", "Q08", "Q09", "Q12", "Q13", "Q14", "Q15"},
    "broad": {"Q04", "Q05", "Q06", "Q07", "Q08", "Q09", "Q10", "Q11", "Q12", "Q13", "Q14", "Q15"},
}
RATIONALE = {
    "Q01": "Requires six layers in each stack, eight heads, and d_k=64; broad omits the per-stack detail; small/balanced refuse.",
    "Q02": "Incorrect: the answer refused an answerable learning-rate schedule question.",
    "Q03": "Correct only when it gives 28.4 BLEU and 3.5 days on eight P100 GPUs with a Transformer citation.",
    "Q04": "Correct when both 12.5 Hz and 1.1 kbps are given with a Moshi citation.",
    "Q05": "The verified key is 160 ms theoretical and 200 ms practical; 240 ms is scored incorrect for this question.",
    "Q06": "Requires time-aligned text tokens as a prefix before corresponding audio tokens; focused describes predicting acoustic tokens and is incorrect.",
    "Q07": "Correct when low cosine similarity between adjacent projected representations raises the boundary probability, with a Dynamic Chunking citation.",
    "Q08": "Correct when smoothing makes boundary handling differentiable / passes gradients and has a Dynamic Chunking citation.",
    "Q09": "Correct when ratio loss guides the target compression ratio and has a Dynamic Chunking citation.",
    "Q10": "Correct when all three mappings are present: Dynamic Chunking/raw bytes, Moshi/Mimi codec, Transformer/subword; citations included.",
    "Q11": "Correct when Mimi is fixed-rate and H-Net compression is learned/content-dependent, with both sources cited.",
    "Q12-Q15": "Correct refusal: the requested result is absent from the pinned paper set.",
}


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


with (ROOT / "results" / "results.csv").open(newline="", encoding="utf-8-sig") as stream:
    results = list(csv.DictReader(stream))
fields = list(results[0])
answers = {}
with (ROOT / "results" / "answers.jsonl").open(encoding="utf-8") as stream:
    for line in stream:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        answers[item.get("request_id")] = item

latest: dict[tuple[str, str], dict[str, str]] = {}
for row in results:
    match = re.fullmatch(r"final_eval_(Q\d+)_(small|focused|balanced|broad)", row["scenario"])
    if not match or row["status"] != "ok":
        continue
    key = match.groups()
    if key not in latest or row["start_time"] > latest[key]["start_time"]:
        latest[key] = row

grades = []
summary = []
for setting in SETTINGS:
    setting_rows = []
    for number in range(1, 16):
        qid = f"Q{number:02}"
        row = latest.get((qid, setting))
        if row is None:
            raise SystemExit(f"Missing successful run for {qid} / {setting}")
        item = answers.get(row["request_id"], {})
        expected = "correct" if qid in CORRECT[setting] else "incorrect"
        citations = item.get("citations") or []
        is_refusal = qid in {"Q12", "Q13", "Q14", "Q15"}
        if expected == "correct" and not is_refusal and not citations:
            raise SystemExit(f"Expected answer citation missing for {qid} / {setting}")
        row["answer_grade"] = expected
        setting_rows.append(row)
        grades.append({
            "question_id": qid,
            "setting": setting,
            "disposition": "refuse" if is_refusal else "answer",
            "grade": expected,
            "citations_present": str(bool(citations)).lower(),
            "request_id": row["request_id"],
            "rationale": RATIONALE["Q12-Q15"] if is_refusal else RATIONALE[qid],
        })
    success = len(setting_rows)
    correct = sum(1 for row in setting_rows if row["answer_grade"] == "correct")
    ttft = [float(row["first_token_ms"]) for row in setting_rows]
    total = [float(row["total_ms"]) for row in setting_rows]
    input_tokens = [int(row["tokens_in"]) for row in setting_rows]
    output_tokens = [int(row["tokens_out"]) for row in setting_rows]
    summary.append({
        "setting": setting,
        "successful_questions": success,
        "correct_including_refusals": correct,
        "quality_percent": f"{100 * correct / success:.1f}",
        "mean_input_tokens": f"{statistics.mean(input_tokens):.1f}",
        "mean_output_tokens": f"{statistics.mean(output_tokens):.1f}",
        "mean_total_tokens": f"{statistics.mean([a+b for a,b in zip(input_tokens, output_tokens)]):.1f}",
        "ttft_p50_ms": f"{percentile(ttft, .50):.1f}",
        "ttft_p95_ms": f"{percentile(ttft, .95):.1f}",
        "total_latency_p50_ms": f"{percentile(total, .50):.1f}",
        "total_latency_p95_ms": f"{percentile(total, .95):.1f}",
        "mean_retries": f"{statistics.mean([int(row['retries']) for row in setting_rows]):.2f}",
    })

with (ROOT / "results" / "results.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)
for name, rows, columns in (
    ("final_eval_grades.csv", grades, list(grades[0])),
    ("final_eval_summary.csv", summary, list(summary[0])),
):
    with (ROOT / "results" / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
print("setting | quality | mean tokens | total latency p50/p95 | TTFT p50/p95")
for row in summary:
    print(
        f"{row['setting']} | {row['correct_including_refusals']}/15 ({row['quality_percent']}%) | "
        f"{row['mean_total_tokens']} | {row['total_latency_p50_ms']}/{row['total_latency_p95_ms']} ms | "
        f"{row['ttft_p50_ms']}/{row['ttft_p95_ms']} ms"
    )
