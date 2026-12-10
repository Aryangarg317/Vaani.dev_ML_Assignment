"""Run five paced or concurrent load shapes against the local stand-in."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import socket
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.results import ResultLogger
from relay.standin import StandInConfig, create_app


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def summarize_logged_rows(name: str, rows: list[dict[str, str]]) -> dict[str, str]:
    successes = [row for row in rows if row["status"] == "ok"]
    first_tokens = [int(row["first_token_ms"]) for row in successes if row["first_token_ms"]]
    total_times = [int(row["total_ms"]) for row in successes]
    tokens = [
        int(row["tokens_in"]) + int(row["tokens_out"])
        for row in successes
        if row["tokens_in"] and row["tokens_out"]
    ]
    count = len(rows)
    ends = [
        datetime.fromisoformat(row["start_time"])
        + __import__("datetime").timedelta(milliseconds=int(row["total_ms"]))
        for row in rows
    ]
    starts = [datetime.fromisoformat(row["start_time"]) for row in rows]
    duration = max(0.001, (max(ends) - min(starts)).total_seconds()) if rows else 0
    return {
        "scenario": name,
        "source": "stand-in",
        "requests": str(count),
        "duration_s": f"{duration:.2f}",
        "offered_rate_per_min": f"{count * 60 / duration:.1f}" if count > 1 else "not meaningful for one request",
        "first_token_p50_ms": str(statistics.median(first_tokens)) if first_tokens else "not measured",
        "first_token_p95_ms": str(percentile(first_tokens, 0.95) or "not measured"),
        "total_p50_ms": str(statistics.median(total_times)) if total_times else "not measured",
        "total_p95_ms": str(percentile(total_times, 0.95) or "not measured"),
        "succeeded_pct": f"{100 * len(successes) / count:.1f}" if count else "0.0",
        "rate_limited_pct": f"{100 * sum(row['status'] == 'rate_limited' for row in rows) / count:.1f}" if count else "0.0",
        "timed_out_or_error_pct": f"{100 * sum(row['status'] in {'timeout', 'error'} for row in rows) / count:.1f}" if count else "0.0",
        "retries_per_request": f"{sum(int(row['retries']) for row in rows) / count:.2f}" if count else "0.00",
        "peak_queue": "0 (serialized requests)" if name == "steady" else "not measured",
        "tokens_per_answer": str(round(statistics.mean(tokens))) if tokens else "not measured",
    }


async def run_scenario(
    name: str,
    *,
    request_count: int,
    concurrency: int,
    rpm: int = 30,
    initial_requests_today: int = 0,
    spacing_seconds: float = 0.0,
    base_latency_ms: int = 765,
    chunk_delay_ms: int = 85,
    load_delay_ms: int = 75,
) -> dict[str, str]:
    import httpx
    import uvicorn

    config = StandInConfig(
        rpm=rpm,
        rpd=1_000,
        tpm=8_000,
        tpd=200_000,
        concurrency=4,
        base_latency_ms=base_latency_ms,
        chunk_delay_ms=chunk_delay_ms,
        load_delay_ms=load_delay_ms,
        failure_probability=0,
        slow_success_probability=0.05,
        slow_success_multiplier=2.16,
        seed=17,
        initial_requests_today=initial_requests_today,
    )
    app = create_app(config)
    listen_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listen_socket.bind(("127.0.0.1", 0))
    listen_socket.listen()
    listen_socket.setblocking(False)
    port = listen_socket.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    server_task = asyncio.create_task(server.serve(sockets=[listen_socket]))
    for _ in range(100):
        if server.started:
            break
        if server_task.done():
            await server_task
        await asyncio.sleep(0.05)
    if not server.started:
        server.should_exit = True
        await server_task
        raise RuntimeError("Stand-in server did not start")

    logger = ResultLogger(ROOT / "results" / "results.csv")
    endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
    client = httpx.AsyncClient(timeout=45)
    semaphore = asyncio.Semaphore(concurrency)
    begin = perf_counter()

    async def send_one(index: int) -> None:
        async with semaphore:
            request_id = str(uuid4())
            start_wall = datetime.now(UTC).isoformat()
            started = perf_counter()
            first_token_ms: int | str = ""
            tokens_in: int | str = ""
            tokens_out: int | str = ""
            status = "ok"
            payload = {
                "model": "stand-in",
                "stream": True,
                "messages": [{"role": "user", "content": "brief load probe"}],
            }
            try:
                async with client.stream("POST", endpoint, json=payload) as response:
                    if response.status_code == 429:
                        status = "rate_limited"
                        await response.aread()
                    elif response.status_code >= 400:
                        status = "error"
                        await response.aread()
                    else:
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if not data or data == "[DONE]":
                                continue
                            try:
                                event = json.loads(data)
                            except json.JSONDecodeError:
                                continue
                            usage = event.get("usage") or {}
                            if usage:
                                tokens_in = usage.get("prompt_tokens", "")
                                tokens_out = usage.get("completion_tokens", "")
                            choices = event.get("choices") or []
                            if (
                                choices
                                and (choices[0].get("delta") or {}).get("content")
                                and first_token_ms == ""
                            ):
                                first_token_ms = int((perf_counter() - started) * 1000)
            except (httpx.HTTPError, TimeoutError):
                status = "timeout"

            logger.append(
                {
                    "request_id": request_id,
                    "scenario": name,
                    "source": "stand-in",
                    "start_time": start_wall,
                    "first_token_ms": first_token_ms,
                    "total_ms": int((perf_counter() - started) * 1000),
                    "status": status,
                    "retries": 0,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "retrieval_setting": "n/a",
                    "answer_grade": "",
                }
            )

    async def submit_all() -> None:
        tasks = []
        for index in range(request_count):
            tasks.append(asyncio.create_task(send_one(index)))
            if spacing_seconds and index + 1 < request_count:
                await asyncio.sleep(spacing_seconds)
        await asyncio.gather(*tasks)

    try:
        await submit_all()
        duration = perf_counter() - begin
        async with httpx.AsyncClient(timeout=5) as metrics_client:
            metrics_response = await metrics_client.get(f"http://127.0.0.1:{port}/metrics")
            metrics = metrics_response.json()
    finally:
        await client.aclose()
        server.should_exit = True
        await server_task

    with (ROOT / "results" / "results.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["scenario"] == name]
    successes = [row for row in rows if row["status"] == "ok"]
    first_tokens = [int(row["first_token_ms"]) for row in successes if row["first_token_ms"]]
    total_times = [int(row["total_ms"]) for row in successes]
    mean_tokens = [
        int(row["tokens_in"]) + int(row["tokens_out"])
        for row in successes
        if row["tokens_in"] and row["tokens_out"]
    ]
    count = len(rows)
    return {
        "scenario": name,
        "source": "stand-in",
        "requests": str(count),
        "duration_s": f"{duration:.2f}",
        "offered_rate_per_min": f"{count * 60 / duration:.1f}" if duration else "0",
        "first_token_p50_ms": str(statistics.median(first_tokens)) if first_tokens else "not measured",
        "first_token_p95_ms": str(percentile(first_tokens, 0.95) or "not measured"),
        "total_p50_ms": str(statistics.median(total_times)) if total_times else "not measured",
        "total_p95_ms": str(percentile(total_times, 0.95) or "not measured"),
        "succeeded_pct": f"{100 * len(successes) / count:.1f}" if count else "0.0",
        "rate_limited_pct": f"{100 * sum(row['status'] == 'rate_limited' for row in rows) / count:.1f}" if count else "0.0",
        "timed_out_or_error_pct": f"{100 * sum(row['status'] in {'timeout', 'error'} for row in rows) / count:.1f}" if count else "0.0",
        "retries_per_request": f"{sum(int(row['retries']) for row in rows) / count:.2f}" if count else "0.00",
        "peak_queue": str(metrics.get("peak_queue", "not measured")),
        "tokens_per_answer": str(round(statistics.mean(mean_tokens))) if mean_tokens else "not measured",
    }


async def run_all(selected: set[str] | None = None) -> list[dict[str, str]]:
    # Calibrated base/stream timing uses the median and p95 observed from the 26 real rows.
    scenarios = [
        ("steady", 6, 1, 30, 0, 2.0),
        ("burst", 12, 12, 30, 0, 0.0),
        ("sustained_overload", 36, 36, 30, 0, 0.0),
        ("per_minute_limit_halved", 20, 20, 15, 0, 0.0),
        ("daily_budget_exhausted", 1, 1, 30, 1_000, 0.0),
    ]
    summary = []
    for name, count, concurrency, rpm, daily_initial, spacing in scenarios:
        if selected is not None and name not in selected:
            continue
        row = await run_scenario(
            name,
            request_count=count,
            concurrency=concurrency,
            rpm=rpm,
            initial_requests_today=daily_initial,
            spacing_seconds=spacing,
        )
        summary.append(row)
        print(
            f"{name}: n={row['requests']}, {row['succeeded_pct']}% ok, "
            f"{row['rate_limited_pct']}% limited, "
            f"ttft p50/p95={row['first_token_p50_ms']}/{row['first_token_p95_ms']} ms, "
            f"total p50/p95={row['total_p50_ms']}/{row['total_p95_ms']} ms, "
            f"peak_queue={row['peak_queue']}"
        )
    logged_names = {row["scenario"] for row in summary}
    with (ROOT / "results" / "results.csv").open(newline="", encoding="utf-8") as source:
        raw_rows = list(csv.DictReader(source))
    for name, *_ in scenarios:
        if name not in logged_names:
            prior = [row for row in raw_rows if row["scenario"] == name]
            if prior:
                row = summarize_logged_rows(name, prior)
                summary.append(row)
                print(
                    f"{name}: summarized {row['requests']} previously logged requests"
                )
    order = {name: index for index, (name, *_rest) in enumerate(scenarios)}
    summary.sort(key=lambda row: order[row["scenario"]])
    output = ROOT / "results" / "load_scenario_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote summary to {output}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[
            "steady",
            "burst",
            "sustained_overload",
            "per_minute_limit_halved",
            "daily_budget_exhausted",
        ],
    )
    args = parser.parse_args()
    asyncio.run(run_all(set(args.only) if args.only else None))


if __name__ == "__main__":
    main()
