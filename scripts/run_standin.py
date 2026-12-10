"""Start the configurable local model-service stand-in."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.standin import StandInConfig, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--rpm", type=int, default=30)
    parser.add_argument("--rpd", type=int, default=1000)
    parser.add_argument("--tpm", type=int, default=8000)
    parser.add_argument("--tpd", type=int, default=200000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--base-latency-ms", type=int, default=350)
    parser.add_argument("--load-delay-ms", type=int, default=75)
    parser.add_argument("--chunk-delay-ms", type=int, default=20)
    parser.add_argument("--failure-probability", type=float, default=0.0)
    parser.add_argument("--slow-probability", type=float, default=0.0)
    parser.add_argument("--slow-multiplier", type=float, default=3.0)
    parser.add_argument("--initial-requests-today", type=int, default=0)
    parser.add_argument("--initial-tokens-today", type=int, default=0)
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Install dependencies first with: python -m pip install -e .") from exc

    config = StandInConfig(
        rpm=args.rpm,
        rpd=args.rpd,
        tpm=args.tpm,
        tpd=args.tpd,
        concurrency=args.concurrency,
        base_latency_ms=args.base_latency_ms,
        load_delay_ms=args.load_delay_ms,
        chunk_delay_ms=args.chunk_delay_ms,
        failure_probability=args.failure_probability,
        slow_success_probability=args.slow_probability,
        slow_success_multiplier=args.slow_multiplier,
        initial_requests_today=args.initial_requests_today,
        initial_tokens_today=args.initial_tokens_today,
    )
    uvicorn.run(create_app(config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
