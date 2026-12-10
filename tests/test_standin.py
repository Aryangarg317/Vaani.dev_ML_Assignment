"""Pure offline checks for the stand-in's quota rules and SSE format."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relay.standin import LimitHit, StandInConfig, StandInLimiter, _sse_usage


class StandInTests(unittest.TestCase):
    def test_minute_request_limit_returns_retryable_scope(self) -> None:
        limiter = StandInLimiter(StandInConfig(rpm=1, rpd=10, tpm=100, tpd=1000))
        limiter.admit(10)
        with self.assertRaises(LimitHit) as caught:
            limiter.admit(10)
        self.assertEqual(caught.exception.scope, "minute")
        self.assertGreaterEqual(caught.exception.retry_after, 1)

    def test_exhausted_daily_request_budget_is_reported(self) -> None:
        limiter = StandInLimiter(StandInConfig(rpd=1, initial_requests_today=1, tpd=1000))
        with self.assertRaises(LimitHit) as caught:
            limiter.admit(1)
        self.assertEqual(caught.exception.scope, "daily")

    def test_stream_usage_event_is_openai_shaped(self) -> None:
        self.assertIn('"prompt_tokens": 11', _sse_usage(11, 4))
        self.assertIn('"completion_tokens": 4', _sse_usage(11, 4))


if __name__ == "__main__":
    unittest.main()
