"""Smoke tests for the starter repository's required structure."""

import csv
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProjectSkeletonTests(unittest.TestCase):
    def test_project_metadata_is_valid(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as config_file:
            config = tomllib.load(config_file)

        self.assertEqual(config["project"]["name"], "the-relay")
        self.assertEqual(config["project"]["requires-python"], ">=3.11")

    def test_results_schema_matches_assignment_fields(self) -> None:
        with (ROOT / "results" / "results_schema.csv").open(
            newline="", encoding="utf-8"
        ) as schema_file:
            columns = next(csv.reader(schema_file))

        self.assertEqual(
            columns,
            [
                "request_id",
                "scenario",
                "source",
                "start_time",
                "first_token_ms",
                "total_ms",
                "status",
                "retries",
                "tokens_in",
                "tokens_out",
                "retrieval_setting",
                "answer_grade",
            ],
        )

    def test_api_key_is_configured_outside_source(self) -> None:
        ignore_rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        example = (ROOT / ".env.example").read_text(encoding="utf-8")

        self.assertIn(".env", ignore_rules)
        self.assertIn("GROQ_API_KEY=", example)

    def test_package_imports(self) -> None:
        import sys

        sys.path.insert(0, str(ROOT / "src"))
        try:
            import relay
        finally:
            sys.path.pop(0)

        self.assertIn("The Relay", relay.__doc__ or "")


if __name__ == "__main__":
    unittest.main()
