"""Build the shareable project archive while excluding secrets and local caches."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "vaani_assignment_submission.zip"
INCLUDE_DIRS = ("src", "tests", "scripts", "docs", "results", "data")
INCLUDE_FILES = (
    "README.md",
    "pyproject.toml",
    ".gitignore",
    ".env.example",
    "SUBMISSION_STATUS.md",
    "output/pdf/Relay_Final_Report.pdf",
)
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", ".git"}

with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
    for directory in INCLUDE_DIRS:
        for path in (ROOT / directory).rglob("*"):
            if not path.is_file() or EXCLUDED_PARTS.intersection(path.parts):
                continue
            if path.name == ".env" or path.suffix == ".pyc":
                continue
            archive.write(path, path.relative_to(ROOT).as_posix())
    for relative_path in INCLUDE_FILES:
        archive.write(ROOT / relative_path, relative_path)

print(f"Created {ARCHIVE}")
