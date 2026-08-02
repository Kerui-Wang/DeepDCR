#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
from pathlib import Path


FORBIDDEN_SUFFIXES = {
    ".dcm",
    ".nii",
    ".nrrd",
    ".mha",
    ".mhd",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".h5",
    ".hdf5",
    ".pkl",
    ".joblib",
    ".sav",
    ".npz",
    ".npy",
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".parquet",
    ".feather",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".safetensors",
    ".bin",
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
}
FORBIDDEN_DIRECTORY_NAMES = {
    "patient",
    "patients",
    "case_packets",
    "weights",
    "checkpoints",
    "outputs",
    "uploads",
    "logs",
}
EXCLUDED_DIRECTORY_NAMES = {
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    ".venv",
    "venv",
    "build",
    "dist",
    "deepdcr_pericare.egg-info",
}
ALLOWED_DATA_FIXTURES = {
    Path("examples/synthetic_case/synthetic_features.csv"),
}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".cff",
}
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(
        r"(?i)(?:api[_-]?key|secret)\s*[:=]\s*['\"][A-Za-z0-9_-]{20,}['\"]"
    ),
]


def _is_excluded(relative: Path) -> bool:
    return any(part.lower() in EXCLUDED_DIRECTORY_NAMES for part in relative.parts)


def scan(root: Path) -> list[str]:
    """Return release-boundary violations for a source tree."""

    errors: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if _is_excluded(relative):
            continue

        lower_directories = {part.lower() for part in relative.parts[:-1]}
        if (
            relative not in ALLOWED_DATA_FIXTURES
            and path.suffix.lower() in FORBIDDEN_SUFFIXES
        ):
            errors.append(f"forbidden file type: {relative.as_posix()}")
        if lower_directories & FORBIDDEN_DIRECTORY_NAMES:
            errors.append(f"forbidden directory: {relative.as_posix()}")
        if path.stat().st_size > 5 * 1024 * 1024:
            errors.append(f"unexpected large file: {relative.as_posix()}")
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    errors.append(f"possible secret: {relative.as_posix()}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail when a public source tree contains data, weights or secrets."
    )
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    errors = scan(root)

    if errors:
        print("PUBLIC RELEASE SCAN FAILED")
        for error in errors:
            print("-", error)
        return 2
    print("PUBLIC RELEASE SCAN PASSED: code-only, no weights/data/secrets detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
