#!/usr/bin/env python
"""Copy this code-only upgrade into an existing DeepDCR checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

COPY_NAMES = [
    "deepdcr_pericare",
    "tests",
    "scripts",
    "docs",
    ".github",
    "README.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "PRIVACY.md",
    "CHANGELOG_PERICARE.md",
    "PATCH_MANIFEST.json",
    "UPGRADE_INSTRUCTIONS.md",
    "requirements-pericare.txt",
    "pyproject.toml",
    ".gitignore",
]

COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", help="Existing DeepDCR repository checkout")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = Path(__file__).resolve().parents[1]
    target = Path(args.repo_root).resolve()
    if not (target / "DeepDCR_classification").exists() or not (
        target / "DeepDCR_segmentation"
    ).exists():
        raise SystemExit("Target does not look like a DeepDCR checkout")

    for name in COPY_NAMES:
        src = source / name
        dst = target / name
        if dst.exists() and not args.force:
            if dst.is_dir() and name in {"scripts", "docs", ".github", "tests"}:
                shutil.copytree(src, dst, dirs_exist_ok=True, ignore=COPY_IGNORE)
                continue
            raise SystemExit(f"Refusing to overwrite {dst}; use --force")
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=COPY_IGNORE)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    print(f"Applied DeepDCR-PeriCare code-only upgrade to: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
