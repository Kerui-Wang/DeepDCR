#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from deepdcr_pericare.release_scan import scan


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail when a public source tree contains data, weights or secrets."
    )
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    errors = scan(Path(args.root))

    if errors:
        print("PUBLIC RELEASE SCAN FAILED")
        for error in errors:
            print("-", error)
        return 2
    print("PUBLIC RELEASE SCAN PASSED: code-only, no weights/data/secrets detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
