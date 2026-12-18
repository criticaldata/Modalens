#!/usr/bin/env python3
"""Stage the gated ProbMed release with a resumable, auditable download."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument(
        "--pattern-file",
        type=Path,
        help=(
            "optional newline-delimited list of repository paths to stage; "
            "test/test.json is always included"
        ),
    )
    parser.add_argument("--max-workers", type=int, default=16)
    args = parser.parse_args()
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be positive")
    token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit(f"empty Hugging Face token file: {args.token_file}")
    if args.pattern_file is None:
        allow_patterns = ["test/test.json", "test/probmed/*.png"]
    else:
        allow_patterns = [
            line.strip()
            for line in args.pattern_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not allow_patterns:
            raise SystemExit(f"empty pattern file: {args.pattern_file}")
        if "test/test.json" not in allow_patterns:
            allow_patterns.insert(0, "test/test.json")
    destination = snapshot_download(
        "rippleripple/ProbMed",
        repo_type="dataset",
        local_dir=str(args.local_dir),
        allow_patterns=allow_patterns,
        token=token,
        max_workers=args.max_workers,
    )
    print(f"downloaded={destination}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
