#!/usr/bin/env python3
"""Stage selected files from the gated ProbMed release.

``snapshot_download`` is convenient for a complete repository, but a gated release with
thousands of small Xet objects can be markedly slower than resolving each requested file to
its signed CDN URL.  This helper keeps the same provenance properties while downloading only
the files in a newline-delimited pattern file.  Each file is written to a private temporary
name and atomically renamed, so an interrupted process leaves resumable complete files rather
than corrupt targets.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url


def read_patterns(path: Path) -> list[str]:
    patterns = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not patterns:
        raise ValueError(f"empty pattern file: {path}")
    if "test/test.json" not in patterns:
        patterns.insert(0, "test/test.json")
    return list(dict.fromkeys(patterns))


def fetch_one(
    filename: str,
    *,
    repo_id: str,
    revision: str,
    local_dir: Path,
    token: str,
    attempts: int = 5,
) -> str:
    target = local_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        return "skipped"

    resolve_url = hf_hub_url(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=revision,
    )
    auth = {"Authorization": f"Bearer {token}"}
    for attempt in range(1, attempts + 1):
        try:
            with requests.Session() as session:
                response = session.get(
                    resolve_url,
                    headers=auth,
                    allow_redirects=False,
                    stream=False,
                    timeout=(30, 60),
                )
                if response.status_code in {301, 302, 303, 307, 308}:
                    signed_url = response.headers.get("location")
                    response.close()
                    if not signed_url:
                        raise RuntimeError(f"{filename}: redirect without location")
                    response = session.get(
                        signed_url,
                        allow_redirects=True,
                        stream=True,
                        timeout=(30, 300),
                    )
                else:
                    response.close()
                    response = session.get(
                        resolve_url,
                        headers=auth,
                        allow_redirects=True,
                        stream=True,
                        timeout=(30, 300),
                    )
                with response:
                    if response.status_code == 404:
                        raise FileNotFoundError(f"{filename}: HTTP 404")
                    if response.status_code in {401, 403}:
                        raise PermissionError(f"{filename}: HTTP {response.status_code}")
                    response.raise_for_status()
                    temporary = target.with_name(
                        f".{target.name}.part-{os.getpid()}-{threading.get_ident()}"
                    )
                    size = 0
                    try:
                        with temporary.open("wb") as handle:
                            for chunk in response.iter_content(chunk_size=1 << 20):
                                if chunk:
                                    handle.write(chunk)
                                    size += len(chunk)
                            handle.flush()
                            os.fsync(handle.fileno())
                        if size == 0:
                            raise RuntimeError(f"{filename}: empty response")
                        os.replace(temporary, target)
                    finally:
                        if temporary.exists():
                            temporary.unlink()
                    return "downloaded"
        except (FileNotFoundError, PermissionError):
            raise
        except (requests.RequestException, OSError, RuntimeError) as exc:
            if attempt == attempts:
                raise RuntimeError(f"{filename}: failed after {attempts} attempts: {exc}") from exc
            time.sleep(min(30, 2 ** (attempt - 1)))
    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--pattern-file", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--repo-id", default="rippleripple/ProbMed")
    parser.add_argument("--max-workers", type=int, default=32)
    args = parser.parse_args()
    if args.max_workers <= 0:
        raise SystemExit("--max-workers must be positive")
    token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit(f"empty token file: {args.token_file}")
    patterns = read_patterns(args.pattern_file)

    api = HfApi(token=token)
    info = api.repo_info(args.repo_id, repo_type="dataset")
    revision = str(info.sha)
    siblings = {str(item.rfilename) for item in (info.siblings or [])}
    missing = sorted(set(patterns) - siblings)
    if missing:
        raise SystemExit(f"requested files are absent from {args.repo_id}@{revision}: {missing[:5]}")

    args.local_dir.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {
            pool.submit(
                fetch_one,
                filename,
                repo_id=args.repo_id,
                revision=revision,
                local_dir=args.local_dir,
                token=token,
            ): filename
            for filename in patterns
        }
        for future in as_completed(futures):
            filename = futures[future]
            status = future.result()
            counts[status] += 1
            if (counts["downloaded"] + counts["skipped"]) % 100 == 0:
                print(
                    f"progress={counts['downloaded'] + counts['skipped']}/{len(patterns)} "
                    f"downloaded={counts['downloaded']} skipped={counts['skipped']}",
                    flush=True,
                )
    print(f"revision={revision} files={len(patterns)} {counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
