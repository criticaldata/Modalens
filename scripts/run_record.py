#!/usr/bin/env python3
"""Write a schema-compliant run.json around a real run (CONTRIBUTING.md §10).

CONTRIBUTING's lifecycle is: write the record with status="running" BEFORE the GPU work,
then on exit capture the environment, metrics and artifact hashes and set status. Doing it
afterwards from memory is how records end up with reconstructed timestamps and missing
commands -- and `schemas/run.schema.json` requires started_at, finished_at, git_commit,
command and artifacts, none of which are recoverable once the job has exited.

    # before the work
    python scripts/run_record.py start --dir results/vqa-rad/<run_id> \
        --task "..." --command .venv/bin/python scripts/foo.py --flag

    # after it
    python scripts/run_record.py finish --dir results/vqa-rad/<run_id> \
        --status completed --metrics outputs/foo/summary.json \
        --artifact stores/foo.npz:not-committed

Run IDs are immutable (CONTRIBUTING.md "Run identifiers"): a re-run gets a NEW id and points
at what it replaces via --supersedes, rather than overwriting the old record in place.
"""
import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_REQUIRED = ["schema_version", "run_id", "status", "task", "started_at", "finished_at",
                   "git_commit", "command", "model", "method", "dataset", "environment",
                   "artifacts", "metrics", "limitations"]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_txt(path, header):
    import numpy
    lines = [f"# {header}", platform.platform(), f"Python {platform.python_version()}",
             f"numpy=={numpy.__version__}"]
    for mod in ("torch", "transformers"):
        try:
            lines.append(f"{mod}=={__import__(mod).__version__}")
        except ImportError:
            pass
    with suppress(ImportError, RuntimeError):
        import torch

        if torch.cuda.is_available():
            lines.insert(1, torch.cuda.get_device_name(0))
    path.write_text("\n".join(lines) + "\n")
    return lines


def cmd_start(args):
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "run_id": d.name,
        "status": "running",
        "task": args.task,
        "started_at": utc_now(),
        "finished_at": None,
        # the box copy is a plain rsync, not a git checkout, so rev-parse fails there.
        # The caller passes the commit whose code was synced rather than recording "unknown".
        "git_commit": args.git_commit or git_commit(),
        "command": shlex.split(args.command),
        "model": json.loads(args.model) if args.model else {},
        "method": json.loads(args.method) if args.method else {},
        "dataset": json.loads(args.dataset) if args.dataset else {},
        "environment": {"hardware": args.hardware, "capture_file": "environment.txt"},
        "artifacts": [],
        "metrics": {},
        "limitations": [],
    }
    if args.supersedes:
        record["supersedes"] = args.supersedes
    (d / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"started {d.name} at {record['started_at']}")


def cmd_finish(args):
    d = Path(args.dir)
    record = json.loads((d / "run.json").read_text())
    record["status"] = args.status
    record["finished_at"] = utc_now()

    if args.metrics:
        metrics = json.loads(Path(args.metrics).read_text())
        (d / "metrics").mkdir(exist_ok=True)
        (d / "metrics" / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
        record["metrics"] = metrics
    if args.limitation:
        record["limitations"] = list(args.limitation)

    artifacts = []
    for spec in args.artifact or []:
        path, _, committed = spec.partition(":")
        p = Path(path)
        entry = {"path": path, "committed": committed == "committed"}
        if p.exists():
            entry["size_bytes"] = p.stat().st_size
            entry["sha256"] = sha256(p)
        else:
            entry["note"] = "not present at record time"
        artifacts.append(entry)
    for f in sorted((d / "metrics").glob("*.json")) if (d / "metrics").is_dir() else []:
        artifacts.append({"path": str(f.relative_to(d)), "committed": True,
                          "size_bytes": f.stat().st_size, "sha256": sha256(f)})
    record["artifacts"] = artifacts

    environment_txt(d / "environment.txt", record["task"])
    (d / "run.json").write_text(json.dumps(record, indent=2) + "\n")

    missing = [k for k in SCHEMA_REQUIRED if k not in record]
    if missing:
        raise SystemExit(f"run.json is missing schema-required fields: {missing}")

    files = ["run.json", "environment.txt"] + [str(f.relative_to(d))
                                               for f in sorted((d / "metrics").glob("*.json"))]
    digests = [f"{sha256(d / f)}  {f}" for f in files]
    (d / "checksums.sha256").write_text("\n".join(digests) + "\n")
    print(f"finished {d.name} ({args.status}) at {record['finished_at']}; "
          f"{len(artifacts)} artifacts, checksums written")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("start", help="write run.json with status=running BEFORE the work")
    s.add_argument("--dir", required=True)
    s.add_argument("--task", required=True)
    s.add_argument("--command", required=True,
                   help="the full command as ONE string; shlex-split into a list. "
                        "Passing it as separate argv makes argparse swallow leading-dash "
                        "args like '-m'.")
    s.add_argument("--model", help="JSON object")
    s.add_argument("--method", help="JSON object")
    s.add_argument("--dataset", help="JSON object")
    s.add_argument("--hardware", default="brev H100 (GPU 7, leased) on mit-critical-data-1")
    s.add_argument("--git-commit", dest="git_commit",
                   help="commit whose code is running; required where the working copy "
                        "is not a git checkout (the GPU box is an rsync target)")
    s.add_argument("--supersedes", help="run_id this replaces; IDs are immutable")
    s.set_defaults(func=cmd_start)

    f = sub.add_parser("finish", help="capture metrics/artifacts/env and set status")
    f.add_argument("--dir", required=True)
    f.add_argument("--status", choices=["completed", "failed"], required=True)
    f.add_argument("--metrics", help="path to a summary.json to fold in")
    f.add_argument("--artifact", action="append", help="path:committed|not-committed")
    f.add_argument("--limitation", action="append")
    f.set_defaults(func=cmd_finish)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
