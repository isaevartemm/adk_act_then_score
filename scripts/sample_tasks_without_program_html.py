#!/usr/bin/env python3
"""Pick random task IDs from config_files/, excluding program_html eval types."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _eligible_task_ids(config_dir: Path) -> list[int]:
    ids: list[int] = []
    for path in config_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        eval_types = data.get("eval") or {}
        types = eval_types.get("eval_types") or []
        if "program_html" in types:
            continue
        tid = data.get("task_id")
        if tid is None:
            tid = int(path.stem)
        ids.append(int(tid))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=20,
        help="number of tasks to sample (default: 20)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=_repo_root() / "config_files",
        help="directory of per-task JSON configs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional RNG seed for reproducible samples",
    )
    args = parser.parse_args()

    config_dir = args.config_dir.resolve()
    if not config_dir.is_dir():
        print(f"Not a directory: {config_dir}", file=sys.stderr)
        sys.exit(1)

    pool = _eligible_task_ids(config_dir)
    if args.count > len(pool):
        print(
            f"Need {args.count} tasks but only {len(pool)} exclude program_html.",
            file=sys.stderr,
        )
        sys.exit(1)

    rng = random.Random(args.seed)
    chosen = rng.sample(pool, args.count)
    chosen.sort()
    print(chosen)


if __name__ == "__main__":
    main()
