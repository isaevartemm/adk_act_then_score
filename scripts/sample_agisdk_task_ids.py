#!/usr/bin/env python3
"""
Sample random task references from the vendored agisdk (REAL-benchmark) task set.

Mirrors scripts/sample_task_ids.py, but reads the vendored SDK's own task JSON
files (agisdk/src/agisdk/REAL/browsergym/webclones/{v1,v2}/tasks/*.json) instead
of config_files/, and filters by difficulty ("easy" / "medium" / "hard") and
website (e.g. "dashdish").

Usage:
    python scripts/sample_agisdk_task_ids.py --difficulty easy --sample-size 10
    python scripts/sample_agisdk_task_ids.py --version v2 --website omnizon --sample-size 5
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from standalone_eval.agisdk.vendor import ensure_agisdk_importable  # noqa: E402

ensure_agisdk_importable()
from agisdk.REAL.browsergym.webclones.task_config import (  # noqa: E402
    VERSION_DIRS,
)


def iter_task_jsons(version: str):
    tasks_dir = Path(VERSION_DIRS[version]) / "tasks"
    for path in sorted(tasks_dir.glob("*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                yield path, json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read {path}: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample random agisdk/REAL-benchmark task references."
    )
    parser.add_argument(
        "--version",
        choices=sorted(VERSION_DIRS.keys()),
        default="v1",
        help="Task set version (default: v1; v1 is the only version with 'easy' tasks in the vendored snapshot).",
    )
    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default=None,
        help="Only sample tasks with this difficulty (default: any).",
    )
    parser.add_argument(
        "--website",
        type=str,
        default=None,
        help="Only sample tasks for this website id, e.g. 'dashdish', 'omnizon' (default: any).",
    )
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-impossible",
        action="store_true",
        default=True,
        help="Skip tasks marked 'possible': false (default: True).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output txt file (default: eval_sets/sample_<n>_<difficulty|any>_agisdk_task_ids.txt).",
    )
    args = parser.parse_args()

    candidates = []
    for path, data in iter_task_jsons(args.version):
        if args.exclude_impossible and data.get("possible") is False:
            continue
        if args.difficulty and data.get("difficulty") != args.difficulty:
            continue
        website_id = (data.get("website") or {}).get("id")
        if args.website and website_id != args.website:
            continue
        task_ref = f"{args.version}.{data.get('id', path.stem)}"
        candidates.append((task_ref, data.get("difficulty", ""), website_id or ""))

    print(f"Found {len(candidates)} matching task(s) under {args.version}/tasks.")
    if not candidates:
        return 1

    rng = random.Random(args.seed)
    sampled = rng.sample(candidates, min(args.sample_size, len(candidates)))
    sampled = sorted(sampled)

    output = args.output or (
        f"eval_sets/sample_{len(sampled)}_{args.difficulty or 'any'}_agisdk_task_ids.txt"
    )
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"seed={args.seed}\n")
        f.write(f"version={args.version}\n")
        f.write(f"difficulty={args.difficulty or 'any'}\n")
        f.write(f"website={args.website or 'any'}\n")
        f.write(f"sample_size={len(sampled)}\n")
        f.write("task_ids:\n")
        for task_ref, difficulty, website_id in sampled:
            f.write(f"{task_ref}\n")

    print(f"Saved {len(sampled)} task ref(s) -> {out_path}")
    for task_ref, difficulty, website_id in sampled:
        print(f"  {task_ref}  (difficulty={difficulty}, website={website_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
