#!/usr/bin/env python3
"""
Run standalone_eval over every test case in eval_sets/test_cases/
against its matching trajectory in eval_sets/trajectories/.

Usage (from repo root):
    python scripts/run_test_cases_eval.py
    python scripts/run_test_cases_eval.py --cases-dir eval_sets/test_na_20_cases
    python scripts/run_test_cases_eval.py --cases-dir eval_sets/test_na_20_cases --traj-dir eval_sets/trajectories

The script matches trajectories by the task_id suffix in the filename,
e.g.  trajectory____eval___session___<uuid>_788.json  →  task_id 788.
If multiple trajectories exist for the same task_id the newest is used.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

# Allow running from any cwd by adding the repo root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from standalone_eval import evaluator_router
from standalone_eval.trajectory_loader import open_trajectory

_DEFAULT_TRAJ_DIR  = REPO_ROOT / "eval_sets" / "trajectories"
_DEFAULT_CASES_DIR = REPO_ROOT / "eval_sets" / "test_cases"


def find_trajectory(task_id: int | str, traj_dir: Path) -> Path | None:
    """Return the most-recently-modified trajectory for *task_id*, or None."""
    candidates = sorted(
        traj_dir.glob(f"trajectory_*_{task_id}.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def evaluate_one(cfg_path: Path, traj_path: Path) -> float | str:
    """Run standalone eval and return the score (float) or an error string."""
    try:
        with open_trajectory(traj_path) as (trajectory, page):
            evaluator = evaluator_router(cfg_path)
            score = evaluator(
                trajectory=trajectory,
                config_file=cfg_path,
                page=page,
                client=None,
            )
        return score
    except Exception as exc:
        return f"ERROR: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate trajectories against webarena-style config files."
    )
    parser.add_argument(
        "--cases-dir",
        default=str(_DEFAULT_CASES_DIR),
        help="Directory containing task config JSON files (default: eval_sets/test_cases).",
    )
    parser.add_argument(
        "--traj-dir",
        default=str(_DEFAULT_TRAJ_DIR),
        help="Directory containing trajectory JSON files (default: eval_sets/trajectories).",
    )
    args = parser.parse_args()

    cases_dir = Path(args.cases_dir)
    traj_dir  = Path(args.traj_dir)

    configs = sorted(cases_dir.glob("[0-9]*.json"))
    if not configs:
        print(f"No test-case configs found in {cases_dir}")
        return

    col_w = 52
    print(f"\n{'Config':<{col_w}} {'task_id':>8}  {'Score / Status'}")
    print("-" * (col_w + 30))

    total = passed = 0
    for cfg in configs:
        try:
            task_id = json.loads(cfg.read_text())["task_id"]
        except Exception as exc:
            print(f"{cfg.name:<{col_w}} {'?':>8}  ERROR reading config: {exc}")
            continue

        traj = find_trajectory(task_id, traj_dir)
        if traj is None:
            print(f"{cfg.name:<{col_w}} {task_id:>8}  SKIP — no trajectory found")
            continue

        result = evaluate_one(cfg, traj)
        total += 1
        if isinstance(result, float) and result == 1.0:
            passed += 1
        status = f"{result:.1f}" if isinstance(result, float) else result
        print(f"{cfg.name:<{col_w}} {task_id:>8}  {status}")

    if total:
        print("-" * (col_w + 30))
        print(f"{'TOTAL':<{col_w}} {passed}/{total} passed ({100*passed//total}%)")


if __name__ == "__main__":
    main()
