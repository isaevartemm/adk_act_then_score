"""Command-line entry point for standalone WebArena evaluation.

Usage
-----
# Evaluate a single trajectory against a config file:
python -m standalone_eval.webarena.run_eval \
    --trajectory  trajectory____eval___session___..._125.json \
    --config      config_files/125.json

# Or resolve config from a directory of per-task JSON files:
python -m standalone_eval.webarena.run_eval \
    --trajectory  trajectory____eval___session___..._125.json \
    --config-dir  config_files \
    --task-id     125

Programmatic usage
------------------
    from standalone_eval.webarena import WebArenaEvaluator

    evaluator = WebArenaEvaluator()
    score = evaluator.evaluate("my_trajectory.json", "config.json")
    print("score:", score)

Verbose logging (optional)
--------------------------
CLI: pass ``--verbose`` to print comparison details to stderr.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .evaluators import evaluator_router
from .task_config import task_config_path
from .trajectory_loader import open_trajectory


def _configure_verbose_logging() -> None:
    """Enable INFO logs from evaluators on stderr (idempotent for repeated calls)."""
    elog = logging.getLogger("standalone_eval.webarena.evaluators")
    elog.setLevel(logging.INFO)
    if elog.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[verbose] %(message)s"))
    elog.addHandler(handler)
    elog.propagate = False


def run(trajectory_path: str, config_path: str, *, verbose: bool = False) -> float:
    """Evaluate *trajectory_path* against *config_path* and return the score."""
    if verbose:
        _configure_verbose_logging()
    with open_trajectory(trajectory_path) as (trajectory, page):
        evaluator = evaluator_router(config_path)
        score = evaluator(
            trajectory=trajectory,
            config_file=config_path,
            page=page,
            client=None,
        )
    return score


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a webarena-style trajectory JSON."
    )
    parser.add_argument(
        "--trajectory", required=True, help="Path to the trajectory JSON file."
    )

    config_group = parser.add_mutually_exclusive_group(required=True)
    config_group.add_argument(
        "--config",
        help="Path to a webarena task config JSON file.",
    )
    config_group.add_argument(
        "--config-dir",
        help="Directory containing <task_id>.json; use with --task-id.",
    )

    parser.add_argument(
        "--task-id",
        dest="task_id",
        type=int,
        help="Task ID; required with --config-dir (selects <task-id>.json).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log evaluator steps (string/url/html comparisons) to stderr.",
    )

    args = parser.parse_args(argv)

    if args.config:
        if args.task_id is not None:
            parser.error("--task-id must not be used together with --config")
        config_path = args.config
    else:
        if args.task_id is None:
            parser.error("--task-id is required when using --config-dir")
        config_path = str(task_config_path(Path(args.config_dir), args.task_id))

    score = run(args.trajectory, config_path, verbose=args.verbose)
    print(f"Score: {score}")


if __name__ == "__main__":
    main()
