"""Evaluate a single ADK trajectory against an agisdk (REAL-benchmark) task.

Examples:
    python -m standalone_eval.agisdk.run_eval \\
        --trajectory eval_sets/my_run_trajectories/trajectory_..._v2.dashdish-1.json \\
        --task-ref v2.dashdish-1

    # Or point directly at one of the vendored task JSON files:
    python -m standalone_eval.agisdk.run_eval \\
        --trajectory my_trajectory.json \\
        --config agisdk/src/agisdk/REAL/browsergym/webclones/v2/tasks/dashdish-1.json \\
        --allow-live-fetch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import run_single


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one ADK trajectory against an agisdk/REAL-benchmark task."
    )
    parser.add_argument("--trajectory", type=Path, required=True, help="Path to trajectory JSON.")
    config_group = parser.add_mutually_exclusive_group(required=True)
    config_group.add_argument(
        "--task-ref",
        type=str,
        help="Canonical agisdk task reference, e.g. 'v2.dashdish-1'.",
    )
    config_group.add_argument(
        "--config",
        type=Path,
        help="Path to a vendored agisdk task JSON file.",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="gpt-4.1",
        help="Model used for llm_boolean rubric evals (default: gpt-4.1).",
    )
    parser.add_argument(
        "--allow-live-fetch",
        action="store_true",
        help=(
            "If the trajectory has no captured env_state, best-effort re-fetch "
            "<start_url>/finish live. See README for caveats."
        ),
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON result.")
    args = parser.parse_args(argv)

    result = run_single(
        args.trajectory,
        args.task_ref or args.config,
        llm=args.llm,
        allow_live_fetch=args.allow_live_fetch,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Result written to: {args.output}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
