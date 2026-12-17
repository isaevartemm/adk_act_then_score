#!/usr/bin/env python3
"""Convert Odysseys tasks into an ADK eval set."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any


def _parse_csv(values: str | None) -> set[str] | None:
    if not values:
        return None
    out = {part.strip() for part in values.split(",") if part.strip()}
    return out or None


def _matches_task_filter(task_id: str, task_filter: set[str] | None) -> bool:
    if not task_filter:
        return True
    for item in task_filter:
        if task_id == item or task_id.startswith(item):
            return True
    return False


def build_eval_case(task: dict[str, Any], app_name: str, user_id: str) -> dict[str, Any]:
    task_id = str(task["task_id"]).strip()
    confirmed_task = str(task.get("confirmed_task", "")).strip()
    start_url = str(task.get("website", "https://www.google.com")).strip() or "https://www.google.com"

    return {
        "eval_id": f"odyssey_{task_id}",
        "conversation": [
            {
                "invocation_id": str(uuid.uuid4()),
                "user_content": {"parts": [{"text": confirmed_task}], "role": "user"},
                "final_response": {"parts": [{"text": "N/A"}], "role": "model"},
                "intermediate_data": {"tool_uses": [], "intermediate_responses": []},
            }
        ],
        "session_input": {
            "app_name": app_name,
            "user_id": user_id,
            "state": {
                "start_url": start_url,
                "require_reset": False,
                "storage_state": None,
                "task_id": task_id,
                "benchmark": "odysseys",
                "odysseys_task_id": task_id,
                "odysseys_level": task.get("level"),
            },
        },
    }


def build_test_config(criteria_threshold: float) -> dict[str, Any]:
    return {
        "criteria": {
            "response_match_score": criteria_threshold,
            "tool_trajectory_avg_score": 0.0,
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Odysseys tasks to ADK eval format.")
    parser.add_argument("--input", type=Path, required=True, help="Path to Odysseys tasks JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Path to output ADK eval set JSON.")
    parser.add_argument(
        "--test-config-output",
        type=Path,
        default=None,
        help="Path for companion test_config JSON. Defaults to <output_dir>/test_config.odysseys.json",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Comma-separated task ids or SHA prefixes (e.g. 440ed7f3,2cb0ed2a).",
    )
    parser.add_argument(
        "--level",
        type=str,
        choices=["easy", "medium", "hard"],
        default=None,
        help="Optional difficulty filter.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional limit after filtering; 0 means unlimited.")
    parser.add_argument("--app-name", type=str, default="my_agent")
    parser.add_argument("--user-id", type=str, default="eval_user")
    parser.add_argument(
        "--criteria-threshold",
        type=float,
        default=0.0,
        help="Threshold for response_match_score in generated test config (default: 0.0).",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")

    with open(args.input, encoding="utf-8") as f:
        tasks = json.load(f)

    if not isinstance(tasks, list):
        raise SystemExit(f"Expected list in {args.input}, got {type(tasks).__name__}")

    task_filter = _parse_csv(args.task_ids)
    selected: list[dict[str, Any]] = []
    for task in tasks:
        task_id = str(task.get("task_id", "")).strip()
        if not task_id:
            continue
        if args.level and str(task.get("level", "")).strip() != args.level:
            continue
        if not _matches_task_filter(task_id, task_filter):
            continue
        selected.append(task)
        if args.limit and len(selected) >= args.limit:
            break

    if not selected:
        raise SystemExit("No tasks matched the provided filters.")

    eval_cases = [build_eval_case(task, app_name=args.app_name, user_id=args.user_id) for task in selected]
    eval_set = {
        "eval_set_id": "odysseys_tasks",
        "name": "Odysseys Task Evaluations",
        "description": f"Evaluation set converted from Odysseys tasks ({len(eval_cases)} tasks)",
        "eval_cases": eval_cases,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2, ensure_ascii=False)

    test_config_path = args.test_config_output or (args.output.parent / "test_config.odysseys.json")
    test_config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(test_config_path, "w", encoding="utf-8") as f:
        json.dump(build_test_config(criteria_threshold=args.criteria_threshold), f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(eval_cases)} eval cases to {args.output}")
    print(f"Wrote companion config to {test_config_path}")


if __name__ == "__main__":
    main()
