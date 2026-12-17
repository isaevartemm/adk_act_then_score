#!/usr/bin/env python3
"""
Convert agisdk (REAL-benchmark) task references into an ADK eval-set (.test.json).

Mirrors scripts/convert_configs_to_eval.py (WebArena config_files -> ADK eval
format), but reads task definitions from the vendored agisdk SDK
(agisdk/src/agisdk/REAL/browsergym/webclones/{v1,v2}/tasks/*.json) via
standalone_eval.agisdk.resolve_task_config instead of config_files/.

Each ADK eval case's session_input.state.start_url is the webclone's own URL,
and eval_id / state.task_id is set to the canonical agisdk task reference
(e.g. "v2.dashdish-1") so standalone_eval.agisdk can infer it directly from
saved trajectory JSON filenames / task_id fields without any extra mapping.

Scoring for these tasks happens later via standalone_eval.agisdk (env_state +
the SDK's own WebCloneEvaluator) -- the "final_response" placed here only
satisfies ADK's eval-case schema and does not drive REAL-benchmark scoring.

Usage:
    python scripts/convert_agisdk_tasks_to_eval.py \\
        --task-ids-file eval_sets/sample_10_easy_agisdk_task_ids.txt \\
        --output eval_sets/agisdk_easy10_tasks.test.json

    python scripts/convert_agisdk_tasks_to_eval.py \\
        --task-refs "v1.dashdish-1,v1.gomail-1" \\
        --output eval_sets/agisdk_smoke.test.json
"""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from standalone_eval.agisdk import resolve_task_config  # noqa: E402


def _read_task_refs_file(path: str) -> List[str]:
    """Parse the 'task_ids:' section of a sample_*_agisdk_task_ids.txt file."""
    refs: List[str] = []
    in_list = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == "task_ids:":
                in_list = True
                continue
            if in_list:
                refs.append(line)
            elif "=" not in line:
                # Plain list file (no header) -- treat every non-empty line as a ref.
                refs.append(line)
    return refs


def convert_task_ref_to_eval_case(task_ref: str) -> Dict[str, Any]:
    """Convert one agisdk task reference to an ADK eval case dict."""
    task_config = resolve_task_config(task_ref)
    canonical_id = task_config.canonical_id  # e.g. "v1.dashdish-1"
    goal = task_config.get_goal()
    start_url = task_config.get_start_url()

    conversation_item = {
        "invocation_id": str(uuid.uuid4()),
        "user_content": {"parts": [{"text": goal}], "role": "user"},
        # Placeholder only -- REAL-benchmark scoring is done post-hoc by
        # standalone_eval.agisdk from captured env_state, not by ADK's own
        # response-matching criteria.
        "final_response": {"parts": [{"text": "N/A"}], "role": "model"},
        "intermediate_data": {"tool_uses": [], "intermediate_responses": []},
    }

    return {
        "eval_id": f"task_{canonical_id}",
        "conversation": [conversation_item],
        "session_input": {
            "app_name": "my_agent",
            "user_id": "eval_user",
            "state": {
                "start_url": start_url,
                "require_reset": False,
                "storage_state": None,
                "task_id": canonical_id,
            },
        },
    }


def convert_task_refs_to_eval_set(
    task_refs: List[str],
    output_file: str,
    eval_set_id: str = "agisdk_tasks",
) -> None:
    eval_cases = []
    for task_ref in task_refs:
        try:
            eval_cases.append(convert_task_ref_to_eval_case(task_ref))
        except Exception as exc:
            print(f"Error processing task ref {task_ref!r}: {exc}")
            continue

    if not eval_cases:
        print("No eval cases generated. Check your task references.")
        return

    eval_set = {
        "eval_set_id": eval_set_id,
        "name": "agisdk (REAL-benchmark) Task Evaluations",
        "description": f"Evaluation set converted from agisdk task references ({len(eval_cases)} tasks)",
        "eval_cases": eval_cases,
    }

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2)

    print(f"\n✓ Converted {len(eval_cases)} task(s) to {out_path}")
    print(
        "Note: the URL guardrail now covers REAL-benchmark webclone domains "
        "(each task's start_url is allowed automatically; see my_agent/agisdk_allowed_urls.json), "
        "so --disable-url-restrictions is optional. Pass --skip-auto-login for these tasks. "
        "Set ENABLE_URL_RESTRICTIONS=0 only to fully disable the guardrail."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert agisdk (REAL-benchmark) task references to an ADK eval-set."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--task-ids-file",
        type=str,
        help="Path to a sample_*_agisdk_task_ids.txt file (see sample_agisdk_task_ids.py).",
    )
    source.add_argument(
        "--task-refs",
        type=str,
        help="Comma-separated canonical task references, e.g. 'v1.dashdish-1,v2.omnizon-3'.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_sets/agisdk_tasks.test.json",
        help="Output file path (default: eval_sets/agisdk_tasks.test.json)",
    )
    parser.add_argument(
        "--eval-set-id",
        type=str,
        default="agisdk_tasks",
        help="eval_set_id written into the output file (default: agisdk_tasks)",
    )
    args = parser.parse_args()

    if args.task_ids_file:
        task_refs = _read_task_refs_file(args.task_ids_file)
    else:
        task_refs = [t.strip() for t in args.task_refs.split(",") if t.strip()]

    if not task_refs:
        print("No task references found.")
        return 1

    print(f"Loaded {len(task_refs)} task reference(s).")
    convert_task_refs_to_eval_set(task_refs, args.output, eval_set_id=args.eval_set_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
