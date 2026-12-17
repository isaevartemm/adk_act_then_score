#!/usr/bin/env python3
"""
Convert WebArena task configurations to ADK evaluation format.

This script reads task configuration files from config_files/ and converts them
to ADK-compatible .test.json or .evalset.json files for use with adk eval.
"""

import json
import os
import argparse
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional


def extract_reference_answer(config: Dict[str, Any]) -> str:
    """
    Extract reference answer from config based on available keys.

    Priority: exact_match > fuzzy_match > must_include

    Args:
        config: WebArena task configuration

    Returns:
        Reference answer text
    """
    eval_config = config.get("eval", {})
    reference_answers = eval_config.get("reference_answers") or {}

    if "exact_match" in reference_answers:
        return reference_answers["exact_match"]
    elif "fuzzy_match" in reference_answers:
        fuzzy_val = reference_answers["fuzzy_match"]
        if isinstance(fuzzy_val, str):
            return fuzzy_val
        elif isinstance(fuzzy_val, list) and len(fuzzy_val) > 0:
            return fuzzy_val[0]
        else:
            return ""
    elif "must_include" in reference_answers:
        keywords = reference_answers["must_include"]
        if isinstance(keywords, list):
            return ", ".join(keywords)
        else:
            return str(keywords)

    # Fallback to raw annotation if available
    return eval_config.get("reference_answer_raw_annotation", "")


def determine_evaluation_criteria(config: Dict[str, Any]) -> Dict[str, float]:
    """
    Map config eval types to ADK evaluation criteria thresholds.

    Args:
        config: WebArena task configuration

    Returns:
        Dictionary of ADK criteria with thresholds
    """
    eval_config = config.get("eval", {})
    eval_types = eval_config.get("eval_types", [])
    reference_answers = eval_config.get("reference_answers") or {}

    criteria = {}

    # Determine criteria based on eval types and reference answer keys
    if "exact_match" in reference_answers:
        criteria["response_match_score"] = 1.0
    elif "fuzzy_match" in reference_answers:
        # Use LLM-judged semantic matching
        criteria["final_response_match_v2"] = 0.7
    elif "must_include" in reference_answers:
        # For must_include, we'll use response_match_score as fallback
        # Custom validation can be added later
        criteria["response_match_score"] = 0.8
    elif "string_match" in eval_types:
        criteria["response_match_score"] = 0.8

    # Always include tool trajectory if we have tool uses
    # (though WebArena configs don't typically specify expected tool uses)
    if not criteria:
        # Default criteria if nothing matches
        criteria["response_match_score"] = 0.8

    return criteria


def convert_config_to_eval_case(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a WebArena config to ADK eval case format.

    Args:
        config: WebArena task configuration

    Returns:
        ADK eval case dictionary
    """
    task_id = config.get("task_id", 0)
    intent = config.get("intent", "")
    start_url = config.get("start_url", "")
    require_reset = config.get("require_reset", False)
    storage_state = config.get("storage_state")

    # Extract reference answer
    reference_text = extract_reference_answer(config)

    # Ensure we have a non-empty reference text (ADK may require it)
    if not reference_text or reference_text.strip() == "":
        reference_text = "N/A"  # Fallback for tasks without reference answers

    # Create eval case
    # Ensure conversation is always a non-empty list
    conversation_item = {
        "invocation_id": str(uuid.uuid4()),
        "user_content": {
            "parts": [{"text": intent}],
            "role": "user"
        },
        "final_response": {
            "parts": [{"text": reference_text}],
            "role": "model"
        },
        "intermediate_data": {
            "tool_uses": [],
            "intermediate_responses": []
        }
    }

    eval_case = {
        "eval_id": f"task_{task_id}",
        "conversation": [conversation_item],  # Always a list with at least one item
        "session_input": {
            "app_name": "my_agent",
            "user_id": "eval_user",
            "state": {
                "start_url": start_url,
                "require_reset": require_reset,
                "storage_state": storage_state,
                "task_id": task_id
            }
        }
    }

    # Only add conversation_scenario if we're using user simulation
    # For static conversations, omit it entirely (ADK will default to None)
    # eval_case["conversation_scenario"] = None  # Don't include if None

    return eval_case


def convert_configs_to_eval_set(
    config_dir: str,
    output_file: str,
    format: str = "test.json",
    task_ids: Optional[List[int]] = None
) -> None:
    """
    Convert all config files in directory to ADK eval set format.

    Args:
        config_dir: Directory containing config JSON files
        output_file: Output file path
        format: "test.json" or "evalset.json"
        task_ids: Optional list of task IDs to include (if None, include all)
    """
    config_path = Path(config_dir)
    eval_cases = []
    all_criteria = {}
    skipped_files = ["test.json", "test.raw.json"]

    # Load all config files
    config_files = sorted([f for f in config_path.glob("*.json")
                          if f.name not in skipped_files])

    print(f"Found {len(config_files)} config files to process...")

    for config_file in config_files:
        try:
            with open(config_file, "r") as f:
                config = json.load(f)

                # Filter by task_id if specified
                task_id = config.get("task_id")
                if task_ids is not None and task_id not in task_ids:
                    continue

                eval_case = convert_config_to_eval_case(config)
                eval_cases.append(eval_case)

                # Collect criteria for test config
                criteria = determine_evaluation_criteria(config)
                for key, value in criteria.items():
                    if key not in all_criteria:
                        all_criteria[key] = value
                    else:
                        # Use most strict threshold
                        all_criteria[key] = max(all_criteria[key], value)

        except Exception as e:
            print(f"Error processing {config_file.name}: {e}")
            continue

    if not eval_cases:
        print("No eval cases generated. Check your config files.")
        return

    # Create eval set
    eval_set = {
        "eval_set_id": "webarena_tasks",
        "name": "WebArena Task Evaluations",
        "description": f"Evaluation set converted from WebArena task configurations ({len(eval_cases)} tasks)",
        "eval_cases": eval_cases
    }

    # Write output
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(eval_set, f, indent=2)

    print(f"\n✓ Converted {len(eval_cases)} tasks to {output_file}")

    # Generate summary of criteria
    if all_criteria:
        print(f"\nDetected evaluation criteria:")
        for criterion, threshold in all_criteria.items():
            print(f"  - {criterion}: {threshold}")


def main():
    """Main entry point for the converter script."""
    parser = argparse.ArgumentParser(
        description="Convert WebArena config files to ADK eval format"
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config_files",
        help="Directory containing config JSON files (default: config_files)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_sets/webarena_tasks.test.json",
        help="Output file path (default: eval_sets/webarena_tasks.test.json)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["test.json", "evalset.json"],
        default="test.json",
        help="Output format (default: test.json)"
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        help="Comma-separated list of task IDs to include (e.g., '0,1,2')"
    )

    args = parser.parse_args()

    # Parse task IDs if provided
    task_ids = None
    if args.task_ids:
        try:
            task_ids = [int(tid.strip()) for tid in args.task_ids.split(",")]
        except ValueError:
            print(f"Warning: Invalid task IDs format: {args.task_ids}")
            print("Expected format: --task-ids '0,1,2'")
            return

    convert_configs_to_eval_set(
        config_dir=args.config_dir,
        output_file=args.output,
        format=args.format,
        task_ids=task_ids
    )


if __name__ == "__main__":
    main()
