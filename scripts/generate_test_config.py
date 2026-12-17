#!/usr/bin/env python3
"""
Generate test_config.json with evaluation criteria based on config files.

This script analyzes all config files to determine appropriate evaluation
criteria thresholds and generates a test_config.json file for use with adk eval.
"""

import json
import os
import argparse
from pathlib import Path
from typing import Dict, Any, Optional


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
    reference_answers = eval_config.get("reference_answers", {})

    criteria = {}

    # Determine criteria based on eval types and reference answer keys
    if reference_answers and "exact_match" in reference_answers:
        criteria["response_match_score"] = 1.0
    elif reference_answers and "fuzzy_match" in reference_answers:
        # Use LLM-judged semantic matching
        criteria["final_response_match_v2"] = 0.7
    elif reference_answers and "must_include" in reference_answers:
        # For must_include, we'll use response_match_score as fallback
        criteria["response_match_score"] = 0.8
    elif eval_types and "string_match" in eval_types:
        criteria["response_match_score"] = 0.8

    return criteria


def generate_test_config(
    config_dir: str,
    output_file: str = "eval_sets/test_config.json",
    default_criteria: Optional[Dict[str, float]] = None
) -> None:
    """
    Generate test_config.json with evaluation criteria.

    Args:
        config_dir: Directory containing config files
        output_file: Output file path
        default_criteria: Default criteria to use if none found
    """
    config_path = Path(config_dir)
    all_criteria = {}
    skipped_files = ["test.json", "test.raw.json"]

    # Analyze all configs to determine criteria
    config_files = [f for f in config_path.glob("*.json")
                   if f.name not in skipped_files]

    print(f"Analyzing {len(config_files)} config files...")

    for config_file in config_files:
        try:
            with open(config_file, "r") as f:
                config = json.load(f)
                criteria = determine_evaluation_criteria(config)

                # Merge criteria (use most strict thresholds)
                for key, value in criteria.items():
                    if key not in all_criteria:
                        all_criteria[key] = value
                    else:
                        # Use maximum (most strict) threshold
                        all_criteria[key] = max(all_criteria[key], value)
        except Exception as e:
            print(f"Warning: Error processing {config_file.name}: {e}")
            continue

    # Use default criteria if none found
    if not all_criteria:
        if default_criteria:
            all_criteria = default_criteria
        else:
            all_criteria = {
                "response_match_score": 0.8,
                "tool_trajectory_avg_score": 1.0
            }
        print("No criteria detected, using defaults")

    test_config = {"criteria": all_criteria}

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(test_config, f, indent=2)

    print(f"\n✓ Generated test config: {output_file}")
    print(f"\nEvaluation criteria:")
    for criterion, threshold in all_criteria.items():
        print(f"  - {criterion}: {threshold}")


def main():
    """Main entry point for the test config generator."""
    parser = argparse.ArgumentParser(
        description="Generate test_config.json with evaluation criteria"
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
        default="eval_sets/test_config.json",
        help="Output file path (default: eval_sets/test_config.json)"
    )

    args = parser.parse_args()

    generate_test_config(
        config_dir=args.config_dir,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
