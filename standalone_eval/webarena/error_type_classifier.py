"""LLM-based trajectory failure classifier for WebArena standalone evaluation.

Maps failed trajectories into one of four categories:
  - navigational
  - logical
  - extraction
  - looping
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .helper_functions import _generate_from_openai_chat_completion

ERROR_CATEGORIES = ("navigational", "logical", "extraction", "looping")


def _truncate(value: Any, max_len: int = 7000) -> str:
    text = str(value or "")
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}...[truncated]"


def _trajectory_step_digest(traj_json: dict[str, Any], limit: int = 40) -> str:
    steps = traj_json.get("steps")
    if not isinstance(steps, list):
        return ""
    out: list[str] = []
    for step in steps[:limit]:
        if not isinstance(step, dict):
            continue
        sid = step.get("step_id")
        stype = step.get("step_type")
        url = step.get("url") or ""
        action = step.get("action_details") or {}
        target = action.get("target") if isinstance(action, dict) else ""
        value = action.get("value") if isinstance(action, dict) else ""
        status = action.get("status") if isinstance(action, dict) else ""
        err = action.get("error_message") if isinstance(action, dict) else ""
        out.append(
            (
                f"step_id={sid} type={stype} url={_truncate(url, 180)} "
                f"target={_truncate(target, 120)} value={_truncate(value, 120)} "
                f"status={status} error={_truncate(err, 180)}"
            )
        )
    return "\n".join(out)


def _normalize_label(raw: str) -> str:
    text = (raw or "").strip().lower()
    if text in ERROR_CATEGORIES:
        return text
    if "navigation" in text or "navigational" in text:
        return "navigational"
    if "loop" in text or "repeating" in text:
        return "looping"
    if "extract" in text or "data" in text:
        return "extraction"
    if "logic" in text or "sequence" in text:
        return "logical"
    return "logical"


def classify_trajectory_error_type(
    traj_json: dict[str, Any],
    *,
    model: str | None = None,
) -> str:
    """Classify one failed trajectory into a single error type category."""
    model_name = (model or os.environ.get("WEBAGENT_ERROR_TYPE_MODEL") or "").strip() or "gpt-4o-mini"
    initial_question = _truncate(traj_json.get("initial_question"), 2500)
    final_answer = _truncate(traj_json.get("final_answer"), 2000)
    submit_plan = _truncate(traj_json.get("submit_plan"), 2500)
    steps_digest = _truncate(_trajectory_step_digest(traj_json), 12000)

    prompt = (
        "Classify the FAILED web-agent trajectory into exactly one error category.\n"
        "Allowed categories: navigational, logical, extraction, looping.\n"
        "Definitions:\n"
        "- navigational: inability to find required page/item/element.\n"
        "- logical: incorrect sequence/strategy of actions.\n"
        "- extraction: wrong fact read from page despite reaching relevant content.\n"
        "- looping: repeated actions without meaningful progress.\n"
        "Rules:\n"
        "- Return exactly one category token and nothing else.\n"
        "- If multiple apply, choose the dominant root cause.\n\n"
        f"Task:\n{initial_question}\n\n"
        f"Final answer:\n{final_answer}\n\n"
        f"Submit plan:\n{submit_plan}\n\n"
        f"Trajectory digest:\n{steps_digest}\n"
    )
    messages = [
        {"role": "system", "content": "You classify failure modes for web automation runs."},
        {"role": "user", "content": prompt},
    ]
    response = _generate_from_openai_chat_completion(
        messages=messages,
        model=model_name,
        temperature=0,
        max_tokens=16,
        top_p=1.0,
        context_length=0,
        omit_sampling_kwargs=True,
    )
    return _normalize_label(response)


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify one trajectory JSON failure type.")
    parser.add_argument("--trajectory-json", required=True, help="Path to trajectory JSON file.")
    parser.add_argument("--model", default=None, help="Override model (default: WEBAGENT_ERROR_TYPE_MODEL or gpt-4o-mini).")
    args = parser.parse_args(argv)

    traj_path = Path(args.trajectory_json)
    with open(traj_path, "r", encoding="utf-8") as f:
        traj_json = json.load(f)
    label = classify_trajectory_error_type(traj_json, model=args.model)
    print(label)


if __name__ == "__main__":
    _main()
