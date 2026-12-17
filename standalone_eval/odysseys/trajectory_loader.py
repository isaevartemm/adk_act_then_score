"""Load ADK trajectory JSON for Odysseys rubric validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FINAL_ANSWER_PLACEHOLDER = "N/A"
_HEX_TASK_ID_RE = re.compile(r"[0-9a-f]{40}$", re.IGNORECASE)
_HEX_SUFFIX_RE = re.compile(r"([0-9a-f]{40})(?:_[^/]+)?\.json$", re.IGNORECASE)


@dataclass(frozen=True)
class LoadedStep:
    step: int
    screenshot: str
    response: str
    action_line: str


@dataclass(frozen=True)
class LoadedTrajectory:
    trajectory_path: Path
    task_id: str
    task_text: str
    final_answer: str
    num_raw_steps: int
    steps: list[LoadedStep]
    screenshot_paths: list[Path]


def infer_task_id(payload: dict[str, Any], trajectory_path: Path) -> str:
    raw = str(payload.get("task_id", "")).strip()
    if raw and raw.lower() != "unknown" and _HEX_TASK_ID_RE.fullmatch(raw):
        return raw
    m = _HEX_SUFFIX_RE.search(trajectory_path.name)
    if m:
        return m.group(1)
    raise ValueError(f"Could not infer Odysseys task_id from {trajectory_path}")


def _format_action_details(step: dict[str, Any]) -> str:
    details = step.get("action_details") or {}
    if not isinstance(details, dict):
        return ""
    parts: list[str] = []
    target = str(details.get("target", "")).strip()
    value = details.get("value")
    status = str(details.get("status", "")).strip()
    error = str(details.get("error_message", "")).strip()
    if target:
        parts.append(f"target={target}")
    if value not in (None, ""):
        parts.append(f"value={value}")
    if status:
        parts.append(f"status={status}")
    if error:
        parts.append(f"error={error}")
    return " | ".join(parts)


def _format_reflect_step(step: dict[str, Any]) -> str:
    metadata = step.get("metadata") or {}
    if not isinstance(metadata, dict):
        return ""
    tool_args = metadata.get("tool_arguments") or {}
    if not isinstance(tool_args, dict):
        return ""
    observation = str(tool_args.get("observation_summary", "")).strip()
    rationale = str(tool_args.get("next_action_rationale", "")).strip()
    parts = [part for part in [observation, rationale] if part]
    return " ".join(parts).strip()


def _resolve_screenshot_path(trajectory_path: Path, screenshot_ref: str) -> Path | None:
    raw = Path(screenshot_ref)
    candidates = [raw] if raw.is_absolute() else [trajectory_path.parent / raw, trajectory_path.parent / raw.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def _build_loaded_steps(trajectory_path: Path, steps: list[dict[str, Any]]) -> tuple[list[LoadedStep], list[Path]]:
    logical_steps: list[LoadedStep] = []
    screenshot_paths: list[Path] = []
    last_action = ""
    last_response = ""
    for raw_step in steps:
        step_type = str(raw_step.get("step_type", "")).strip()
        if step_type == "action":
            action_line = _format_action_details(raw_step)
            if action_line:
                last_action = action_line
        elif step_type == "reflect_step":
            reflect_text = _format_reflect_step(raw_step)
            if reflect_text:
                last_response = reflect_text

        screenshot_ref = str(raw_step.get("screenshot_path", "")).strip()
        if not screenshot_ref:
            continue
        resolved = _resolve_screenshot_path(trajectory_path, screenshot_ref)
        if not resolved:
            continue
        screenshot_paths.append(resolved)
        logical_steps.append(
            LoadedStep(
                step=len(logical_steps) + 1,
                screenshot=str(resolved),
                response=last_response,
                action_line=last_action,
            )
        )
    return logical_steps, screenshot_paths


def load_adk_trajectory(trajectory_path: str | Path) -> LoadedTrajectory:
    path = Path(trajectory_path)
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    task_id = infer_task_id(payload, path)
    steps_raw = payload.get("steps") or []
    if not isinstance(steps_raw, list):
        raise ValueError(f"Invalid steps format in {path}")
    steps = [step for step in steps_raw if isinstance(step, dict)]
    loaded_steps, screenshot_paths = _build_loaded_steps(path, steps)
    return LoadedTrajectory(
        trajectory_path=path,
        task_id=task_id,
        task_text=str(payload.get("initial_question", "")).strip(),
        final_answer=str(payload.get("final_answer", "")).strip(),
        num_raw_steps=len(steps),
        steps=loaded_steps,
        screenshot_paths=screenshot_paths,
    )


def is_completed_trajectory(loaded: LoadedTrajectory) -> bool:
    answer = loaded.final_answer.strip()
    return bool(answer) and answer != FINAL_ANSWER_PLACEHOLDER
