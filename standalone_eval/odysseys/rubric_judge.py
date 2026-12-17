"""Odysseys rubric judge logic shared by CLIs and wrappers."""

from __future__ import annotations

import base64
import mimetypes
import os
import re
from pathlib import Path
from typing import Any

from .trajectory_loader import LoadedTrajectory

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"
FINAL_JUDGMENT_MAX_COMPLETION_TOKENS = 8192

FULL_TRAJ_JUDGMENT_SYSTEM = """You are an expert evaluator of web-navigation agent trajectories.

You will receive:
- The user task (for context).
- ONE specific rubric item with a requirement and a verification description.
- The agent's full action history (one line per step).
- Every screenshot from the trajectory, in chronological order.

Your goal is to decide whether this single rubric item is satisfied by the trajectory.

Evaluation rules:
- Judge ONLY the one rubric item you are given; ignore all other implicit requirements.
- Ground your judgment in what the screenshots and actions actually show. Do not invent state.
- Filtering / sorting / form requirements must be applied and confirmed to count as satisfied.
- If the agent was blocked (captcha, access denied, etc.) and therefore could not satisfy the rubric, report failure.

Respond in exactly this format:

Thoughts: <your reasoning, citing specific steps/screenshots>
Status: "success" or "failure"
"""


def make_client(
    *,
    model: str,
    api_key: str | None = None,
    api_base: str | None = None,
    gemini_api_key: str | None = None,
) -> tuple[str, Any]:
    if model.lower().startswith("gemini"):
        from google import genai

        resolved = gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved:
            raise SystemExit("Gemini API key required. Set GEMINI_API_KEY / GOOGLE_API_KEY or pass --gemini-api-key.")
        return "gemini", genai.Client(api_key=resolved)
    from openai import AsyncOpenAI

    resolved = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved:
        raise SystemExit("OpenAI API key required. Set OPENAI_API_KEY or pass --api-key.")
    kwargs: dict[str, Any] = {"api_key": resolved}
    if api_base:
        kwargs["base_url"] = api_base
    return "openai", AsyncOpenAI(**kwargs)


def _build_action_history(loaded: LoadedTrajectory) -> str:
    lines: list[str] = []
    for step in loaded.steps:
        parts: list[str] = []
        if step.response.strip():
            parts.append(f"Response: {step.response.strip()}")
        if step.action_line.strip():
            parts.append(f"Action: {step.action_line.strip()}")
        if parts:
            lines.append(f"{step.step}. " + "\n".join(parts))
    if loaded.final_answer.strip():
        lines.append(f"Final Answer: {loaded.final_answer.strip()}")
    return "\n".join(lines) if lines else "No actions recorded."


def _load_screenshot_assets(screenshot_paths: list[Path], max_images: int = 0) -> list[dict[str, Any]]:
    selected = screenshot_paths[-max_images:] if max_images > 0 else screenshot_paths
    out: list[dict[str, Any]] = []
    for path in selected:
        try:
            data = path.read_bytes()
        except Exception:
            continue
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        out.append(
            {
                "bytes": data,
                "mime": mime,
                "data_url": f"data:{mime};base64,{base64.b64encode(data).decode()}",
            }
        )
    return out


async def evaluate_loaded_trajectory(
    loaded: LoadedTrajectory,
    *,
    task_meta: dict[str, Any],
    client: Any,
    backend: str,
    model: str,
    max_images: int = 0,
) -> dict[str, Any]:
    task = str(task_meta.get("task", "")).strip()
    rubrics = task_meta.get("rubrics") or []
    if not rubrics:
        return {
            "trajectory_path": str(loaded.trajectory_path),
            "task_id": loaded.task_id,
            "task": task,
            "rubric_scores": {},
            "rubric_results": [],
            "average_rubric_score": 0.0,
            "perfect": False,
            "error": f"No rubric found for task_id={loaded.task_id}",
        }

    if not loaded.steps:
        return {
            "trajectory_path": str(loaded.trajectory_path),
            "task_id": loaded.task_id,
            "task": task,
            "rubric_scores": {},
            "rubric_results": [],
            "average_rubric_score": 0.0,
            "perfect": False,
            "error": "Empty trajectory - no screenshot-backed steps recorded.",
        }

    action_history = _build_action_history(loaded)
    screenshot_assets = _load_screenshot_assets(loaded.screenshot_paths, max_images=max_images)

    rubric_results: list[dict[str, Any]] = []
    for rubric in rubrics:
        rubric_lines = [f"Rubric ID: {rubric.get('id', '?')}", f"Requirement: {str(rubric.get('requirement', '')).strip()}"]
        verification = str(rubric.get("verification", "")).strip()
        if verification:
            rubric_lines.append(f"Verification: {verification}")
        user_text = (
            f"User Task (context only): {task}\n\nEvaluate ONLY this rubric item:\n"
            + "\n".join(rubric_lines)
            + f"\n\nFull Action History:\n{action_history}\n\nScreenshots attached below: {len(screenshot_assets)} "
            f"(trajectory had {len(loaded.steps)} screenshot step(s), {loaded.num_raw_steps} raw step(s)).\n\n"
            f"Decide whether the rubric ({rubric.get('id', '?')}) is satisfied. "
            "Use the required 'Thoughts:' / 'Status:' format."
        )
        try:
            if backend == "gemini":
                from google.genai import types

                response = await client.aio.models.generate_content(
                    model=model,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=user_text)]
                            + [types.Part.from_bytes(data=s["bytes"], mime_type=s["mime"]) for s in screenshot_assets],
                        )
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=FULL_TRAJ_JUDGMENT_SYSTEM,
                        max_output_tokens=FINAL_JUDGMENT_MAX_COMPLETION_TOKENS,
                    ),
                )
                result_text = str(response.text or "").strip()
            else:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": FULL_TRAJ_JUDGMENT_SYSTEM},
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": user_text}]
                            + [
                                {"type": "image_url", "image_url": {"url": s["data_url"], "detail": "high"}}
                                for s in screenshot_assets
                            ],
                        },
                    ],
                    max_completion_tokens=FINAL_JUDGMENT_MAX_COMPLETION_TOKENS,
                )
                result_text = str(response.choices[0].message.content or "").strip()

            status_match = re.search(r'Status:\s*["\']?(success|failure)["\']?', result_text, re.IGNORECASE)
            thoughts_match = re.search(r"Thoughts:\s*(.+?)(?:Status:|$)", result_text, re.DOTALL)
            success = bool(status_match and status_match.group(1).lower() == "success")
            reasoning = thoughts_match.group(1).strip() if thoughts_match else result_text.strip() or "Empty judge response."
        except Exception as exc:
            success = False
            reasoning = f"Error judging rubric {rubric.get('id', '?')}: {exc}"

        rubric_results.append(
            {
                "rubric_id": rubric.get("id", "?"),
                "requirement": rubric.get("requirement", ""),
                "verification": rubric.get("verification", ""),
                "score": 1 if success else 0,
                "success": success,
                "final_reasoning": reasoning,
            }
        )

    rubric_scores = {item["rubric_id"]: item["score"] for item in rubric_results}
    average = sum(rubric_scores.values()) / len(rubric_scores) if rubric_scores else 0.0
    return {
        "trajectory_path": str(loaded.trajectory_path),
        "task_id": loaded.task_id,
        "task": task,
        "num_steps": len(loaded.steps),
        "num_raw_steps": loaded.num_raw_steps,
        "num_screenshots_sent": len(screenshot_assets),
        "rubric_scores": rubric_scores,
        "rubric_results": rubric_results,
        "average_rubric_score": round(average, 4),
        "perfect": bool(rubric_scores) and all(score == 1 for score in rubric_scores.values()),
    }


def summarize_results(results: list[dict[str, Any]], task_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    all_scores = [score for result in results for score in (result.get("rubric_scores") or {}).values()]
    eff_terms = [
        result["average_rubric_score"] / result["num_steps"]
        for result in results
        if isinstance(result.get("num_steps"), int)
        and result["num_steps"] > 0
        and isinstance(result.get("average_rubric_score"), (int, float))
    ]
    traj_eff = sum(eff_terms) / len(eff_terms) if eff_terms else 0.0
    summary: dict[str, Any] = {
        "total_tasks": len(results),
        "total_rubrics": len(all_scores),
        "average_rubric_score": round(sum(all_scores) / len(all_scores), 4) if all_scores else 0.0,
        "perfect_tasks": sum(1 for result in results if result.get("perfect")),
        "perfect_task_rate": round(sum(1 for result in results if result.get("perfect")) / len(results), 4) if results else 0.0,
        "trajectory_efficiency": round(traj_eff, 6),
        "trajectory_efficiency_x100": round(traj_eff * 100, 4),
        "errored_tasks": sum(1 for result in results if result.get("error")),
    }
    by_level: dict[str, dict[str, Any]] = {}
    for result in results:
        meta = task_index.get(str(result.get("task_id")))
        if not meta:
            continue
        level = str(meta.get("level", "unknown"))
        stats = by_level.setdefault(
            level,
            {
                "total_tasks": 0,
                "total_rubrics": 0,
                "score_sum": 0,
                "perfect_tasks": 0,
                "eff_sum": 0.0,
                "eff_n": 0,
            },
        )
        scores = list((result.get("rubric_scores") or {}).values())
        stats["total_tasks"] += 1
        stats["total_rubrics"] += len(scores)
        stats["score_sum"] += sum(scores)
        stats["perfect_tasks"] += int(bool(result.get("perfect")))
        n_steps = result.get("num_steps")
        avg_score = result.get("average_rubric_score")
        if isinstance(n_steps, int) and n_steps > 0 and isinstance(avg_score, (int, float)):
            stats["eff_sum"] += avg_score / n_steps
            stats["eff_n"] += 1
    if by_level:
        summary["by_level"] = {
            level: {
                "total_tasks": stats["total_tasks"],
                "total_rubrics": stats["total_rubrics"],
                "average_rubric_score": round(stats["score_sum"] / stats["total_rubrics"], 4)
                if stats["total_rubrics"]
                else 0.0,
                "perfect_tasks": stats["perfect_tasks"],
                "perfect_task_rate": round(stats["perfect_tasks"] / stats["total_tasks"], 4) if stats["total_tasks"] else 0.0,
                "trajectory_efficiency": round(stats["eff_sum"] / stats["eff_n"], 6) if stats["eff_n"] else 0.0,
                "trajectory_efficiency_x100": round((stats["eff_sum"] / stats["eff_n"]) * 100, 4)
                if stats["eff_n"]
                else 0.0,
            }
            for level, stats in by_level.items()
        }
    return summary
