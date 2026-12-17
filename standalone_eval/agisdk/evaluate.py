"""Score one ADK trajectory against an agisdk (REAL-benchmark) task.

This module contains *no* scoring logic of its own. It loads the ADK trajectory,
resolves the task's ``TaskConfig``, and calls the benchmark authors' own
``WebCloneEvaluator.evaluate(env_state, model_response)`` unmodified — the exact
same call the SDK's live ``AbstractWebCloneTask.validate()`` makes
(see ``agisdk/src/agisdk/REAL/browsergym/webclones/base.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .task_config import TaskConfig, resolve_task_config
from .trajectory_loader import LoadedAGISDKTrajectory, load_adk_trajectory
from .vendor import import_webclones_evaluate

_evaluate_module = import_webclones_evaluate()
WebCloneEvaluator = _evaluate_module.WebCloneEvaluator  # retained, unmodified


_ENV_STATE_EVAL_TYPES = frozenset({"script", "jmespath"})


def _task_requires_env_state(task_config: TaskConfig) -> bool:
    """``llm_boolean``-only tasks never touch ``env_state`` (see ``WebCloneEvaluator.evaluate``);
    only ``script``/``jmespath`` criteria read it, so we shouldn't demand it otherwise."""
    return any(
        getattr(ev, "type", "script") in _ENV_STATE_EVAL_TYPES
        for ev in task_config.get_evals()
    )


def _normalize_score(reward: float, task_config: TaskConfig) -> float:
    """Map the SDK's points-based reward onto the shared [0, 1] score contract."""
    points = getattr(task_config.task, "points", None)
    if points:
        try:
            return max(0.0, min(1.0, float(reward) / float(points)))
        except (TypeError, ZeroDivisionError):
            pass
    return 1.0 if reward else 0.0


def run_single(
    trajectory_path: str | Path,
    config: str | Path,
    *,
    llm: str = "gpt-4.1",
    allow_live_fetch: bool = False,
    live_fetch_timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Evaluate one trajectory and return a result dict.

    Args:
        trajectory_path: path to the ADK trajectory JSON.
        config: agisdk task reference (``"v2.dashdish-1"``) or a path to the
            vendored task JSON.
        llm: model used for ``llm_boolean`` rubric evals (passed through to
            ``WebCloneEvaluator`` unmodified).
        allow_live_fetch: best-effort ``env_state`` fallback when the trajectory
            did not capture it (see ``trajectory_loader.fetch_env_state_live``).
    """
    task_config = resolve_task_config(config)
    needs_env_state = _task_requires_env_state(task_config)

    loaded = load_adk_trajectory(
        trajectory_path,
        start_url=task_config.get_start_url(),
        allow_live_fetch=allow_live_fetch and needs_env_state,
        live_fetch_timeout_ms=live_fetch_timeout_ms,
    )

    model_response = loaded.final_answer

    result: dict[str, Any] = {
        "trajectory_path": str(loaded.trajectory_path),
        "task_ref": task_config.canonical_id,
        "goal": task_config.get_goal(),
        "model_response": model_response,
        "env_state_source": loaded.env_state_source if needs_env_state else "not_required",
        "num_steps": loaded.num_steps,
    }

    if loaded.env_state is None and needs_env_state:
        result.update(
            {
                "score": 0.0,
                "reward": 0.0,
                "done": False,
                "message": (
                    "No env_state available: trajectory did not capture "
                    "<start_url>/finish output and live fetch was "
                    + ("attempted but failed" if allow_live_fetch else "disabled")
                    + "."
                ),
                "info": {},
                "error": "missing_env_state",
            }
        )
        return result

    evaluator = WebCloneEvaluator(task_config=task_config, llm=llm)
    reward, done, message, info = evaluator.evaluate(loaded.env_state, model_response)

    result.update(
        {
            "score": _normalize_score(reward, task_config),
            "reward": reward,
            "points": getattr(task_config.task, "points", None),
            "done": done,
            "message": message,
            "info": info,
            "error": None,
        }
    )
    return result


__all__ = ["run_single", "WebCloneEvaluator"]
