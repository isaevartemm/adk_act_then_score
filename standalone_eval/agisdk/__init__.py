"""agisdk (REAL-benchmark) plugin for standalone_eval.

Wraps the benchmark authors' own scoring code (``agisdk.REAL.browsergym.webclones``)
so ADK-generated trajectories can be validated against REAL-benchmark tasks
(omnizon, dashdish, staynb, gomail, ...) the same way ``standalone_eval.webarena``
validates trajectories against WebArena tasks.

Quick start
-----------
    from standalone_eval.agisdk import AGISDKEvaluator

    evaluator = AGISDKEvaluator()
    score = evaluator.evaluate("trajectory.json", "v2.dashdish-1")

See ``standalone_eval/agisdk/README.md`` for the trajectory contract (how
``env_state`` must be captured) and CLI usage.
"""

from __future__ import annotations

from pathlib import Path

from standalone_eval.base import BenchmarkEvaluator

from .evaluate import WebCloneEvaluator, run_single
from .task_config import TaskConfig, resolve_task_config
from .trajectory_loader import (
    LoadedAGISDKTrajectory,
    fetch_env_state_live,
    is_completed_trajectory,
    load_adk_trajectory,
)


class AGISDKEvaluator(BenchmarkEvaluator):
    """Concrete evaluator for the agisdk / REAL benchmark."""

    benchmark_name = "agisdk"

    def evaluate(
        self,
        trajectory_path: str | Path,
        config_path: str | Path,
        *,
        llm: str = "gpt-4.1",
        allow_live_fetch: bool = False,
    ) -> float:
        result = run_single(
            trajectory_path,
            config_path,
            llm=llm,
            allow_live_fetch=allow_live_fetch,
        )
        return float(result.get("score", 0.0))

    def evaluate_detailed(
        self,
        trajectory_path: str | Path,
        config_path: str | Path,
        **kwargs,
    ) -> dict:
        """Same as ``evaluate`` but returns the full result dict (score, reward,
        per-criterion info, env_state provenance, etc.) instead of just the score."""
        return run_single(trajectory_path, config_path, **kwargs)


__all__ = [
    "AGISDKEvaluator",
    "WebCloneEvaluator",
    "TaskConfig",
    "resolve_task_config",
    "run_single",
    "LoadedAGISDKTrajectory",
    "load_adk_trajectory",
    "fetch_env_state_live",
    "is_completed_trajectory",
]
