"""Odysseys benchmark plugin for standalone_eval."""

from __future__ import annotations

import asyncio
from pathlib import Path

from standalone_eval.base import BenchmarkEvaluator

from .rubric_judge import DEFAULT_MODEL
from .run_eval import run as run_single


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("OdysseysEvaluator.evaluate() must be called from a non-async context.")


class OdysseysEvaluator(BenchmarkEvaluator):
    """Concrete evaluator for the Odysseys benchmark."""

    benchmark_name = "odysseys"

    def evaluate(
        self,
        trajectory_path: str | Path,
        config_path: str | Path,
    ) -> float:
        result = _run_async(
            run_single(
                trajectory_path=Path(trajectory_path),
                task_source_json=Path(config_path),
                model=DEFAULT_MODEL,
            )
        )
        if result.get("error"):
            return 0.0
        return float(result.get("average_rubric_score", 0.0))


__all__ = [
    "OdysseysEvaluator",
]
