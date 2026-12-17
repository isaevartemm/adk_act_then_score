"""WebArena benchmark evaluation plugin.

Public surface:

    from standalone_eval.webarena import WebArenaEvaluator

    evaluator = WebArenaEvaluator()
    score = evaluator.evaluate("trajectory.json", "config_files/125.json")
"""
from __future__ import annotations

from pathlib import Path

from standalone_eval.base import BenchmarkEvaluator
from .evaluators import (
    Evaluator,
    EvaluatorComb,
    HTMLContentEvaluator,
    StringEvaluator,
    URLEvaluator,
    evaluator_router,
)
from .trajectory_loader import load_trajectory, open_trajectory


class WebArenaEvaluator(BenchmarkEvaluator):
    """Concrete evaluator for the WebArena benchmark.

    Delegates scoring to the existing ``evaluator_router`` +
    ``open_trajectory`` pipeline that supports ``string_match``,
    ``url_match``, and ``program_html`` eval types.
    """

    benchmark_name = "webarena"

    def evaluate(
        self,
        trajectory_path: str | Path,
        config_path: str | Path,
    ) -> float:
        config_path = str(config_path)
        with open_trajectory(trajectory_path) as (trajectory, page):
            comb = evaluator_router(config_path)
            return comb(
                trajectory=trajectory,
                config_file=config_path,
                page=page,
                client=None,
            )


__all__ = [
    "WebArenaEvaluator",
    "evaluator_router",
    "load_trajectory",
    "open_trajectory",
    "Evaluator",
    "EvaluatorComb",
    "StringEvaluator",
    "URLEvaluator",
    "HTMLContentEvaluator",
]
