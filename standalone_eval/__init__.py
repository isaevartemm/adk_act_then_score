"""Benchmark-agnostic evaluation harness.

Architecture
------------
Each benchmark lives in its own sub-package under ``standalone_eval/``.
All benchmark evaluators subclass :class:`standalone_eval.base.BenchmarkEvaluator`
and are registered in :data:`BENCHMARK_REGISTRY`.

Quick start
-----------
    # Benchmark-agnostic API
    from standalone_eval import BENCHMARK_REGISTRY

    evaluator = BENCHMARK_REGISTRY["webarena"]()
    score = evaluator.evaluate("trajectory.json", "config_files/125.json")

    # WebArena-specific imports (backward compatible)
    from standalone_eval import evaluator_router, open_trajectory
    from standalone_eval import WebArenaEvaluator

Adding a new benchmark
----------------------
1. Create ``standalone_eval/<benchmark>/`` with an ``__init__.py`` that
   exports a ``BenchmarkEvaluator`` subclass.
2. Register it below::

       from standalone_eval.<benchmark> import MyBenchmarkEvaluator
       BENCHMARK_REGISTRY["<benchmark>"] = MyBenchmarkEvaluator
"""
from .base import BenchmarkEvaluator

# WebArena plugin
from .webarena import (
    WebArenaEvaluator,
    Evaluator,
    EvaluatorComb,
    HTMLContentEvaluator,
    StringEvaluator,
    URLEvaluator,
    evaluator_router,
    load_trajectory,
    open_trajectory,
)
from .odysseys import OdysseysEvaluator

# agisdk (REAL-benchmark) plugin — lazily degrades if the vendored SDK / its
# extra deps (gymnasium, openai) aren't installed, so importing
# `standalone_eval` never breaks WebArena/Odysseys usage.
try:
    from .agisdk import AGISDKEvaluator
except ImportError:  # pragma: no cover
    AGISDKEvaluator = None

# ---------------------------------------------------------------------------
# Benchmark registry – maps benchmark name -> evaluator class
# ---------------------------------------------------------------------------

BENCHMARK_REGISTRY: dict[str, type[BenchmarkEvaluator]] = {
    "webarena": WebArenaEvaluator,
    "odysseys": OdysseysEvaluator,
}
if AGISDKEvaluator is not None:
    BENCHMARK_REGISTRY["agisdk"] = AGISDKEvaluator

__all__ = [
    # Registry
    "BENCHMARK_REGISTRY",
    "BenchmarkEvaluator",
    # WebArena evaluator class
    "WebArenaEvaluator",
    "OdysseysEvaluator",
    "AGISDKEvaluator",
    # WebArena lower-level API (backward compat)
    "evaluator_router",
    "load_trajectory",
    "open_trajectory",
    "Evaluator",
    "EvaluatorComb",
    "StringEvaluator",
    "URLEvaluator",
    "HTMLContentEvaluator",
]
