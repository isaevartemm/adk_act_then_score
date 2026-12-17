"""Backward-compatibility shim.

All WebArena evaluator code now lives in ``standalone_eval.webarena.evaluators``.
This module re-exports everything so that existing imports continue to work:

    from standalone_eval.evaluators import evaluator_router  # still works
"""
from .webarena.evaluators import (  # noqa: F401
    Action,
    Evaluator,
    EvaluatorComb,
    HTMLContentEvaluator,
    StateInfo,
    StringEvaluator,
    Trajectory,
    URLEvaluator,
    evaluator_router,
)
