"""Backward-compatibility shim.

All prompt stats logic now lives in
``standalone_eval.webarena.prompt_stats``.
This module re-exports everything so that existing imports continue to work:

    from standalone_eval.prompt_stats import build_prompt_stats_payload  # still works
"""
from .webarena.prompt_stats import build_prompt_stats_payload  # noqa: F401

__all__ = ["build_prompt_stats_payload"]
