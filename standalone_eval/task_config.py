"""Backward-compatibility shim.

All WebArena task config logic now lives in
``standalone_eval.webarena.task_config``.
This module re-exports everything so that existing imports continue to work:

    from standalone_eval.task_config import task_config_path  # still works
"""
from .webarena.task_config import task_config_path  # noqa: F401
