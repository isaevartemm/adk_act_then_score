"""Backward-compatibility shim.

All WebArena trajectory loading code now lives in
``standalone_eval.webarena.trajectory_loader``.
This module re-exports everything so that existing imports continue to work:

    from standalone_eval.trajectory_loader import open_trajectory  # still works
"""
from .webarena.trajectory_loader import (  # noqa: F401
    Trajectory,
    load_trajectory,
    open_trajectory,
)
