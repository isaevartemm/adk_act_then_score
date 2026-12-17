"""Backward-compatibility shim.

All error classification logic now lives in
``standalone_eval.webarena.error_type_classifier``.
This module re-exports everything so that existing imports continue to work:

    from standalone_eval.error_type_classifier import classify_trajectory_error_type  # still works
"""
from .webarena.error_type_classifier import (  # noqa: F401
    ERROR_CATEGORIES,
    classify_trajectory_error_type,
)
