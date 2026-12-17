"""Backward-compatibility shim and CLI entry point for WebArena evaluation.

The actual implementation now lives in ``standalone_eval.webarena.run_eval``.

    python -m standalone_eval.run_eval --trajectory ... --config ...
    python -m standalone_eval.webarena.run_eval --trajectory ... --config ...

Both forms work identically.
"""
from .webarena.run_eval import main, run  # noqa: F401

if __name__ == "__main__":
    main()
