"""Backward-compatibility shim and CLI entry point for batch WebArena evaluation.

The actual implementation now lives in ``standalone_eval.webarena.run_eval_dir``.

    python -m standalone_eval.run_eval_dir --trajectories-dir ... --config-dir ...
    python -m standalone_eval.webarena.run_eval_dir --trajectories-dir ... --config-dir ...

Both forms work identically.
"""
from .webarena.run_eval_dir import main  # noqa: F401

if __name__ == "__main__":
    main()
