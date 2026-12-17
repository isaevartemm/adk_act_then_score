#!/usr/bin/env python3
"""
Run ``adk eval`` with a custom inference / metric-evaluation parallelism.

Google ADK defaults both semaphores to 4 (see ``InferenceConfig.parallelism`` and
``EvaluateConfig.parallelism`` in ``google.adk.evaluation.base_eval_service``).
The stock ``adk`` CLI does not expose a flag to change this; this entrypoint
patches the model constructors before importing the Click CLI.

Usage (same argv shape as ``adk eval``)::

    python scripts/adk_eval_parallel.py 8 eval my_agent path/to/eval.json --log_level INFO

Or set ``ADK_EVAL_PARALLELISM`` and pass ``eval`` as the first argument::

    ADK_EVAL_PARALLELISM=8 python scripts/adk_eval_parallel.py eval my_agent ...
"""

from __future__ import annotations

import os
import sys


def _apply_parallelism(n: int) -> None:
    if n < 1:
        raise SystemExit(f"parallelism must be >= 1, got {n}")

    from google.adk.evaluation.base_eval_service import EvaluateConfig
    from google.adk.evaluation.base_eval_service import InferenceConfig

    _orig_i = InferenceConfig.__init__

    def _patched_i(self, **data):  # type: ignore[no-untyped-def]
        data.setdefault("parallelism", n)
        return _orig_i(self, **data)

    InferenceConfig.__init__ = _patched_i  # type: ignore[method-assign]

    _orig_e = EvaluateConfig.__init__

    def _patched_e(self, **data):  # type: ignore[no-untyped-def]
        data.setdefault("parallelism", n)
        return _orig_e(self, **data)

    EvaluateConfig.__init__ = _patched_e  # type: ignore[method-assign]


def main() -> None:
    argv = sys.argv[1:]
    if not argv:
        raise SystemExit(
            "usage: adk_eval_parallel.py <parallelism> eval <agent_module> ...\n"
            "   or: ADK_EVAL_PARALLELISM=N adk_eval_parallel.py eval <agent_module> ..."
        )

    if argv[0].isdigit():
        n = int(argv[0])
        argv = argv[1:]
    else:
        n = int(os.environ.get("ADK_EVAL_PARALLELISM", "4"))

    if not argv or argv[0] != "eval":
        raise SystemExit(
            "Expected subcommand 'eval' after optional parallelism "
            f"(got {argv[:3]!r}). Example: ... 8 eval my_agent eval_set.json"
        )

    _apply_parallelism(n)
    # Click expects prog name + full cli (eval, args...)
    sys.argv = [sys.argv[0], *argv]
    from google.adk.cli.cli_tools_click import main as adk_main

    adk_main()


if __name__ == "__main__":
    main()
