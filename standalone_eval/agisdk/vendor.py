"""Make the vendored ``agisdk`` (REAL benchmark) SDK importable, unmodified.

This repo vendors the REAL-benchmark SDK source verbatim under ``agisdk/src/agisdk``
(see ``agisdk/README.md``). We never copy or edit any of that source — we just need
``import agisdk`` to resolve to it so the benchmark authors' own evaluator classes
(``TaskConfig``, ``WebCloneEvaluator``) can be reused as-is.

If ``agisdk`` is already installed in the environment (e.g. via
``pip install -e ./agisdk`` or ``pip install agisdk``), that installation wins and
nothing here has any effect.  Otherwise, we append ``agisdk/src`` to ``sys.path``
so the vendored copy becomes importable.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDORED_SRC = _REPO_ROOT / "agisdk" / "src"

_bootstrapped = False


_PROBE_MODULE = "agisdk.REAL.browsergym.webclones.task_config"


def ensure_agisdk_importable() -> None:
    """Make ``agisdk.REAL.browsergym.webclones...`` importable, using the vendored
    source as a fallback.

    We probe for the actual submodule we need (not just bare ``import agisdk``)
    because the repo's own top-level ``agisdk/`` checkout directory (containing
    ``agisdk/src``, ``agisdk/example``, ``agisdk/dist``, ...) can otherwise be
    picked up by Python as an empty implicit namespace package when the repo
    root is on ``sys.path`` (e.g. via ``python -m ...`` from the repo root),
    which would silently shadow the real package without providing ``.REAL``.

    Safe to call multiple times; only mutates ``sys.path`` once.
    """
    global _bootstrapped
    if _bootstrapped:
        return

    try:
        importlib.import_module(_PROBE_MODULE)
        _bootstrapped = True
        return
    except ImportError:
        pass

    if not _VENDORED_SRC.is_dir():
        raise ImportError(
            f"Could not import '{_PROBE_MODULE}' and no vendored copy was found "
            f"at {_VENDORED_SRC}. Install it with `pip install -e ./agisdk` or "
            "`pip install agisdk`, or restore the vendored agisdk/ checkout."
        )

    # Drop any partial/namespace 'agisdk' module(s) picked up by the failed
    # attempt above before retrying with the vendored source path prioritized.
    for name in list(sys.modules):
        if name == "agisdk" or name.startswith("agisdk."):
            del sys.modules[name]

    sys.path.insert(0, str(_VENDORED_SRC))
    importlib.invalidate_caches()
    try:
        importlib.import_module(_PROBE_MODULE)
    except ImportError as exc:  # pragma: no cover - surfaced to the caller
        raise ImportError(
            f"Found vendored agisdk source at {_VENDORED_SRC} but "
            f"'{_PROBE_MODULE}' failed to import: {exc}\n"
            "Install its extra dependencies, e.g.: pip install gymnasium openai"
        ) from exc
    _bootstrapped = True


def import_webclones_evaluate():
    """Return the original (unmodified) ``agisdk...webclones.evaluate`` module."""
    ensure_agisdk_importable()
    return importlib.import_module("agisdk.REAL.browsergym.webclones.evaluate")


def import_webclones_task_config():
    """Return the original (unmodified) ``agisdk...webclones.task_config`` module."""
    ensure_agisdk_importable()
    return importlib.import_module("agisdk.REAL.browsergym.webclones.task_config")
