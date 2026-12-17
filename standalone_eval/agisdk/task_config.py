"""Resolve REAL-benchmark (agisdk) task configs using the SDK's own ``TaskConfig``.

No evaluation/config-parsing logic is reimplemented here — this module only adds a
convenience resolver on top of the original ``agisdk.REAL.browsergym.webclones.task_config``
module so callers can pass either a canonical task reference (``"v2.dashdish-1"``,
``"dashdish-1"``) or a path to one of the vendored task JSON files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .vendor import import_webclones_task_config

_tc_module = import_webclones_task_config()

# Re-exported, unmodified symbols from the benchmark authors' own module.
TaskConfig = _tc_module.TaskConfig
Eval = _tc_module.Eval
Task = _tc_module.Task
DEFAULT_VERSION = _tc_module.DEFAULT_VERSION
VERSION_DIRS = _tc_module.VERSION_DIRS
TASKS = _tc_module.TASKS
TASK_INDEX = _tc_module.TASK_INDEX
split_task_reference = _tc_module.split_task_reference


def resolve_task_config(config: str | Path) -> "TaskConfig":
    """Build a :class:`TaskConfig` from either a task reference or a JSON file path.

    Accepts:
      * a canonical task reference, e.g. ``"v2.dashdish-1"``
      * a bare task name (defaults to ``v1``), e.g. ``"dashdish-1"``
      * a filesystem path to one of the vendored ``.../tasks/<name>.json`` files
    """
    text = str(config).strip()
    if not text:
        raise ValueError("Task config reference/path must be a non-empty string.")

    path = Path(text)
    if path.suffix.lower() == ".json" and path.is_file():
        return TaskConfig(str(path), is_path=True)

    return TaskConfig(text)


def list_available_tasks() -> list[str]:
    """Return every canonical task id shipped with the vendored agisdk SDK."""
    return list(TASKS)


__all__ = [
    "TaskConfig",
    "Eval",
    "Task",
    "DEFAULT_VERSION",
    "VERSION_DIRS",
    "TASKS",
    "TASK_INDEX",
    "split_task_reference",
    "resolve_task_config",
    "list_available_tasks",
]
