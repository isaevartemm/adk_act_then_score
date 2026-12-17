"""Resolve per-task WebArena JSON configs (instantiated URLs, etc.)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def task_config_path(config_dir: Path | str, task_id: int) -> Path:
    """Return absolute path to ``{config_dir}/{task_id}.json`` after validation."""
    d = Path(config_dir)
    path = d / f"{int(task_id)}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Task config not found for task_id={task_id}: {path}")
    with open(path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    file_tid = data.get("task_id")
    if file_tid is not None and int(file_tid) != int(task_id):
        raise ValueError(
            f"task_id mismatch: expected {task_id} from filename, "
            f"but {path} contains task_id={file_tid}"
        )
    return path.resolve()
