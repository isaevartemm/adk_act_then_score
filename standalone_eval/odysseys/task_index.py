"""Task-index helpers for Odysseys rubric evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_task_index(task_source_json: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(task_source_json)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict[str, Any]] = {}
    for item in raw:
        task_id = str(item.get("task_id", "")).strip()
        if not task_id:
            continue
        rubric = item.get("rubrics") or {}
        rubrics = [{"id": str(rid), **value} for rid, value in rubric.items()]
        out[task_id] = {
            "task": str(item.get("confirmed_task", "")).strip(),
            "level": str(item.get("level", "")).strip(),
            "rubrics": rubrics,
        }
    return out
