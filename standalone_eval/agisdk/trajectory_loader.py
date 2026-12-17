"""Load ADK trajectory JSON files for REAL-benchmark (agisdk) validation.

Unlike WebArena tasks (scored from a static HTML/URL snapshot), agisdk's own
``WebCloneEvaluator`` scores a run from ``env_state`` — a JSON blob the REAL
webclone app serves at ``<start_url>/finish`` describing everything the agent
changed server-side (cart contents, orders, calendar events, etc.).

That state lives on the webclone server for the lifetime of the browser session
that produced it, so the most faithful way to validate a trajectory is for the
ADK agent to capture it *before* closing the browser and store it in the
trajectory JSON. This module expects (and prefers) that captured snapshot:

    {
      "task_id": "v2.dashdish-1",
      "final_answer": "...",
      "env_state": { ... },          <- captured via GET <start_url>/finish
      "steps": [ ... ]
    }

``env_state`` may also be attached to the last trajectory step's metadata
(``step["metadata"]["env_state"]``) if that is more convenient for the agent
instrumentation to emit. See ``standalone_eval/agisdk/README.md`` for exactly
how to capture it with ``my_agent``.

As a best-effort fallback (opt-in via ``allow_live_fetch=True``), this module can
re-fetch ``<start_url>/finish`` live, mirroring the benchmark authors'
``AbstractWebCloneTask.get_finish_json`` exactly. This only reflects real
end-of-episode state if the webclone instance persists state independently of
the original browser session/cookies — treat it as a diagnostic fallback, not
a substitute for capturing ``env_state`` during the run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FINAL_ANSWER_PLACEHOLDER = "N/A"
_TRAILING_TASK_RE = re.compile(r"_((?:v\d+\.)?[a-zA-Z0-9][a-zA-Z0-9_-]*)\.json$")


@dataclass(frozen=True)
class LoadedAGISDKTrajectory:
    trajectory_path: Path
    task_ref: str
    task_text: str
    final_answer: str
    env_state: dict[str, Any] | None
    env_state_source: str  # "captured" | "live_fetch" | "missing"
    num_steps: int
    start_time: str | None
    end_time: str | None
    llm_prompt_tokens: int | None
    llm_completion_tokens: int | None
    llm_total_tokens: int | None


def infer_task_ref(payload: dict[str, Any], trajectory_path: Path) -> str:
    """Infer the canonical agisdk task reference (e.g. ``v2.dashdish-1``)."""
    raw = str(payload.get("task_id", "") or "").strip()
    if raw and raw.lower() != "unknown":
        return raw[5:] if raw.lower().startswith("task_") else raw

    m = _TRAILING_TASK_RE.search(trajectory_path.name)
    if m:
        return m.group(1)

    raise ValueError(
        f"Could not infer an agisdk task reference from trajectory JSON or "
        f"filename: {trajectory_path.name}. Set a 'task_id' field, e.g. "
        "'v2.dashdish-1'."
    )


def _env_state_from_steps(steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Look for env_state attached to any step's metadata, most recent first."""
    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        metadata = step.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("env_state"), dict):
            return metadata["env_state"]
        if step.get("step_type") == "env_state" and isinstance(step.get("env_state"), dict):
            return step["env_state"]
    return None


def _extract_env_state(payload: dict[str, Any]) -> dict[str, Any] | None:
    top_level = payload.get("env_state")
    if isinstance(top_level, dict):
        return top_level
    steps = payload.get("steps")
    if isinstance(steps, list):
        return _env_state_from_steps(steps)
    return None


def fetch_env_state_live(start_url: str, timeout_ms: int = 15000) -> dict[str, Any]:
    """Best-effort live re-fetch of ``<start_url>/finish``.

    Mirrors ``agisdk.REAL.browsergym.webclones.base.AbstractWebCloneTask.get_finish_json``
    verbatim (headless navigate + read the ``<pre>`` JSON blob), reimplemented here
    without a live Playwright ``Page``/session since evaluation happens post-hoc.
    """
    from playwright.sync_api import sync_playwright

    finish_url = start_url.rstrip("/") + "/finish"
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(finish_url, timeout=timeout_ms)
            page.wait_for_load_state("networkidle", timeout=timeout_ms)
            pre_element = page.wait_for_selector("pre", timeout=timeout_ms)
            if pre_element is None:
                raise ValueError(f"No <pre> state payload found at {finish_url}")
            raw_text = pre_element.inner_text()
            try:
                return json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {finish_url}: {exc}") from exc
        finally:
            browser.close()


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_adk_trajectory(
    trajectory_path: str | Path,
    *,
    start_url: str | None = None,
    allow_live_fetch: bool = False,
    live_fetch_timeout_ms: int = 15000,
) -> LoadedAGISDKTrajectory:
    """Parse an ADK trajectory JSON produced for an agisdk (REAL-benchmark) task.

    Args:
        trajectory_path: path to the trajectory JSON.
        start_url: webclone base URL, used only for the ``allow_live_fetch`` fallback.
        allow_live_fetch: if the trajectory has no captured ``env_state``, attempt a
            best-effort live re-fetch of ``<start_url>/finish``.
        live_fetch_timeout_ms: timeout for the live fallback fetch.
    """
    path = Path(trajectory_path)
    payload = _read_json(path)

    task_ref = infer_task_ref(payload, path)
    steps = payload.get("steps") or []
    if not isinstance(steps, list):
        raise ValueError(f"Invalid 'steps' format in {path}")

    env_state = _extract_env_state(payload)
    env_state_source = "captured" if env_state is not None else "missing"

    if env_state is None and allow_live_fetch and start_url:
        try:
            env_state = fetch_env_state_live(start_url, timeout_ms=live_fetch_timeout_ms)
            env_state_source = "live_fetch"
        except Exception:
            env_state_source = "missing"

    usage = payload.get("llm_usage") if isinstance(payload.get("llm_usage"), dict) else {}

    return LoadedAGISDKTrajectory(
        trajectory_path=path,
        task_ref=task_ref,
        task_text=str(payload.get("initial_question", "") or "").strip(),
        final_answer=str(payload.get("final_answer", "") or "").strip(),
        env_state=env_state,
        env_state_source=env_state_source,
        num_steps=len(steps),
        start_time=payload.get("start_time"),
        end_time=payload.get("end_time"),
        llm_prompt_tokens=usage.get("prompt_tokens"),
        llm_completion_tokens=usage.get("completion_tokens"),
        llm_total_tokens=usage.get("total_tokens"),
    )


def is_completed_trajectory(loaded: LoadedAGISDKTrajectory) -> bool:
    answer = loaded.final_answer.strip()
    return bool(answer) and answer != FINAL_ANSWER_PLACEHOLDER


__all__ = [
    "LoadedAGISDKTrajectory",
    "load_adk_trajectory",
    "infer_task_ref",
    "fetch_env_state_live",
    "is_completed_trajectory",
    "FINAL_ANSWER_PLACEHOLDER",
]
