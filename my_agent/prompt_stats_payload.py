"""Build per-step observation / prompt-adjacent statistics from trajectory JSON dicts.

Used by trajectory logging during ``adk eval`` (must live under ``my_agent`` so the
subprocess can import it without ``standalone_eval`` on ``sys.path``).
"""

from __future__ import annotations

import json
import os
from typing import Any


def _len_json(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        return 0


def _str_len(s: Any) -> int:
    if s is None:
        return 0
    return len(str(s))


def _approx_model_tool_result_chars(mtr: Any) -> int:
    """Rough size of the structured tool payload shown to the model."""
    if not isinstance(mtr, dict):
        return 0
    total = 0
    for key, val in mtr.items():
        if key == "actions":
            total += _len_json(val)
        else:
            total += _str_len(val)
    return total


def _build_compaction_summary(compactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Short list for sidecars (full summaries can be long)."""
    out: list[dict[str, Any]] = []
    for i, ev in enumerate(compactions):
        if not isinstance(ev, dict):
            continue
        summ = ev.get("summary") or ""
        out.append(
            {
                "index": i,
                "model_invocation": ev.get("model_invocation"),
                "at_trajectory_step_id": ev.get("at_trajectory_step_id"),
                "config": ev.get("config"),
                "summary_excerpt": (str(summ)[:2000] + "…") if len(str(summ)) > 2000 else str(summ),
            }
        )
    return out


def build_prompt_stats_payload(traj_json: dict[str, Any], source_name: str) -> dict[str, Any]:
    """Return a JSON-serializable dict with per-step size stats."""
    initial_q = traj_json.get("initial_question") or ""
    steps_in = traj_json.get("steps") or []
    compactions_raw = traj_json.get("context_compactions") or []
    compactions = [c for c in compactions_raw if isinstance(c, dict)]
    context_compaction_summary = _build_compaction_summary(compactions)

    recent_tail_steps = int(os.environ.get("WEBAGENT_CONTEXT_STATS_RECENT_STEPS", "24"))
    numeric_ids = [
        int(s["step_id"])
        for s in steps_in
        if isinstance(s, dict) and isinstance(s.get("step_id"), int)
    ]
    max_sid = max(numeric_ids, default=0)
    stub_if_le: int | None = None
    if compactions and max_sid > 0 and recent_tail_steps >= 0:
        stub_if_le = max(0, max_sid - recent_tail_steps)

    rows: list[dict[str, Any]] = []
    max_md = 0
    max_html = 0
    max_actions_json = 0

    for step in steps_in:
        if not isinstance(step, dict):
            continue
        stype = str(step.get("step_type") or "")
        pd = step.get("page_description") or {}
        md = pd.get("markdown") if isinstance(pd, dict) else ""
        html = pd.get("html") if isinstance(pd, dict) else ""
        actions = pd.get("actions") if isinstance(pd, dict) else None
        if not isinstance(actions, list):
            actions = []

        md_len = _str_len(md)
        html_len = _str_len(html)
        act_json_len = _len_json(actions)
        max_md = max(max_md, md_len)
        max_html = max(max_html, html_len)
        max_actions_json = max(max_actions_json, act_json_len)

        meta = step.get("metadata")
        meta_len = _len_json(meta) if meta is not None else 0

        prompt_field = None
        mtr = None
        if isinstance(meta, dict):
            mtr = meta.get("model_tool_result")
            for key in ("llm_input", "input_prompt", "prompt", "model_input"):
                if key in meta and meta[key] is not None:
                    prompt_field = meta[key]
                    break
        prompt_extra_len = _str_len(prompt_field) if prompt_field is not None else 0

        if mtr is None and stype == "page_description" and (md or actions):
            mtr = {
                "url": step.get("url") or "",
                "markdown": str(md),
                "actions": actions,
                "_reconstructed": True,
            }

        step_id = step.get("step_id")
        prompt_view_compacted = False
        if (
            stub_if_le is not None
            and isinstance(step_id, int)
            and step_id <= stub_if_le
            and compactions
            and stype in ("page_description", "action")
        ):
            prompt_view_compacted = True
            last_idx = len(compactions) - 1
            mtr = {
                "_prompt_stats_compacted": True,
                "compaction_index": last_idx,
                "note": (
                    "Older steps are folded into context summaries in the live LLM prompt "
                    f"(see context_compaction_summary; trajectory JSON retains full model_tool_result)."
                ),
            }

        if isinstance(mtr, dict) and mtr:
            approx_observation_chars = _approx_model_tool_result_chars(mtr)
        else:
            approx_observation_chars = md_len + act_json_len

        row: dict[str, Any] = {
            "step_id": step_id,
            "step_type": stype,
            "url_len": _str_len(step.get("url")),
            "markdown_len": md_len,
            "html_len": html_len,
            "actions_count": len(actions),
            "actions_json_len": act_json_len,
            "metadata_json_len": meta_len,
            "approx_observation_chars_markdown_plus_actions_json": approx_observation_chars,
        }
        if prompt_view_compacted:
            row["prompt_view_compacted"] = True
        if prompt_extra_len:
            row["metadata_prompt_field_len"] = prompt_extra_len
        if mtr is not None:
            row["tool_response_to_model"] = mtr
            row["tool_response_to_model_text"] = json.dumps(
                mtr, ensure_ascii=False, indent=2
            )
        rows.append(row)

    notes_parts = [
        "Per step, tool_response_to_model(_text) reflects the effective prompt view when context "
        "summarization ran: older steps may show a compaction stub (prompt_view_compacted) while "
        "the trajectory JSON keeps full observations.",
        "approx_observation_chars_markdown_plus_actions_json uses the tool_response_to_model payload "
        "size when present. It is NOT the full chat prompt.",
        "Steps with _reconstructed: true were computed from stored trajectory only (older runs).",
        "HTML is kept only in trajectory page_description for offline eval.",
        f"Compaction stub threshold: last {recent_tail_steps} trajectory steps by step_id keep full "
        "tool_response_to_model in this sidecar when context_compactions is non-empty "
        f"(WEBAGENT_CONTEXT_STATS_RECENT_STEPS={recent_tail_steps}).",
    ]

    result: dict[str, Any] = {
        "source_file": source_name,
        "session_id": traj_json.get("session_id"),
        "task_id": traj_json.get("task_id"),
        "initial_question_len": _str_len(initial_q),
        "steps": rows,
        "totals": {
            "num_steps": len(rows),
            "max_markdown_len": max_md,
            "max_html_len": max_html,
            "max_actions_json_len": max_actions_json,
        },
        "notes": " ".join(notes_parts),
    }
    if context_compaction_summary:
        result["context_compaction_summary"] = context_compaction_summary
    return result
