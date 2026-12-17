"""LLM-based progress summarization for context compaction (WEBAGENT_ENABLE_CONTEXT_SUMMARY)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from my_agent.model_config import litellm_completion_kwargs, load_model_config

logger = logging.getLogger(__name__)

# Summarizer system instruction: WebArena-shaped memory schema (natural language under fixed headings).
SUMMARIZER_SYSTEM_INSTRUCTION = """You summarize trajectories for a WebArena-style web-browsing agent.

Output MUST use this exact heading structure (natural language under each heading; keep each section short):

Task_remainder:
- What is left to satisfy the user's task (one or two lines max).

SitesVisited:
- Bullet list of URLs (or \"same as previous\" if unchanged) where the agent actually ran page_description / actions.

FromTrajectory_facts:
- Only what is supported by the log: pages seen, fields filled, clicks with the given targets, errors, navigation blocks. Quote short exact strings when needed (names, titles, SKUs).

Successful_actions:
- bullets: target (+ value if any) → brief outcome (success/error from log).

Failures_blockers:
- bullets: what failed, error text, or why progress stalled (only if in log).

Open_subgoals:
- Concrete next steps implied by the task that are NOT yet done in the log.

Inferred_uncertain:
- Optional. Prefix every line with \"Maybe:\". Use only when the log is ambiguous. If nothing uncertain, write \"None.\"

Rules:
- Do not invent UI, pages, or outcomes not present in the trajectory text.
- Do not claim the task is fully done unless the log clearly shows the answer or completion.
- The agent's valid click/type targets come from the latest actions list in the log; do not invent targets.
- Prefer \"need scroll / need url change / need another page_description\" over guessing hidden elements."""

# Bound summarizer input size (characters) to keep auxiliary calls predictable.
_MAX_TRAJECTORY_CHARS = 120_000


def _clip(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + f"\n\n[... clipped to {max_chars} chars ...]"


def build_trajectory_digest_for_summary(
    steps: List[Any],
    *,
    max_chars: int = _MAX_TRAJECTORY_CHARS,
) -> str:
    """Turn trajectory steps into plain text for the summarizer model."""
    lines: List[str] = []
    for step in steps:
        stype = getattr(step, "step_type", None) or (step.get("step_type") if isinstance(step, dict) else "")
        sid = getattr(step, "step_id", None)
        if sid is None and isinstance(step, dict):
            sid = step.get("step_id")
        url = getattr(step, "url", None) or (step.get("url") if isinstance(step, dict) else "") or ""

        if stype == "page_description":
            pd = getattr(step, "page_description", None)
            if pd is None and isinstance(step, dict):
                pd = step.get("page_description")
            md = ""
            actions_preview = ""
            if pd is not None:
                if hasattr(pd, "markdown"):
                    md = pd.markdown or ""
                elif isinstance(pd, dict):
                    md = str(pd.get("markdown") or "")
                acts = getattr(pd, "actions", None) if pd is not None else None
                if acts is None and isinstance(pd, dict):
                    acts = pd.get("actions")
                if isinstance(acts, list):
                    targets = [str(a.get("target", "")) for a in acts if isinstance(a, dict)][:40]
                    actions_preview = ", ".join(targets)
            lines.append(
                f"[step {sid}] page_description url={url}\n"
                f"markdown:\n{_clip(md, 8000)}\n"
                f"action_targets(sample): {actions_preview}\n"
            )
        elif stype == "action":
            ad = getattr(step, "action_details", None)
            if ad is None and isinstance(step, dict):
                ad = step.get("action_details")
            tgt = val = stat = err = ""
            if ad is not None:
                if hasattr(ad, "target"):
                    tgt, val, stat = ad.target or "", ad.value, ad.status or ""
                    err = ad.error_message or ""
                elif isinstance(ad, dict):
                    tgt = str(ad.get("target") or "")
                    val = ad.get("value")
                    stat = str(ad.get("status") or "")
                    err = str(ad.get("error_message") or "")
            lines.append(
                f"[step {sid}] perform_action url={url} target={tgt!r} value={val!r} status={stat!r} err={err!r}\n"
            )

    raw = "\n".join(lines)
    return _clip(raw, max_chars)


def _default_summary_text(digest: str) -> str:
    """Cheap fallback if no LLM is available."""
    return (
        "[Heuristic summary] Trajectory digest length "
        f"{len(digest)} chars. Key events could not be LLM-summarized; "
        "enable litellm / API for WEBAGENT_CONTEXT_SUMMARY."
    )


def _summarizer_temperature(model_name: str) -> float:
    """
    LiteLLM / OpenAI: gpt-5 (incl. mini, codex) only allow temperature=1.
    gpt-5.1 allows other values when reasoning_effort is 'none' (default).
    """
    m = model_name.lower()
    if "gpt-5.1" in m:
        return 0.2
    if "gpt-5" in m:
        return 1.0
    return 0.2


async def summarize_progress(
    *,
    trajectory_digest: str,
    initial_question: str,
    submit_plan: Optional[Dict[str, Any]],
    model: Optional[str] = None,
) -> str:
    """
    Produce a structured WebArena-shaped memory summary (see SUMMARIZER_SYSTEM_INSTRUCTION).

    Uses litellm.acompletion when importable; otherwise a stub string.
    """
    plan_blob = ""
    if submit_plan:
        try:
            plan_blob = json.dumps(submit_plan, ensure_ascii=False, indent=2)[:6000]
        except (TypeError, ValueError):
            plan_blob = str(submit_plan)[:6000]

    user = (
        "Task (user question):\n"
        f"{initial_question or '(none)'}\n\n"
        "Initial plan (if any):\n"
        f"{plan_blob or '(none)'}\n\n"
        "Trajectory (page observations and actions):\n"
        f"{trajectory_digest}\n\n"
        "Produce the summary using ONLY the headings described in your system instructions. "
        "Keep the whole summary under ~2000 words unless the task explicitly requires many quoted strings.\n"
        "Do not invent facts not supported by the trajectory."
    )

    model_override = (model or os.environ.get("WEBAGENT_CONTEXT_SUMMARY_MODEL") or "").strip()

    try:
        import litellm  # type: ignore[import-untyped]

        if model_override:
            completion_kwargs: Dict[str, Any] = {"model": model_override}
            model_name_for_temp = model_override
        else:
            agent_cfg = load_model_config(validate_credentials=False)
            completion_kwargs = litellm_completion_kwargs(agent_cfg)
            model_name_for_temp = agent_cfg.litellm_model

        resp = await litellm.acompletion(
            **completion_kwargs,
            messages=[
                {"role": "system", "content": SUMMARIZER_SYSTEM_INSTRUCTION},
                {"role": "user", "content": user},
            ],
            max_tokens=4000,
            temperature=_summarizer_temperature(model_name_for_temp),
        )
        text = ""
        if isinstance(resp, dict):
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = (msg.get("content") or "").strip()
        elif resp is not None and getattr(resp, "choices", None):
            ch0 = resp.choices[0]
            msg = getattr(ch0, "message", None)
            if msg is not None:
                text = (getattr(msg, "content", None) or "").strip()
        if text:
            return text
    except Exception as e:
        logger.warning("Context summarizer LLM call failed: %s", e)

    return _default_summary_text(trajectory_digest)
