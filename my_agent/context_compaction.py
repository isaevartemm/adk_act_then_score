"""Rewrite LLM request contents: keep task + submit_plan prefix, summary, recent tail."""

from __future__ import annotations

import logging
from typing import List, Tuple

from google.genai import types

logger = logging.getLogger(__name__)


def _function_response_names(content: types.Content) -> List[str]:
    names: List[str] = []
    for part in content.parts or []:
        fr = getattr(part, "function_response", None)
        if fr is None:
            continue
        n = getattr(fr, "name", None)
        if n:
            names.append(str(n))
    return names


def _is_pure_function_response_user(content: types.Content) -> bool:
    """True if this turn is user role and every part is a function_response (tool result)."""
    if content.role != "user":
        return False
    parts = content.parts or []
    if not parts:
        return False
    for part in parts:
        if getattr(part, "function_response", None) is None:
            return False
    return True


def _adjust_tail_start_for_tool_pairs(
    contents: List[types.Content], t_start: int, p_end: int
) -> int:
    """
    Ensure the verbatim tail does not start on orphaned tool results.

    OpenAI (and LiteLLM) require each tool / function_response user turn to follow an
    assistant message with matching tool_calls. _tail_start_index() keys off *user*
    roles only, so it can point at a function_response block while dropping the
    preceding model turn — that yields 400 Invalid parameter: role 'tool' ...
    """
    while t_start > p_end and _is_pure_function_response_user(contents[t_start]):
        t_start -= 1
    return t_start


def _prefix_exclusive_end(contents: List[types.Content], *, enable_reasoning: bool) -> int:
    """
    Return end index (exclusive) for preserved prefix: initial user message and,
    if reasoning, all contents through submit_plan function_response.
    """
    n = len(contents)
    if n == 0:
        return 0

    first_user: int | None = None
    for i, c in enumerate(contents):
        if c.role == "user":
            first_user = i
            break
    if first_user is None:
        return 0

    if not enable_reasoning:
        return first_user + 1

    end = first_user + 1
    saw_submit_plan = False
    for i in range(n):
        for name in _function_response_names(contents[i]):
            if name == "submit_plan":
                saw_submit_plan = True
                end = i + 1
    if not saw_submit_plan:
        return first_user + 1
    return end


def _tail_start_index(contents: List[types.Content], recent_user_turns: int) -> int:
    """First index to keep as verbatim tail (last R user messages)."""
    if recent_user_turns < 1:
        return len(contents)
    user_indexes = [i for i, c in enumerate(contents) if c.role == "user"]
    if not user_indexes:
        return len(contents)
    if len(user_indexes) <= recent_user_turns:
        return user_indexes[0]
    return user_indexes[-recent_user_turns]


def compact_contents(
    contents: List[types.Content],
    *,
    summary_text: str,
    enable_reasoning: bool,
    recent_user_turns: int,
) -> Tuple[List[types.Content], bool]:
    """
    Return (new_contents, did_change).

    Inserts one user Content with summary between preserved prefix and tail.
    """
    if not contents or not summary_text.strip():
        return contents, False

    p_end = _prefix_exclusive_end(contents, enable_reasoning=enable_reasoning)
    t_start = _tail_start_index(contents, recent_user_turns)
    t_start = _adjust_tail_start_for_tool_pairs(contents, t_start, p_end)

    if t_start <= p_end:
        return contents, False

    summary_content = types.Content(
        role="user",
        parts=[
            types.Part(
                text=(
                    "[CONTEXT_SUMMARY — prior turns compressed]\n"
                    f"{summary_text.strip()}\n"
                    "[END CONTEXT_SUMMARY]\n"
                    "[RECENT_VERBATIM_HISTORY_FOLLOWS]"
                )
            )
        ],
    )
    new_contents = contents[:p_end] + [summary_content] + contents[t_start:]
    logger.info(
        "Context compaction: contents %d -> %d (prefix_end=%d tail_start=%d)",
        len(contents),
        len(new_contents),
        p_end,
        t_start,
    )
    return new_contents, True
