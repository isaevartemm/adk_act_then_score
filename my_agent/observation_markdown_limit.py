"""Cap page-observation markdown size (in tokens) for the LLM tool payload."""

from __future__ import annotations

import os
from typing import Optional

_TRUNCATION_NOTICE = "\n\n...[observation markdown truncated for model context]"

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover
    _ENC = None


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


def observation_markdown_token_limit() -> int:
    """Tokens allowed for ``markdown`` in each page_description tool result."""
    if _env_truthy("WEBAGENT_ENABLE_CONTEXT_SUMMARY"):
        return 6000
    return 4000


def truncate_markdown_for_model(markdown: str, max_tokens: Optional[int] = None) -> str:
    if not markdown:
        return markdown
    limit = observation_markdown_token_limit() if max_tokens is None else max_tokens
    if limit <= 0:
        return markdown

    if _ENC is not None:
        suffix_toks = len(_ENC.encode(_TRUNCATION_NOTICE))
        main_limit = max(0, limit - suffix_toks)
        ids = _ENC.encode(markdown)
        if len(ids) <= main_limit:
            return markdown
        return _ENC.decode(ids[:main_limit]) + _TRUNCATION_NOTICE

    notice_len = len(_TRUNCATION_NOTICE)
    main_chars = max(0, limit * 4 - notice_len)
    if len(markdown) <= main_chars:
        return markdown
    return markdown[:main_chars] + _TRUNCATION_NOTICE


def observation_tool_result_with_markdown_limit(tool_result: dict) -> dict:
    """Return a shallow copy with ``markdown`` truncated per ``observation_markdown_token_limit``."""
    md = tool_result.get("markdown")
    if not isinstance(md, str) or not md:
        return tool_result
    return {**tool_result, "markdown": truncate_markdown_for_model(md)}
