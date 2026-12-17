"""Load a WebArena trajectory JSON and return objects expected by the evaluators.

  trajectory  – list ending with a fake "stop action" dict that carries the
                final_answer under the key "answer".

  page        – PseudoPage wrapping a headless Playwright Page whose HTML
                content is pre-loaded from the last page_description step.
                Its .url property returns the real URL from that step, so
                URLEvaluator works correctly even though Playwright's own
                page.url would say "about:blank" after set_content().

  client      – None  (no live CDP session needed for string / URL / static
                HTML evaluation).

Trajectory JSON format
----------------------
{
  "session_id": "...",
  "task_id": "125",
  "initial_question": "...",
  "final_answer": "...",          <- becomes trajectory[-1]["answer"]
  "steps": [
    {
      "step_id": 0,
      "step_type": "initial_page",
      "url": "http://...",
      ...
    },
    {
      "step_id": 1,
      "step_type": "page_description",
      "url": "http://...",        <- becomes page.url
      "page_description": {
        "markdown": "...",
        "html": "...",            <- loaded into the headless browser
        "actions": [...]
      },
      ...
    }
  ],
  "screenshots_dir": "..."
}
"""
from __future__ import annotations

import json
import textwrap
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

from playwright.sync_api import sync_playwright, Page

from .helper_functions import PseudoPage

Trajectory = list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_trajectory(
    trajectory_path: str | Path,
) -> tuple[Trajectory, PseudoPage]:
    """Parse a trajectory JSON and return *(trajectory, page)*.

    The returned ``page`` keeps the Playwright browser **open**.  When you
    are done evaluating, call ``page.original_page.context.browser.close()``
    or use :func:`open_trajectory` as a context manager instead.
    """
    data = _read_json(trajectory_path)
    trajectory = _build_trajectory(data)
    page = _build_page(data)
    return trajectory, page


@contextmanager
def open_trajectory(
    trajectory_path: str | Path,
) -> Generator[tuple[Trajectory, PseudoPage], None, None]:
    """Context-manager variant that closes the browser on exit.

    Usage::

        with open_trajectory("my_trajectory.json") as (trajectory, page):
            evaluator = evaluator_router("config.json")
            score = evaluator(trajectory, "config.json", page)
        # browser is closed here
    """
    data = _read_json(trajectory_path)
    trajectory = _build_trajectory(data)

    last_step = _get_last_page_description(data)
    stored_html: str = last_step["page_description"]["html"]
    stored_url: str = last_step["url"]
    stored_pages = _build_stored_pages(data)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        pw_page: Page = context.new_page()
        pw_page.set_content(stored_html, wait_until="domcontentloaded")
        page = PseudoPage(pw_page, stored_url, stored_pages)
        try:
            yield trajectory, page
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_trajectory(data: dict[str, Any]) -> Trajectory:
    """Build a two-element trajectory: [state_placeholder, stop_action]."""
    state_placeholder: dict[str, Any] = {"observation": {}, "info": {}}
    stop_action: dict[str, Any] = {
        "answer": data.get("final_answer") or "",
        "task_id": data.get("task_id"),
        "session_id": data.get("session_id"),
    }
    return [state_placeholder, stop_action]


def _build_stored_pages(data: dict[str, Any]) -> dict[str, str]:
    """Return a {url: html} map for every page_description step in the trajectory."""
    pages: dict[str, str] = {}
    for step in data.get("steps", []):
        if step.get("step_type") != "page_description":
            continue
        url: str = step.get("url", "")
        html: str = step.get("page_description", {}).get("html", "")
        if url and html:
            pages[url] = html
    return pages


_EMPTY_PAGE_DESCRIPTION_STEP = {
    "step_type": "page_description",
    "url": "",
    "page_description": {"html": "<html><body></body></html>", "markdown": "", "actions": []},
}


def _get_last_page_description(data: dict[str, Any]) -> dict[str, Any]:
    """Return the last step whose step_type is 'page_description'."""
    page_desc_steps = [
        s for s in data["steps"] if s.get("step_type") == "page_description"
    ]
    if page_desc_steps:
        return page_desc_steps[-1]

    initial_steps = [s for s in data["steps"] if s.get("step_type") == "initial_page"]
    if initial_steps:
        fallback = dict(_EMPTY_PAGE_DESCRIPTION_STEP)
        fallback["url"] = initial_steps[-1].get("url", "")
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "Trajectory has no 'page_description' step; falling back to empty page mock "
            "(url=%r). string_match will still score final_answer correctly.",
            fallback["url"],
        )
        return fallback

    if data.get("steps"):
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "Trajectory has no 'page_description' or 'initial_page' step (only non-page "
            "steps such as %s); using empty page mock with no URL.",
            ", ".join(sorted({s.get('step_type', '?') for s in data["steps"]})),
        )
        return dict(_EMPTY_PAGE_DESCRIPTION_STEP)

    raise ValueError(
        "Trajectory has no 'page_description' or 'initial_page' step; "
        "cannot build a page mock."
    )


def _build_page(data: dict[str, Any]) -> PseudoPage:
    """Launch a headless browser, load the stored HTML, wrap in PseudoPage.

    NOTE: The browser stays open.  Use :func:`open_trajectory` to close it
    automatically, or call ``page.original_page.context.browser.close()``
    manually.
    """
    last_step = _get_last_page_description(data)
    stored_html: str = last_step["page_description"]["html"]
    stored_url: str = last_step["url"]
    stored_pages = _build_stored_pages(data)

    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True)
    context = browser.new_context()
    pw_page: Page = context.new_page()
    pw_page.set_content(stored_html, wait_until="domcontentloaded")

    return PseudoPage(pw_page, stored_url, stored_pages)
