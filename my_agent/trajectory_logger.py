"""
Trajectory Logger for ADK WebArena Agent.

Collects step-by-step execution data including screenshots, page descriptions,
available actions, and action execution details for generating HTML trajectory reports.
"""

import asyncio
import atexit
import json
import logging
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)

# Written to trajectory JSON when no final answer is available yet (instead of null).
FINAL_ANSWER_PLACEHOLDER = "N/A"


def _maybe_int(value: Any) -> Optional[int]:
    """Best-effort integer conversion for usage counters."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return int(float(s))
        except ValueError:
            return None
    return None


def _usage_value(usage: Any, key: str) -> Optional[int]:
    """Read one usage field from dict-like or object-like metadata."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        return _maybe_int(usage.get(key))
    return _maybe_int(getattr(usage, key, None))


def _extract_token_counts(usage: Any) -> tuple[int, int, int]:
    """Return (prompt, completion, total) token counts from mixed schemas."""
    prompt = (
        _usage_value(usage, "prompt_token_count")
        or _usage_value(usage, "prompt_tokens")
        or _usage_value(usage, "input_tokens")
    )
    completion = (
        _usage_value(usage, "candidates_token_count")
        or _usage_value(usage, "completion_tokens")
        or _usage_value(usage, "output_tokens")
    )
    total = (
        _usage_value(usage, "total_token_count")
        or _usage_value(usage, "total_tokens")
    )
    if total is None and (prompt is not None or completion is not None):
        total = (prompt or 0) + (completion or 0)
    return prompt or 0, completion or 0, total or 0

def _sanitize_path_segment(name: str, max_len: int = 120) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "").strip())
    return s[:max_len] if s else "x"


def screenshots_case_key(session_id: str, task_id: str) -> str:
    """
    Directory name under screenshots/ per eval case, e.g. case_24 or case_session_<id>.
    """
    tid = (task_id or "").strip()
    if tid and tid != "unknown":
        raw = tid[5:] if tid.startswith("task_") else tid
        raw = _sanitize_path_segment(raw, max_len=80)
        if not raw or raw == "x":
            raw = "unknown_id"
        return f"case_{raw}"
    sid = _sanitize_path_segment(session_id, max_len=80)
    return f"case_session_{sid}"


@dataclass
class PageDescriptionData:
    """Data structure for page description."""
    markdown: str = ""
    html: str = ""
    actions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ActionDetails:
    """Data structure for action execution details."""
    target: str = ""
    value: Optional[str] = None
    status: str = ""
    error_message: Optional[str] = None


@dataclass
class TrajectoryStep:
    """A single step in the agent's trajectory."""
    step_id: int
    timestamp: str
    step_type: str  # "initial_page", "page_description", "action", "submit_plan", "reflect_step"
    url: str = ""
    screenshot_path: Optional[str] = None
    screenshot_base64: Optional[str] = None
    page_description: Optional[PageDescriptionData] = None
    action_details: Optional[ActionDetails] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_screenshots: bool = True) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "step_id": self.step_id,
            "timestamp": self.timestamp,
            "step_type": self.step_type,
            "url": self.url,
            "metadata": self.metadata
        }
        if include_screenshots:
            if self.screenshot_path is not None:
                result["screenshot_path"] = self.screenshot_path
        if self.page_description:
            result["page_description"] = asdict(self.page_description)
        if self.action_details:
            result["action_details"] = asdict(self.action_details)
        return result


class SessionTrajectory:
    """Trajectory data for a single session/task."""

    def __init__(
        self,
        session_id: str,
        task_id: Optional[str] = None,
        output_dir: Optional[str] = None,
        include_screenshots: bool = True,
        write_prompt_stats: bool = False,
        prompt_stats_subdir: str = "prompt_stats",
    ):
        self.session_id = session_id
        self.task_id = task_id or "unknown"
        self.steps: List[TrajectoryStep] = []
        self.start_time = datetime.now().isoformat()
        self.end_time: Optional[str] = None
        self.output_dir = output_dir or os.path.join("eval_sets", "trajectories")
        self._step_counter = 0
        self._enabled = True
        self._include_screenshots = include_screenshots
        self._write_prompt_stats = write_prompt_stats
        self._prompt_stats_subdir = prompt_stats_subdir or "prompt_stats"
        self._saved = False
        self.initial_question: Optional[str] = None
        self.final_answer: Optional[str] = None
        # For benchmarks whose validator scores server-side app state (e.g. agisdk/
        # REAL-benchmark's WebCloneEvaluator) rather than the final page HTML/URL.
        # Captured by navigating to `<start_url>/finish` before the browser closes;
        # see standalone_eval/agisdk/README.md for the exact contract.
        self.env_state: Optional[Dict[str, Any]] = None
        # Latest submit_plan result (also appears under steps). Set when reasoning mode logs submit_plan.
        self.submit_plan: Optional[Dict[str, Any]] = None
        # Written by context compaction (WEBAGENT_ENABLE_CONTEXT_SUMMARY); embedded in saved JSON.
        self.context_compactions: List[Dict[str, Any]] = []
        # Cumulative LLM token usage from model callbacks.
        self.prompt_token_total: int = 0
        self.completion_token_total: int = 0
        self.total_token_total: int = 0

    def record_context_compaction(self, event: Dict[str, Any]) -> None:
        """Append one compaction record for prompt-stats and analysis (full steps stay intact)."""
        self.context_compactions.append(dict(event))

    def accumulate_llm_usage(self, usage: Any) -> None:
        """Aggregate token usage from one model response."""
        prompt, completion, total = _extract_token_counts(usage)
        if prompt <= 0 and completion <= 0 and total <= 0:
            return
        self.prompt_token_total += prompt
        self.completion_token_total += completion
        if total > 0:
            self.total_token_total += total
        else:
            self.total_token_total += prompt + completion

    def disable(self):
        """Disable trajectory logging for this session."""
        self._enabled = False

    def enable(self):
        """Enable trajectory logging for this session."""
        self._enabled = True

    def is_enabled(self) -> bool:
        """Check if trajectory logging is enabled."""
        return self._enabled

    def _screenshots_dir(self) -> str:
        case = screenshots_case_key(self.session_id, self.task_id)
        d = os.path.join(self.output_dir, "screenshots", case)
        os.makedirs(d, exist_ok=True)
        return d

    async def capture_screenshot(self, page, step_id: int) -> tuple[Optional[str], Optional[str]]:
        """
        Save a viewport screenshot as PNG under output_dir/screenshots/<case_key>/.

        Returns:
            (path relative to output_dir, None) — base64 is not used for new trajectories.
        """
        if not self._enabled or not self._include_screenshots:
            return None, None

        try:
            shot_dir = self._screenshots_dir()
            filename = f"step_{step_id:04d}.png"
            abs_png = os.path.join(shot_dir, filename)
            await page.screenshot(path=abs_png, full_page=False)
            rel = os.path.relpath(abs_png, self.output_dir).replace("\\", "/")
            logger.debug("Screenshot saved %s", rel)
            return rel, None

        except Exception as e:
            logger.warning("Failed to capture screenshot: %s", e)
            return None, None

    def add_step(
        self,
        step_type: str,
        url: str = "",
        screenshot_path: Optional[str] = None,
        screenshot_base64: Optional[str] = None,
        page_description: Optional[PageDescriptionData] = None,
        action_details: Optional[ActionDetails] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> TrajectoryStep:
        """
        Add a new step to the trajectory.

        Args:
            step_type: Type of step ("initial_page", "page_description", "action",
                "submit_plan", "reflect_step")
            url: Current page URL
            screenshot_path: Path to screenshot file
            screenshot_base64: Base64 encoded screenshot
            page_description: Page description data
            action_details: Action execution details
            metadata: Additional metadata

        Returns:
            The created TrajectoryStep
        """
        if not self._enabled:
            return TrajectoryStep(
                step_id=-1,
                timestamp=datetime.now().isoformat(),
                step_type=step_type
            )

        step = TrajectoryStep(
            step_id=self._step_counter,
            timestamp=datetime.now().isoformat(),
            step_type=step_type,
            url=url,
            screenshot_path=screenshot_path,
            screenshot_base64=screenshot_base64,
            page_description=page_description,
            action_details=action_details,
            metadata=metadata or {}
        )

        self.steps.append(step)
        self._step_counter += 1

        logger.info(f"Trajectory step {step.step_id} added: {step_type} at {url}")
        return step

    async def log_initial_page(self, page, url: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Log the initial page load.

        Args:
            page: Playwright page object
            url: Page URL
            metadata: Additional metadata
        """
        if not self._enabled:
            return

        screenshot_path, screenshot_base64 = await self.capture_screenshot(page, self._step_counter)

        self.add_step(
            step_type="initial_page",
            url=url,
            screenshot_path=screenshot_path,
            screenshot_base64=screenshot_base64,
            metadata=metadata or {}
        )

    async def log_page_description(
        self,
        page,
        url: str,
        markdown: str,
        actions: List[Dict[str, Any]],
        html: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        model_tool_result: Optional[Dict[str, Any]] = None,
    ):
        """
        Log a page description call.

        Args:
            page: Playwright page object
            url: Page URL
            markdown: Markdown representation of the page (full document for reports)
            actions: List of available actions
            html: Raw HTML content (stored in trajectory for standalone_eval, not sent to LLM)
            metadata: Additional metadata
            model_tool_result: Exact tool payload shown to the LLM (if None, derived from markdown).
        """
        if not self._enabled:
            return

        screenshot_path, screenshot_base64 = await self.capture_screenshot(page, self._step_counter)

        page_desc = PageDescriptionData(
            markdown=markdown,
            html=html,
            actions=actions
        )

        meta = dict(metadata or {})
        if model_tool_result is not None:
            meta["model_tool_result"] = dict(model_tool_result)
        else:
            meta["model_tool_result"] = {
                "url": url,
                "markdown": markdown,
                "actions": actions,
            }

        self.add_step(
            step_type="page_description",
            url=url,
            screenshot_path=screenshot_path,
            screenshot_base64=screenshot_base64,
            page_description=page_desc,
            metadata=meta,
        )

    async def log_action(
        self,
        page,
        url: str,
        target: str,
        value: Optional[str],
        status: str,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log an action execution.

        Args:
            page: Playwright page object
            url: Page URL
            target: Action target
            value: Action value (for form fills)
            status: Action status ("success" or "error")
            error_message: Error message if action failed
            metadata: Additional metadata
        """
        if not self._enabled:
            return

        screenshot_path, screenshot_base64 = await self.capture_screenshot(page, self._step_counter)

        action_details = ActionDetails(
            target=target,
            value=value,
            status=status,
            error_message=error_message
        )

        self.add_step(
            step_type="action",
            url=url,
            screenshot_path=screenshot_path,
            screenshot_base64=screenshot_base64,
            action_details=action_details,
            metadata=metadata or {}
        )

    def log_reasoning_tool(
        self,
        reasoning_step_type: str,
        tool_arguments: Dict[str, Any],
        tool_result: Dict[str, Any],
        url: str = "",
    ) -> None:
        """
        Log a reasoning-only tool call (submit_plan, reflect_step). No screenshot.

        Stored under metadata.reasoning_tool, metadata.tool_arguments,
        metadata.model_tool_result for JSON + HTML reports.
        """
        if not self._enabled:
            return
        meta: Dict[str, Any] = {
            "reasoning_tool": reasoning_step_type,
            "tool_arguments": dict(tool_arguments),
            "model_tool_result": dict(tool_result),
        }
        if reasoning_step_type == "submit_plan" and tool_result:
            self.submit_plan = dict(tool_result)
            logger.info(
                "Trajectory submit_plan recorded: goal_len=%d steps_len=%d assumptions_len=%d",
                len(str(tool_result.get("goal", "") or "")),
                len(str(tool_result.get("steps", "") or "")),
                len(str(tool_result.get("assumptions", "") or "")),
            )
        self.add_step(
            step_type=reasoning_step_type,
            url=url or "",
            screenshot_path=None,
            screenshot_base64=None,
            metadata=meta,
        )

    def attach_model_tool_result_to_last_page_description(
        self, payload: Dict[str, Any]
    ) -> None:
        """Overwrite/attach the dict actually returned to the LLM for the latest page_description step."""
        if not self._enabled or not self.steps:
            return
        step = self.steps[-1]
        if step.step_type != "page_description":
            return
        base = dict(step.metadata or {})
        base["model_tool_result"] = payload
        step.metadata = base

    def attach_model_tool_result_to_last_action(self, payload: Dict[str, Any]) -> None:
        """Attach the dict returned to the LLM for the latest action step (e.g. perform_action errors)."""
        if not self._enabled or not self.steps:
            return
        step = self.steps[-1]
        if step.step_type != "action":
            return
        base = dict(step.metadata or {})
        base["model_tool_result"] = payload
        step.metadata = base

    def finalize(self):
        """Mark the trajectory as complete (does not save — caller must call save_json)."""
        self.end_time = datetime.now().isoformat()

    def set_initial_question(self, question: str):
        """Set the initial question/task for this trajectory."""
        self.initial_question = question

    def set_final_answer(self, answer: str):
        """Set the final answer for this trajectory."""
        self.final_answer = answer

    def set_env_state(self, env_state: Dict[str, Any]) -> None:
        """Attach a captured backend env_state snapshot (e.g. agisdk's
        `<start_url>/finish` payload) so it can be validated post-hoc without a
        live browser session. Call this once, right before ending the episode."""
        if not self._enabled:
            return
        self.env_state = dict(env_state) if env_state is not None else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert trajectory to dictionary for JSON serialization."""
        result = {
            "session_id": self.session_id,
            "task_id": self.task_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "initial_question": self.initial_question,
            "final_answer": (
                self.final_answer
                if self.final_answer is not None
                else FINAL_ANSWER_PLACEHOLDER
            ),
            "steps": [step.to_dict(include_screenshots=self._include_screenshots) for step in self.steps],
        }
        if self.env_state is not None:
            result["env_state"] = self.env_state
        if self.submit_plan is not None:
            result["submit_plan"] = self.submit_plan
        if self.context_compactions:
            result["context_compactions"] = list(self.context_compactions)
        result["llm_usage"] = {
            "prompt_tokens": int(self.prompt_token_total),
            "completion_tokens": int(self.completion_token_total),
            "total_tokens": int(self.total_token_total),
        }
        return result

    def save_json(self, output_path: Optional[str] = None):
        """
        Save trajectory data to JSON file.

        Args:
            output_path: Optional custom output path
        """
        if not self._enabled:
            return

        if self._saved and output_path is None:
            logger.debug(f"Trajectory for session {self.session_id} already saved, skipping.")
            return

        if output_path is None:
            os.makedirs(self.output_dir, exist_ok=True)
            output_path = os.path.join(
                self.output_dir,
                f"trajectory_{self.session_id}_{self.task_id}.json"
            )

        payload = self.to_dict()
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)

        self._saved = True
        logger.info(f"Trajectory saved to: {output_path}")
        if self._write_prompt_stats:
            self._maybe_write_prompt_stats_sidecar(output_path, payload)
        source_dir = Path(output_path).resolve().parent
        if source_dir == Path("eval_sets/trajectories").resolve():
            try:
                from scripts.generate_trajectory_html import (
                    generate_trajectory_html,
                    trajectory_html_output_path,
                )

                report_dir = source_dir.parent / "demo_task_232_trajectories"
                report_dir.mkdir(exist_ok=True)
                report = trajectory_html_output_path(output_path, payload, str(report_dir))
                # Only change the in-memory copy. The renderer resolves paths
                # relative to the report, while JSON paths refer to source_dir.
                for step in payload["steps"]:
                    if step.get("screenshot_path"):
                        step["screenshot_path"] = str(source_dir / step["screenshot_path"])
                generate_trajectory_html(payload, output_path=report)
            except Exception:
                logger.exception("Failed to render trajectory HTML for %s", output_path)
        return output_path

    def _maybe_write_prompt_stats_sidecar(
        self, trajectory_path: str, payload: Dict[str, Any]
    ) -> None:
        """Write observation / prompt-adjacent length stats next to the trajectory JSON."""
        try:
            from .prompt_stats_payload import build_prompt_stats_payload
        except ImportError:
            logger.warning(
                "Prompt stats: could not import prompt_stats_payload; skipping sidecar."
            )
            return
        try:
            base = os.path.basename(trajectory_path)
            stats_root = os.path.join(
                os.path.dirname(os.path.abspath(trajectory_path)),
                self._prompt_stats_subdir,
            )
            os.makedirs(stats_root, exist_ok=True)
            stem = os.path.splitext(base)[0]
            sidecar = os.path.join(stats_root, f"{stem}.prompt_stats.json")
            with open(sidecar, "w", encoding="utf-8") as sf:
                json.dump(
                    build_prompt_stats_payload(payload, base),
                    sf,
                    indent=2,
                    ensure_ascii=False,
                )
            logger.info("Prompt / observation stats: %s", sidecar)
        except OSError as exc:
            logger.warning("Could not write prompt stats sidecar: %s", exc)


class TrajectoryManager:
    """
    Global manager for trajectory logging across sessions.
    Thread-safe per session.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._sessions: Dict[str, SessionTrajectory] = {}
        self._enabled = True
        self._output_dir = os.environ.get(
            "TRAJECTORY_OUTPUT_DIR", os.path.join("eval_sets", "trajectories")
        )
        self._include_screenshots = os.environ.get("TRAJECTORY_INCLUDE_SCREENSHOTS", "1") != "0"
        self._write_prompt_stats = os.environ.get("TRAJECTORY_PROMPT_STATS", "0") == "1"
        self._prompt_stats_subdir = os.environ.get(
            "TRAJECTORY_PROMPT_STATS_DIR", "prompt_stats"
        )
        self._initialized = True

    def set_output_dir(self, output_dir: str):
        """Set the output directory for trajectories."""
        self._output_dir = output_dir

    def set_include_screenshots(self, include_screenshots: bool):
        """Set whether to capture and save screenshots in trajectory JSON. Affects new sessions only."""
        self._include_screenshots = include_screenshots

    def set_prompt_stats(self, enabled: bool, subdir: str = "prompt_stats") -> None:
        """Emit *.prompt_stats.json sidecars on save. Affects new sessions only."""
        self._write_prompt_stats = enabled
        self._prompt_stats_subdir = subdir or "prompt_stats"

    def get_include_screenshots(self) -> bool:
        """Return whether screenshots are included in trajectories."""
        return self._include_screenshots

    def enable(self):
        """Enable trajectory logging globally."""
        self._enabled = True

    def disable(self):
        """Disable trajectory logging globally."""
        self._enabled = False

    def is_enabled(self) -> bool:
        """Check if trajectory logging is enabled globally."""
        return self._enabled

    def get_or_create_session(
        self,
        session_id: str,
        task_id: Optional[str] = None
    ) -> SessionTrajectory:
        """
        Get or create a session trajectory.

        Args:
            session_id: Unique session identifier
            task_id: Optional task identifier

        Returns:
            SessionTrajectory for the session
        """
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionTrajectory(
                session_id=session_id,
                task_id=task_id,
                output_dir=self._output_dir,
                include_screenshots=self._include_screenshots,
                write_prompt_stats=self._write_prompt_stats,
                prompt_stats_subdir=self._prompt_stats_subdir,
            )
            if not self._enabled:
                self._sessions[session_id].disable()
        elif task_id and self._sessions[session_id].task_id == "unknown":
            self._sessions[session_id].task_id = task_id

        return self._sessions[session_id]

    def get_session(self, session_id: str) -> Optional[SessionTrajectory]:
        """
        Get an existing session trajectory.

        Args:
            session_id: Session identifier

        Returns:
            SessionTrajectory or None if not found
        """
        return self._sessions.get(session_id)

    def finalize_session(self, session_id: str) -> Optional[str]:
        """
        Finalize a session and save its trajectory.

        Args:
            session_id: Session identifier

        Returns:
            Path to saved trajectory JSON, or None if session not found
        """
        session = self._sessions.get(session_id)
        if session:
            session.finalize()
            return session.save_json()
        return None

    def finalize_all(self) -> List[str]:
        """
        Finalize all sessions and save trajectories.

        Returns:
            List of paths to saved trajectory files
        """
        paths = []
        for session_id in list(self._sessions.keys()):
            path = self.finalize_session(session_id)
            if path:
                paths.append(path)
        return paths

    def clear_session(self, session_id: str):
        """Remove a session from the manager."""
        if session_id in self._sessions:
            del self._sessions[session_id]

    def clear_all(self):
        """Clear all sessions."""
        self._sessions.clear()


# Global singleton instance
trajectory_manager = TrajectoryManager()


def _auto_save_on_exit():
    """Auto-save all trajectories when process exits."""
    try:
        if trajectory_manager.is_enabled():
            paths = trajectory_manager.finalize_all()
            if paths:
                logger.info(f"Auto-saved {len(paths)} trajectory file(s) on exit")
    except Exception as e:
        logger.warning(f"Failed to auto-save trajectories on exit: {e}")


# Register atexit handler to save trajectories when process exits
atexit.register(_auto_save_on_exit)


def get_trajectory_manager() -> TrajectoryManager:
    """Get the global trajectory manager instance."""
    return trajectory_manager
