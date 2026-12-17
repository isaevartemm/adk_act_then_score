#!/usr/bin/env python3
"""
Run ADK evaluation on converted eval files.

This script provides a convenient wrapper around the adk eval command,
allowing programmatic execution of evaluations with optional trajectory logging.

Features:
- Run ADK evaluations with configurable options
- Generate HTML trajectory reports (screenshots embedded in HTML only; not saved as separate PNG folders)
- Parse ADK results and extract conversation history
- Save evaluation results and trajectories to files
"""

import os
import shutil
import sys
import subprocess
import argparse
import json
import glob
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Optional, List, Dict, Any, Set, Tuple

from tqdm import tqdm

# Add parent directory to path for imports
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)


def _bootstrap_model_env_from_argv(argv: Optional[List[str]] = None) -> None:
    """Apply --model-* CLI flags to os.environ before importing my_agent.agent."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-profile", type=str, default=None)
    parser.add_argument(
        "--model-provider",
        type=str,
        choices=["openai", "anthropic", "litellm_local"],
        default=None,
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--model-api-base", type=str, default=None)
    args, _ = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    if args.model_profile:
        os.environ["WEBAGENT_MODEL_PROFILE"] = args.model_profile
    if args.model_provider:
        os.environ["WEBAGENT_MODEL_PROVIDER"] = args.model_provider
    if args.model_name:
        os.environ["WEBAGENT_MODEL_NAME"] = args.model_name
    if args.model_api_base:
        os.environ["WEBAGENT_MODEL_API_BASE"] = args.model_api_base


_bootstrap_model_env_from_argv()

from my_agent.trajectory_logger import FINAL_ANSWER_PLACEHOLDER
from my_agent.model_config import load_model_config

_ADK_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _parse_adk_log_level(value: str) -> str:
    v = value.upper().strip()
    if v not in _ADK_LOG_LEVELS:
        raise argparse.ArgumentTypeError(
            f"{value!r}: use one of {sorted(_ADK_LOG_LEVELS)}"
        )
    return v


def refresh_prompt_stats_sidecars(
    trajectory_files: List[str],
    trajectory_dir: str,
    prompt_stats_subdir: str,
) -> None:
    """Rewrite *.prompt_stats.json from on-disk trajectory JSON (e.g. after ADK merge updates)."""
    try:
        from my_agent.prompt_stats_payload import build_prompt_stats_payload
    except ImportError:
        print(
            "Warning: could not import my_agent.prompt_stats_payload; "
            "skipping prompt stats refresh after trajectory merge."
        )
        return
    root = os.path.join(trajectory_dir, prompt_stats_subdir)
    os.makedirs(root, exist_ok=True)
    for path in trajectory_files:
        if not path or not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue
            base = os.path.basename(path)
            stem = os.path.splitext(base)[0]
            sidecar = os.path.join(root, f"{stem}.prompt_stats.json")
            with open(sidecar, "w", encoding="utf-8") as sf:
                json.dump(
                    build_prompt_stats_payload(data, base),
                    sf,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as e:
            print(f"Warning: prompt stats refresh failed for {path}: {e}")


def configure_trajectory_logging(
    enable: bool,
    output_dir: str = "eval_sets/trajectories",
    include_screenshots: bool = True,
    write_prompt_stats: bool = False,
    prompt_stats_subdir: str = "prompt_stats",
) -> None:
    """
    Configure the trajectory logger before running evaluation.

    Args:
        enable: Whether to enable trajectory logging
        output_dir: Directory for trajectory output
        include_screenshots: If False, trajectory JSONs will not capture or save screenshots (smaller files)
        write_prompt_stats: If True, each trajectory saved by the eval subprocess also writes a
            ``*.prompt_stats.json`` sidecar under ``<output_dir>/<prompt_stats_subdir>/``.
            Propagated via TRAJECTORY_PROMPT_STATS* environment variables.
        prompt_stats_subdir: Subdirectory name for sidecar files (default: prompt_stats).
    """
    try:
        from my_agent.trajectory_logger import get_trajectory_manager

        manager = get_trajectory_manager()
        manager.set_output_dir(output_dir)
        manager.set_include_screenshots(include_screenshots)
        manager.set_prompt_stats(
            bool(enable and write_prompt_stats),
            subdir=prompt_stats_subdir,
        )

        if enable and write_prompt_stats:
            os.environ["TRAJECTORY_PROMPT_STATS"] = "1"
            os.environ["TRAJECTORY_PROMPT_STATS_DIR"] = prompt_stats_subdir
        else:
            os.environ.pop("TRAJECTORY_PROMPT_STATS", None)
            os.environ.pop("TRAJECTORY_PROMPT_STATS_DIR", None)

        if enable:
            manager.enable()
            screenshot_note = " (no screenshots)" if not include_screenshots else ""
            stats_note = (
                f" | prompt/observation stats -> {os.path.join(output_dir, prompt_stats_subdir)}"
                if write_prompt_stats
                else ""
            )
            print(f"✓ Trajectory logging enabled. Output: {output_dir}{screenshot_note}{stats_note}")
        else:
            manager.disable()
            print("ℹ Trajectory logging disabled.")
    except ImportError as e:
        print(f"Warning: Could not configure trajectory logging: {e}")


def finalize_trajectories() -> List[str]:
    """
    Finalize all trajectory sessions and save to JSON files.

    Returns:
        List of paths to saved trajectory files
    """
    try:
        from my_agent.trajectory_logger import get_trajectory_manager

        manager = get_trajectory_manager()
        paths = manager.finalize_all()

        if paths:
            print(f"✓ Saved {len(paths)} trajectory file(s)")
            for path in paths:
                print(f"  - {path}")

        return paths
    except ImportError:
        return []


def find_latest_adk_result(agent_dir: str = "my_agent") -> Optional[str]:
    """
    Find the most recent ADK evaluation result file.

    Args:
        agent_dir: Path to agent directory

    Returns:
        Path to result file or None
    """
    files = find_adk_results_since(agent_dir)
    return files[0] if files else None


# ADK parallel eval can emit hundreds of ``*.evalset_result.json`` files per run.
# Fallback merge must not silently truncate far below that.
_ADK_RESULT_FILES_FALLBACK_MAX = 10000


def find_adk_results_since(
    agent_dir: str = "my_agent",
    since_time: Optional[float] = None,
    *,
    mtime_slack_sec: float = 0.0,
) -> List[str]:
    """
    Find all ADK evaluation result files, optionally filtered to those written
    after `since_time` (epoch seconds). Returns newest-first.

    ``mtime_slack_sec`` relaxes the cutoff (``mtime >= since_time - slack``) so
    files whose timestamps fall slightly *before* ``subprocess`` start—same
    clock second, FS granularity, etc.—are not dropped.

    ADK writes one file per task when running parallel eval, so this must
    return all of them to cover every task's final_answer.
    """
    eval_history_dir = os.path.join(agent_dir, ".adk", "eval_history")
    if not os.path.exists(eval_history_dir):
        return []

    pattern = os.path.join(eval_history_dir, "*.evalset_result.json")
    result_files = glob.glob(pattern)

    if not result_files:
        return []

    if since_time is not None:
        cutoff = since_time - max(0.0, float(mtime_slack_sec))
        result_files = [f for f in result_files if os.path.getmtime(f) >= cutoff]

    result_files.sort(key=os.path.getmtime, reverse=True)
    return result_files


def parse_adk_result_status(result_file: str) -> str:
    """
    Parse ADK result file to get overall status.

    Args:
        result_file: Path to ADK evalset_result.json

    Returns:
        Status string (PASSED/FAILED/UNKNOWN)
    """
    try:
        with open(result_file, "r") as f:
            data = json.load(f)
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return "UNKNOWN"
        if not isinstance(data, dict):
            return "UNKNOWN"
        return data.get("overall_status", "UNKNOWN")
    except Exception:
        return "UNKNOWN"


def generate_html_trajectories(
    trajectory_dir: str = "eval_sets/trajectories",
    agent_dir: str = "my_agent",
    output_dir: Optional[str] = None,
    wait_for_files: bool = False,
    max_wait_seconds: int = 5,
    specific_files: Optional[List[str]] = None
) -> List[str]:
    """
    Generate HTML trajectory reports from saved trajectory JSON files.

    Args:
        trajectory_dir: Directory containing trajectory JSON files
        agent_dir: Agent directory for finding ADK results
        output_dir: Output directory for HTML files (defaults to trajectory_dir)
        wait_for_files: If True, wait a bit for JSON files to appear (for async saves)
        max_wait_seconds: Maximum seconds to wait for files
        specific_files: Optional list of specific trajectory JSON file paths to process

    Returns:
        List of generated HTML file paths
    """
    if output_dir is None:
        output_dir = trajectory_dir

    # Use specific files if provided, otherwise find all files
    if specific_files:
        trajectory_files = [f for f in specific_files if os.path.exists(f)]
    else:
        # Find trajectory JSON files
        pattern = os.path.join(trajectory_dir, "trajectory_*.json")
        trajectory_files = glob.glob(pattern)

        # If no files found and wait_for_files is True, wait a bit
        if not trajectory_files and wait_for_files:
            import time
            for _ in range(max_wait_seconds * 2):  # Check every 0.5 seconds
                time.sleep(0.5)
                trajectory_files = glob.glob(pattern)
                if trajectory_files:
                    break

    if not trajectory_files:
        print("ℹ No trajectory JSON files found to convert to HTML.")
        if not specific_files:
            print(f"   Searched in: {trajectory_dir}")
            print(f"   Pattern: trajectory_*.json")
        return []

    # Find ADK result for status
    adk_result_file = find_latest_adk_result(agent_dir)
    status = "UNKNOWN"
    adk_results = None

    if adk_result_file:
        status = parse_adk_result_status(adk_result_file)
        try:
            from scripts.generate_trajectory_html import parse_adk_results
            adk_results = parse_adk_results(adk_result_file)
        except ImportError:
            pass

    # Generate HTML for each trajectory
    html_files = []

    try:
        from scripts.generate_trajectory_html import (
            generate_trajectory_html,
            load_trajectory_json,
            strip_screenshot_data_from_trajectory,
        )

        os.makedirs(output_dir, exist_ok=True)

        for trajectory_file in tqdm(trajectory_files, desc="Generating HTML reports", unit="file"):
            try:
                trajectory_data = load_trajectory_json(trajectory_file)
                task_id = trajectory_data.get("task_id", "unknown")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                html_path = os.path.join(output_dir, f"trajectory_{timestamp}_{task_id}.html")

                generate_trajectory_html(
                    trajectory_data=trajectory_data,
                    adk_results=adk_results,
                    output_path=html_path,
                    status=status
                )
                html_files.append(html_path)
                strip_screenshot_data_from_trajectory(trajectory_data)
                with open(trajectory_file, "w", encoding="utf-8") as f:
                    json.dump(trajectory_data, f, indent=2)

            except Exception as e:
                print(f"Warning: Failed to generate HTML for {trajectory_file}: {e}")

        if html_files:
            print(f"✓ Generated {len(html_files)} HTML trajectory report(s)")

    except ImportError as e:
        print(f"Warning: Could not import HTML generator: {e}")

    return html_files


def _extract_text_from_parts(parts: Any) -> Optional[str]:
    """Extract the first non-empty text from content parts."""
    if not isinstance(parts, list):
        return None
    for part in parts:
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if text:
            return text
    return None


def load_initial_questions_from_eval_file(eval_file: str) -> Dict[str, str]:
    """
    Load eval set file and extract initial question per eval_id from conversation[0].user_content.
    Returns dict mapping eval_id -> initial_question text.
    """
    result = {}
    if not eval_file or not os.path.exists(eval_file):
        return result
    try:
        with open(eval_file, "r") as f:
            data = json.load(f)
        eval_cases = data.get("eval_cases") or []
        for case in eval_cases:
            if not isinstance(case, dict):
                continue
            eval_id = case.get("eval_id")
            if not eval_id:
                continue
            conversation = case.get("conversation") or []
            if not conversation:
                continue
            first_invocation = conversation[0] if isinstance(conversation[0], dict) else None
            if not first_invocation:
                continue
            user_content = first_invocation.get("user_content") or {}
            parts = user_content.get("parts") or []
            text = _extract_text_from_parts(parts)
            if text:
                result[eval_id] = text
    except Exception as e:
        print(f"Warning: Could not load initial questions from eval file: {e}")
    return result


def _normalize_eval_id(raw: str) -> str:
    """Return the ``task_<id>`` form used in eval-set ``eval_id`` fields."""
    tid = raw.strip()
    if not tid:
        return tid
    return tid if tid.startswith("task_") else f"task_{tid}"


def _extract_task_id_from_trajectory_filename(path: str) -> Optional[str]:
    """Return ``task_<id>`` for a trajectory filename, or None if it doesn't match.

    Trajectory JSONs are named ``trajectory_<session_id>_<task_id>.json``; HTML
    reports follow the same convention. Session ids may contain underscores and
    UUID hyphens; task ids may contain dots and hyphens (e.g. agisdk
    ``v1.dashdish-1``), so we split on the **last** underscore before the ext.
    """
    base = os.path.basename(path)
    if not base.startswith("trajectory_"):
        return None
    if base.endswith(".json"):
        stem = base[:-5]
    elif base.endswith(".html"):
        stem = base[:-5]
    else:
        return None
    body = stem[len("trajectory_") :]
    if "_" not in body:
        return None
    _, raw_task = body.rsplit("_", 1)
    if not raw_task:
        return None
    return _normalize_eval_id(raw_task)


def _eval_id_from_trajectory(
    path: str, data: Optional[Dict[str, Any]] = None
) -> Optional[str]:
    """Resolve ``eval_id`` for a trajectory, preferring JSON ``task_id`` over filename."""
    if isinstance(data, dict):
        task_id = data.get("task_id")
        if task_id is not None and str(task_id).strip():
            return _normalize_eval_id(str(task_id))
    return _extract_task_id_from_trajectory_filename(path)


def _is_trajectory_completed(data: Dict[str, Any]) -> bool:
    """Treat a trajectory JSON as 'completed' only when the durable marker is set.

    The ``completed: true`` flag is written by ``update_trajectory_json_with_adk_results``
    once ADK has produced any ``final_response`` for the case — which only happens
    when inference ran to its termination. Trajectories saved by ``atexit`` after
    a network-killed inference never carry this marker.

    For trajectories written before this marker existed, call
    ``backfill_completed_marker`` first: it inspects ADK's eval_history JSONs
    (the source of truth for end-to-end inference) and stamps the marker. We
    intentionally do NOT fall back to ``final_answer``: a legitimate answer of
    exactly ``"N/A"`` is indistinguishable from the in-progress placeholder, so
    any fallback would either over-purge legitimate runs or miss real partials.
    """
    return data.get("completed") is True


def _scan_adk_completed_sessions(agent_dir: str = "my_agent") -> Tuple[Set[str], Set[str]]:
    """Scan ADK eval_history and return (session_ids, eval_ids) with a final_response.

    ADK persists one ``*.evalset_result.json`` per task per run under
    ``<agent_dir>/.adk/eval_history/``. Any case carrying a non-empty
    ``final_response`` ran end-to-end — even if the post-eval merge for that
    run never got a chance to stamp the trajectory.
    """
    completed_sessions: Set[str] = set()
    completed_evals: Set[str] = set()
    eval_history_dir = os.path.join(agent_dir, ".adk", "eval_history")
    if not os.path.isdir(eval_history_dir):
        return completed_sessions, completed_evals
    try:
        from scripts.generate_trajectory_html import parse_adk_results
    except ImportError:
        return completed_sessions, completed_evals
    for rf in glob.glob(os.path.join(eval_history_dir, "*.evalset_result.json")):
        try:
            adk = parse_adk_results(rf)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(adk, dict):
            continue
        for sid, case in (adk.get("cases") or {}).items():
            if isinstance(case, dict) and case.get("final_answer"):
                completed_sessions.add(sid)
                ev = case.get("eval_id")
                if ev:
                    completed_evals.add(ev)
    return completed_sessions, completed_evals


def backfill_completed_marker(
    trajectory_dir: str,
    agent_dir: str = "my_agent",
) -> int:
    """Stamp ``completed: true`` on trajectories whose ADK session ran end-to-end.

    Walks every ``trajectory_*.json`` under ``trajectory_dir`` and matches its
    ``session_id`` against the set of sessions where ADK recorded a non-empty
    ``final_response``. Matching is **only** by session_id — ADK creates a
    fresh, unique session per eval invocation, so a successful run of the same
    ``task_id`` in a different past invocation must NOT cause us to mark a
    later partial trajectory as completed.

    Trajectories that already have the marker are skipped. Returns the number
    of files updated on disk.
    """
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return 0
    sessions, _eval_ids = _scan_adk_completed_sessions(agent_dir)
    if not sessions:
        return 0
    count = 0
    for path in glob.glob(os.path.join(trajectory_dir, "trajectory_*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("completed") is True:
            continue
        sid = data.get("session_id")
        if sid and sid in sessions:
            data["completed"] = True
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                count += 1
            except OSError as exc:
                print(f"Warning: backfill could not update {path}: {exc}")
    return count


def scan_completed_eval_ids(trajectory_dir: str) -> Set[str]:
    """Return the set of ``task_<id>`` strings that already have a completed trajectory."""
    completed: Set[str] = set()
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return completed
    pattern = os.path.join(trajectory_dir, "trajectory_*.json")
    for path in glob.glob(pattern):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not _is_trajectory_completed(data):
            continue
        eval_id = _eval_id_from_trajectory(path, data)
        if eval_id:
            completed.add(eval_id)
    return completed


def load_eval_ids_from_eval_file(eval_file: str) -> List[str]:
    """Return the ordered list of ``eval_id`` values declared in an eval set file."""
    if not eval_file or not os.path.exists(eval_file):
        return []
    try:
        with open(eval_file, "r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load eval IDs from eval file: {e}")
        return []
    eval_cases = data.get("eval_cases") or []
    ids: List[str] = []
    for case in eval_cases:
        if isinstance(case, dict):
            eid = case.get("eval_id")
            if eid:
                ids.append(eid)
    return ids


def compute_missing_eval_ids(
    eval_file: str,
    trajectory_dir: str,
    candidate_set: Optional[Set[str]] = None,
) -> Tuple[List[str], int, int]:
    """Diff the eval file against an existing trajectory dir.

    Returns ``(missing_ids, total_candidates, completed_count)``. When
    ``candidate_set`` is provided, the result is restricted to that intersection
    (useful when combining ``--resume`` with an explicit ``--eval-ids`` filter).
    """
    all_ids = load_eval_ids_from_eval_file(eval_file)
    if candidate_set is not None:
        all_ids = [eid for eid in all_ids if eid in candidate_set]
    completed = scan_completed_eval_ids(trajectory_dir)
    missing = [eid for eid in all_ids if eid not in completed]
    completed_in_scope = sum(1 for eid in all_ids if eid in completed)
    return missing, len(all_ids), completed_in_scope


def _purge_eval_id_artifacts(
    trajectory_dir: str,
    eval_id: str,
    *,
    prompt_stats_subdir: str = "prompt_stats",
    dry_run: bool = False,
) -> bool:
    """Remove trajectory JSON / HTML / screenshots / prompt_stats for a single task id.

    Returns True if anything was found (and removed, unless ``dry_run``).
    """
    raw_task = eval_id[len("task_"):] if eval_id.startswith("task_") else eval_id
    json_pattern = os.path.join(trajectory_dir, f"trajectory_*_{raw_task}.json")
    html_pattern = os.path.join(trajectory_dir, f"trajectory_*_{raw_task}.html")
    stats_pattern = os.path.join(
        trajectory_dir, prompt_stats_subdir, f"trajectory_*_{raw_task}.prompt_stats.json"
    )
    screenshots_dir = os.path.join(trajectory_dir, "screenshots", f"case_{raw_task}")

    targets: List[str] = []
    targets.extend(glob.glob(json_pattern))
    targets.extend(glob.glob(html_pattern))
    targets.extend(glob.glob(stats_pattern))

    found_anything = False
    for target in targets:
        found_anything = True
        if dry_run:
            print(f"[dry-run] would remove {target}")
            continue
        try:
            os.remove(target)
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"Warning: failed to remove {target}: {exc}")
    if os.path.isdir(screenshots_dir):
        found_anything = True
        if dry_run:
            print(f"[dry-run] would remove dir {screenshots_dir}")
        else:
            try:
                shutil.rmtree(screenshots_dir)
            except OSError as exc:
                print(f"Warning: failed to remove dir {screenshots_dir}: {exc}")
    return found_anything


def purge_eval_ids(
    trajectory_dir: str,
    eval_ids: List[str],
    *,
    prompt_stats_subdir: str = "prompt_stats",
    dry_run: bool = False,
) -> List[str]:
    """Delete artifacts for an explicit list of ``task_<id>`` strings.

    Use this when you already know which tasks were partial (e.g., from log).
    Returns the subset of ``eval_ids`` that actually had artifacts on disk.
    """
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return []
    affected: List[str] = []
    for eval_id in eval_ids:
        eid = eval_id.strip()
        if not eid:
            continue
        if not eid.startswith("task_"):
            eid = f"task_{eid}"
        if _purge_eval_id_artifacts(
            trajectory_dir,
            eid,
            prompt_stats_subdir=prompt_stats_subdir,
            dry_run=dry_run,
        ):
            affected.append(eid)
    return affected


def mark_all_completed(trajectory_dir: str) -> int:
    """Stamp ``completed: true`` on every trajectory JSON in ``trajectory_dir``.

    Idempotent: trajectories already carrying the marker are skipped. Intended
    as a one-time migration for trajectory directories produced before the
    post-eval merge began writing the marker automatically. Returns the number
    of trajectory JSONs updated.
    """
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return 0
    count = 0
    for path in glob.glob(os.path.join(trajectory_dir, "trajectory_*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("completed") is True:
            continue
        data["completed"] = True
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            count += 1
        except OSError as exc:
            print(f"Warning: could not write {path}: {exc}")
    return count


def purge_incomplete_trajectories(
    trajectory_dir: str,
    *,
    prompt_stats_subdir: str = "prompt_stats",
    dry_run: bool = False,
) -> List[str]:
    """Delete trajectory JSONs that aren't ``completed`` plus their sibling artifacts.

    For each incomplete trajectory JSON, this also removes the matching:
    - ``trajectory_*_<task_id>.html`` report,
    - ``screenshots/case_<task_id>/`` directory,
    - ``<prompt_stats_subdir>/trajectory_*_<task_id>.prompt_stats.json`` sidecar.

    The function is safe to call on a non-existent directory (returns ``[]``)
    and is idempotent. With ``dry_run=True`` it logs what *would* be removed
    without touching the filesystem.

    Returns the list of task IDs (``task_<id>``) that were purged.
    """
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return []

    pattern = os.path.join(trajectory_dir, "trajectory_*.json")
    purged: List[str] = []
    screenshots_root = os.path.join(trajectory_dir, "screenshots")
    prompt_stats_root = os.path.join(trajectory_dir, prompt_stats_subdir)

    for json_path in glob.glob(pattern):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            # An unreadable trajectory is just as useless as an incomplete one.
            data = None
        if isinstance(data, dict) and _is_trajectory_completed(data):
            continue
        eval_id = _eval_id_from_trajectory(json_path, data if isinstance(data, dict) else None)
        if not eval_id:
            continue

        raw_task = eval_id[len("task_"):] if eval_id.startswith("task_") else eval_id
        html_pattern = os.path.join(trajectory_dir, f"trajectory_*_{raw_task}.html")
        screenshots_dir = os.path.join(screenshots_root, f"case_{raw_task}")
        stats_pattern = os.path.join(
            prompt_stats_root, f"trajectory_*_{raw_task}.prompt_stats.json"
        )

        targets: List[str] = [json_path]
        targets.extend(glob.glob(html_pattern))
        targets.extend(glob.glob(stats_pattern))

        for target in targets:
            if dry_run:
                print(f"[dry-run] would remove {target}")
                continue
            try:
                os.remove(target)
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(f"Warning: failed to remove {target}: {exc}")

        if os.path.isdir(screenshots_dir):
            if dry_run:
                print(f"[dry-run] would remove dir {screenshots_dir}")
            else:
                try:
                    shutil.rmtree(screenshots_dir)
                except OSError as exc:
                    print(f"Warning: failed to remove dir {screenshots_dir}: {exc}")

        purged.append(eval_id)

    return purged


def list_trajectory_json_paths(trajectory_dir: str) -> List[str]:
    """All ``trajectory_*.json`` files under ``trajectory_dir``, sorted by path."""
    if not trajectory_dir or not os.path.isdir(trajectory_dir):
        return []
    return sorted(glob.glob(os.path.join(trajectory_dir, "trajectory_*.json")))


def sync_trajectories_from_adk(
    trajectory_dir: str,
    agent_dir: str,
    eval_file: Optional[str],
    *,
    since_time: Optional[float] = None,
    show_progress: bool = False,
) -> int:
    """Merge ADK eval_history into on-disk trajectory JSONs and stamp ``completed`` where applicable.

    Uses **all** trajectory JSONs in ``trajectory_dir`` so resumed/multi-day runs are not
    skipped by mtime heuristics. Returns the number of ADK result files consulted
    (0 if none found).
    """
    paths = list_trajectory_json_paths(trajectory_dir)
    if not paths:
        return 0
    adk_result_files = find_adk_results_since(
        agent_dir,
        since_time=since_time,
        mtime_slack_sec=5.0 if since_time is not None else 0.0,
    )
    if not adk_result_files and since_time is not None:
        print(
            "Warning: no eval_history files matched this run's time window even with "
            "5s mtime slack; falling back to newest ADK results dir-wide "
            f"(cap {_ADK_RESULT_FILES_FALLBACK_MAX}).",
            flush=True,
        )
        fallback = find_adk_results_since(agent_dir)
        if len(fallback) > _ADK_RESULT_FILES_FALLBACK_MAX:
            print(
                f"Warning: truncating eval_history merge to {_ADK_RESULT_FILES_FALLBACK_MAX} "
                f"newest files of {len(fallback)} total — consider cleaning "
                f"{agent_dir}/.adk/eval_history or lowering retention.",
                flush=True,
            )
            adk_result_files = fallback[:_ADK_RESULT_FILES_FALLBACK_MAX]
        else:
            adk_result_files = fallback
    if not adk_result_files:
        return 0
    update_trajectory_json_with_adk_results(
        paths,
        adk_result_file=None,
        eval_file=eval_file,
        adk_result_files=adk_result_files,
        show_progress=show_progress,
    )
    return len(adk_result_files)


def update_trajectory_json_with_adk_results(
    trajectory_files: List[str],
    adk_result_file: Optional[str],
    eval_file: Optional[str] = None,
    adk_result_files: Optional[List[str]] = None,
    show_progress: bool = True,
) -> None:
    """
    Update trajectory JSON files with initial question and final answer
    from ADK results and optionally from the eval set file (canonical source for initial question).

    Accepts either a single adk_result_file or a list via adk_result_files.
    When multiple files are provided (one per parallel task), results are merged
    so every trajectory gets its final_answer populated.
    """
    if not trajectory_files:
        return

    try:
        from scripts.generate_trajectory_html import parse_adk_results
    except ImportError:
        parse_adk_results = None

    # Initial questions from eval set file (conversation[0].user_content.parts[].text)
    eval_initial_questions = load_initial_questions_from_eval_file(eval_file or "")

    # Collect all result files to parse (deduplicated)
    all_result_files: List[str] = []
    if adk_result_files:
        all_result_files.extend(adk_result_files)
    if adk_result_file and adk_result_file not in all_result_files:
        all_result_files.append(adk_result_file)

    # Merge **oldest file first** so ``dict.update`` / later assignments win with
    # the **newest** on-disk result per ``session_id`` / ``eval_id``.  ADK can write
    # many ``*.evalset_result.json`` shards per run; ``find_adk_results_since`` returns
    # newest-first, and merging in that order used to let **older** shards overwrite
    # newer answers — leaving ``final_answer`` stuck at the trajectory placeholder.
    all_result_files = sorted(
        {f for f in all_result_files if f and os.path.exists(f)},
        key=lambda p: os.path.getmtime(p),
    )

    cases_by_session: Dict[str, Any] = {}
    cases_by_eval_id: Dict[str, Any] = {}
    if parse_adk_results:
        for rf in all_result_files:
            adk_results = parse_adk_results(rf)
            if adk_results:
                cases_by_session.update(adk_results.get("cases", {}) or {})
                cases_by_eval_id.update(adk_results.get("by_eval_id", {}) or {})

    updated_count = 0
    file_iter = tqdm(trajectory_files, desc="Updating trajectory JSONs", unit="file") if show_progress else trajectory_files
    for trajectory_file in file_iter:
        if not os.path.exists(trajectory_file):
            continue
        try:
            with open(trajectory_file, "r") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue

            session_id = data.get("session_id")
            task_id = data.get("task_id")
            eval_id = task_id if str(task_id).startswith("task_") else f"task_{task_id}"

            case = cases_by_session.get(session_id) or cases_by_eval_id.get(eval_id) or {}

            # Prefer initial question from eval set file (canonical), then ADK result
            initial_question = eval_initial_questions.get(eval_id) or case.get("initial_question")
            final_answer = case.get("final_answer")

            changed = False
            if initial_question and (not data.get("initial_question") or data.get("initial_question") != initial_question):
                data["initial_question"] = initial_question
                changed = True
            if final_answer and (
                not data.get("final_answer")
                or data.get("final_answer") == FINAL_ANSWER_PLACEHOLDER
            ):
                data["final_answer"] = final_answer
                changed = True
            # Only stamp completed when ADK has a non-empty final answer (same test as above).
            if final_answer and data.get("completed") is not True:
                data["completed"] = True
                changed = True

            if changed:
                with open(trajectory_file, "w") as f:
                    json.dump(data, f, indent=2)
                updated_count += 1
        except Exception as e:
            print(f"Warning: Failed to update trajectory JSON {trajectory_file}: {e}")

    if updated_count and show_progress:
        print(f"✓ Updated {updated_count} trajectory JSON file(s) with ADK data")
    elif updated_count and not show_progress:
        print(f"✓ Synced ADK data into {updated_count} trajectory JSON file(s)", flush=True)


def run_evaluation(
    agent_module: str = "my_agent",
    eval_file: str = "eval_sets/webarena_tasks.test.json",
    config_file: Optional[str] = None,
    print_detailed_results: bool = True,
    specific_evals: Optional[list] = None,
    output_file: Optional[str] = None,
    trajectory_dir: Optional[str] = None,
    include_screenshots: bool = True,
    total_tasks: Optional[int] = None,
    progress_initial: int = 0,
    adk_log_level: str = "INFO",
    adk_log_file: Optional[str] = None,
    enable_agent_reasoning: bool = False,
    observation_mode: str = "legacy",
    enable_context_summary: bool = False,
    context_summary_every_n: int = 3,
    enable_url_restrictions: bool = True,
    eval_file_for_merge: Optional[str] = None,
    trajectory_sync_interval_sec: float = 0.0,
    eval_run_started_at: Optional[float] = None,
    adk_parallelism: Optional[int] = None,
    model_profile: Optional[str] = None,
    model_provider: Optional[str] = None,
    model_name: Optional[str] = None,
    model_api_base: Optional[str] = None,
) -> int:
    """
    Run ADK evaluation command, streaming output line-by-line with a tqdm progress bar.

    Args:
        agent_module: Path to agent module (directory with __init__.py)
        eval_file: Path to eval set file (.test.json or .evalset.json)
        config_file: Optional path to test_config.json
        print_detailed_results: Whether to print detailed results
        specific_evals: Optional list of eval IDs to run (e.g., ['task_0', 'task_1'])
        output_file: Optional path to save evaluation output
        total_tasks: Number of eval cases (used as tqdm total)
        progress_initial: Starting tqdm count (e.g. already-completed tasks when resuming)
        adk_log_level: Passed to ``adk eval --log_level`` (DEBUG logs full LLM requests for LiteLLM).
        adk_log_file: If set, append **only** the merged stdout/stderr of ``adk eval`` to this file.
            Post-evaluation messages from this script (trajectory/HTML) are **not** written there.
            When set, the eval stream is not echoed to the terminal (progress bar still updates).
        enable_agent_reasoning: If True, sets ``WEBAGENT_ENABLE_REASONING=1`` for the eval subprocess
            so ``my_agent`` registers ``submit_plan`` / ``reflect_step`` and the extended instruction.
        observation_mode: ``legacy`` (default), ``main_first``, or ``dual``. Forwarded as
            ``WEBAGENT_OBSERVATION_MODE`` for structured page observations in ``my_agent``.
        enable_context_summary: If True, sets ``WEBAGENT_ENABLE_CONTEXT_SUMMARY=1`` and runs
            periodic LLM summarization in ``before_model_callback`` (see ``my_agent``).
        context_summary_every_n: Forwarded as ``WEBAGENT_CONTEXT_SUMMARY_EVERY_N`` (must be >= 1).
        enable_url_restrictions: If False, sets ``ENABLE_URL_RESTRICTIONS=0`` so the agent
            can navigate to any http(s) URL (benchmark guardrail off). Default is on.
        eval_file_for_merge: Path to the eval set JSON used to enrich trajectory JSONs (initial
            questions, ``completed`` marker). When set with ``trajectory_dir``, ADK results are
            merged periodically and after subprocess exit / interrupt.
        trajectory_sync_interval_sec: How often to merge ``my_agent/.adk/eval_history`` into
            on-disk trajectories during the run. ``0`` (default) disables periodic sync; a final
            merge still runs after subprocess exit. Larger values keep ``completed: true`` fresher
            if the process is interrupted mid-run.
        eval_run_started_at: Epoch seconds when this eval invocation began; passed to
            ``find_adk_results_since`` for periodic sync. If omitted, uses the time the
            subprocess was spawned.
        adk_parallelism: If set (e.g. 8), runs evaluation via ``scripts/adk_eval_parallel.py``
            so both agent inference and metric judging use this semaphore limit instead of
            ADK's default (4). Requires a Python env with ``google-adk`` installed.
            If ``None``, uses the ``adk`` CLI unchanged.
        model_profile: Optional profile name from ``my_agent/model_profiles.yaml``
            (sets ``WEBAGENT_MODEL_PROFILE`` for the subprocess).
        model_provider: Optional provider override (``WEBAGENT_MODEL_PROVIDER``).
        model_name: Optional model name override (``WEBAGENT_MODEL_NAME``).
        model_api_base: Optional API base override (``WEBAGENT_MODEL_API_BASE``).

    Returns:
        Exit code from adk eval command
    """
    eval_target = (
        f"{eval_file}:{','.join(specific_evals)}" if specific_evals else eval_file
    )
    tail: List[str] = [agent_module, eval_target]
    if config_file and os.path.exists(config_file):
        tail.extend(["--config_file_path", config_file])

    if print_detailed_results:
        tail.append("--print_detailed_results")

    tail.extend(["--log_level", adk_log_level.upper()])

    if adk_parallelism is not None:
        parallel_cli = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "adk_eval_parallel.py",
        )
        cmd: List[str] = [
            sys.executable,
            parallel_cli,
            str(int(adk_parallelism)),
            "eval",
            *tail,
        ]
    else:
        cmd = ["adk", "eval", *tail]

    print(f"Running: {' '.join(cmd)}")
    if adk_parallelism is not None:
        print(
            f"ADK inference + metric parallelism: {adk_parallelism} "
            f"(via scripts/adk_eval_parallel.py; ADK CLI default is 4)"
        )
    if enable_agent_reasoning:
        print("Agent reasoning: submit_plan + reflect_step (WEBAGENT_ENABLE_REASONING=1)")
    if enable_context_summary:
        print(
            "Context summarization: WEBAGENT_ENABLE_CONTEXT_SUMMARY=1, "
            f"WEBAGENT_CONTEXT_SUMMARY_EVERY_N={context_summary_every_n}"
        )
    if observation_mode and observation_mode != "legacy":
        print(f"Observation mode: WEBAGENT_OBSERVATION_MODE={observation_mode}")
    model_cfg = load_model_config(
        profile=model_profile,
        provider=model_provider,
        model_name=model_name,
        api_base=model_api_base,
        validate_credentials=False,
        use_cache=False,
    )
    print(f"Agent model: {model_cfg.describe()}")
    if not enable_url_restrictions:
        print(
            "URL restrictions: disabled (ENABLE_URL_RESTRICTIONS=0; "
            "open navigation prompt + guardrail off)"
        )
    print("-" * 80)

    subprocess_env = os.environ.copy()
    existing_pythonpath = subprocess_env.get("PYTHONPATH", "")
    subprocess_env["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else _REPO_ROOT
    )
    if trajectory_dir:
        subprocess_env["TRAJECTORY_OUTPUT_DIR"] = trajectory_dir
    subprocess_env["TRAJECTORY_INCLUDE_SCREENSHOTS"] = "1" if include_screenshots else "0"
    subprocess_env["WEBAGENT_ENABLE_REASONING"] = "1" if enable_agent_reasoning else "0"
    subprocess_env["WEBAGENT_OBSERVATION_MODE"] = observation_mode or "legacy"
    subprocess_env["WEBAGENT_ENABLE_CONTEXT_SUMMARY"] = "1" if enable_context_summary else "0"
    subprocess_env["WEBAGENT_CONTEXT_SUMMARY_EVERY_N"] = str(max(1, int(context_summary_every_n)))
    subprocess_env["ENABLE_URL_RESTRICTIONS"] = "1" if enable_url_restrictions else "0"
    if model_profile:
        subprocess_env["WEBAGENT_MODEL_PROFILE"] = model_profile
    if model_provider:
        subprocess_env["WEBAGENT_MODEL_PROVIDER"] = model_provider
    if model_name:
        subprocess_env["WEBAGENT_MODEL_NAME"] = model_name
    if model_api_base:
        subprocess_env["WEBAGENT_MODEL_API_BASE"] = model_api_base

    adk_fp = None
    try:
        output_lines: List[str] = []
        interrupt_note: Optional[str] = None
        spool_path: Optional[str] = None
        direct_stdout: Optional[IO[str]] = None
        drain_thread: Optional[threading.Thread] = None

        # Stream eval output to terminal only when not capturing elsewhere (avoids DEBUG flooding).
        echo_eval_to_tty = not output_file and not adk_log_file

        if adk_log_file:
            log_parent = os.path.dirname(os.path.abspath(adk_log_file))
            if log_parent:
                os.makedirs(log_parent, exist_ok=True)
            adk_fp = open(adk_log_file, "w", encoding="utf-8")
            direct_stdout = adk_fp
        elif output_file:
            _fd, spool_path = tempfile.mkstemp(
                prefix="adk_eval_stdout_", suffix=".txt"
            )
            os.close(_fd)
            direct_stdout = open(spool_path, "w", encoding="utf-8")

        if echo_eval_to_tty:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # merge stderr into stdout
                text=True,
                bufsize=1,
                env=subprocess_env,
            )
        else:
            assert direct_stdout is not None
            proc = subprocess.Popen(
                cmd,
                stdout=direct_stdout,
                stderr=subprocess.STDOUT,
                text=True,
                env=subprocess_env,
            )

        subproc_started = time.time()
        since_adk = (
            float(eval_run_started_at)
            if eval_run_started_at is not None
            else subproc_started
        )

        if echo_eval_to_tty:

            # Drain stdout in a background thread so the pipe never blocks.
            def _drain() -> None:
                for line in proc.stdout:
                    output_lines.append(line)
                    tqdm.write(line, end="")

            drain_thread = threading.Thread(target=_drain, daemon=True)
            drain_thread.start()

        # Progress bar driven by trajectory JSON files appearing on disk.
        # adk eval often buffers stdout until the end; trajectories are flushed
        # when each eval case starts (previous session) — see set_session_state
        # in my_agent/agent.py — plus the last session on process exit (atexit).
        bar = tqdm(
            total=total_tasks,
            initial=max(0, int(progress_initial)),
            desc="Evaluating tasks",
            unit="task",
            dynamic_ncols=True,
        )
        interrupted = False

        if trajectory_dir:
            # Snapshot files that already exist so we don't count stale ones
            known_trajs: set = set(
                glob.glob(os.path.join(trajectory_dir, "trajectory_*.json"))
            )

            last_adk_sync = 0.0
            try:
                while proc.poll() is None:
                    current = set(
                        glob.glob(os.path.join(trajectory_dir, "trajectory_*.json"))
                    )
                    for f in sorted(current - known_trajs):
                        bar.update(1)
                        try:
                            with open(f) as tf:
                                task_id = json.load(tf).get("task_id", "?")
                            bar.set_postfix_str(f"last=task_{task_id}")
                        except Exception:
                            pass
                    known_trajs = current

                    if (
                        eval_file_for_merge
                        and trajectory_sync_interval_sec > 0
                    ):
                        now = time.time()
                        if now - last_adk_sync >= trajectory_sync_interval_sec:
                            sync_trajectories_from_adk(
                                trajectory_dir,
                                agent_module,
                                eval_file_for_merge,
                                since_time=since_adk,
                                show_progress=False,
                            )
                            last_adk_sync = now

                    time.sleep(1.0)
            except KeyboardInterrupt:
                interrupted = True
                interrupt_note = (
                    "\n⚠ Interrupt received — stopping adk eval and syncing trajectories…\n"
                )
                tqdm.write(interrupt_note.rstrip())
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)

            # Pick up any files written in the last second before we checked
            current = set(
                glob.glob(os.path.join(trajectory_dir, "trajectory_*.json"))
            )
            for f in sorted(current - known_trajs):
                bar.update(1)

            if eval_file_for_merge:
                sync_trajectories_from_adk(
                    trajectory_dir,
                    agent_module,
                    eval_file_for_merge,
                    since_time=since_adk,
                    show_progress=not interrupted,
                )
        else:
            # No trajectory dir — just wait for the process to finish
            try:
                proc.wait()
            except KeyboardInterrupt:
                interrupted = True
                interrupt_note = (
                    "\n⚠ Interrupt received — stopping adk eval…\n"
                )
                tqdm.write(interrupt_note.rstrip())
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)

        bar.close()
        if drain_thread is not None:
            drain_thread.join(timeout=120)
        elif direct_stdout is not None:
            try:
                direct_stdout.flush()
            except Exception:
                pass
            direct_stdout.close()
            adk_fp = None

        if output_file and not echo_eval_to_tty:
            read_from = adk_log_file if adk_log_file else spool_path
            if read_from and os.path.isfile(read_from):
                with open(read_from, "r", encoding="utf-8") as rf:
                    output_lines = rf.readlines()
            if spool_path and os.path.isfile(spool_path):
                try:
                    os.unlink(spool_path)
                except OSError:
                    pass

        if interrupt_note and adk_log_file:
            with open(adk_log_file, "a", encoding="utf-8") as af:
                af.write(interrupt_note)

        if output_file:
            os.makedirs(
                os.path.dirname(output_file) if os.path.dirname(output_file) else ".",
                exist_ok=True,
            )
            with open(output_file, "w") as f:
                f.writelines(output_lines)
            print(f"\n✓ Results saved to: {output_file}")

        if adk_log_file:
            print(f"\nADK eval log (subprocess only): {os.path.abspath(adk_log_file)}")

        if interrupted:
            return 130

        return proc.returncode
    except FileNotFoundError:
        exe = "adk" if adk_parallelism is None else sys.executable
        print(
            f"Error: could not launch evaluation ({exe!r} or wrapper not found). "
            "For default mode, ensure ADK is installed and `adk` is on PATH."
        )
        return 1
    except Exception as e:
        print(f"Error running evaluation: {e}")
        return 1
    finally:
        if adk_fp:
            adk_fp.close()


def validate_eval_file(eval_file: str) -> Optional[int]:
    """
    Validate that eval file exists and has correct format.

    Args:
        eval_file: Path to eval file

    Returns:
        Number of eval cases if valid, None otherwise
    """
    if not os.path.exists(eval_file):
        print(f"Error: Eval file not found: {eval_file}")
        return None

    try:
        with open(eval_file, "r") as f:
            data = json.load(f)

        if "eval_cases" not in data:
            print("Error: Invalid eval file format. Missing 'eval_cases' field.")
            return None

        count = len(data.get("eval_cases", []))
        print(f"✓ Validated eval file: {count} eval cases")
        return count
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in eval file: {e}")
        return None
    except Exception as e:
        print(f"Error validating eval file: {e}")
        return None


def eval_requires_storage_state(eval_file: str) -> bool:
    """Return True if any eval case needs WebArena auth (non-empty storage_state)."""
    if not eval_file or not os.path.exists(eval_file):
        return False
    try:
        with open(eval_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    for case in data.get("eval_cases") or []:
        if not isinstance(case, dict):
            continue
        session_state = (case.get("session_input") or {}).get("state") or {}
        storage_state = session_state.get("storage_state")
        if storage_state:
            return True
    return False


def main():
    """Main entry point for the evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Run ADK evaluation on converted eval files with optional trajectory logging"
    )

    # Basic evaluation options
    parser.add_argument(
        "--agent-module",
        type=str,
        default="my_agent",
        help="Path to agent module (default: my_agent)"
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default="eval_sets/webarena_tasks.test.json",
        help="Path to eval set file (default: eval_sets/webarena_tasks.test.json)"
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default="eval_sets/test_config.json",
        help="Path to test_config.json (default: eval_sets/test_config.json)"
    )
    parser.add_argument(
        "--no-detailed-results",
        action="store_true",
        help="Don't print detailed results"
    )
    parser.add_argument(
        "--eval-ids",
        type=str,
        help="Comma-separated list of eval IDs to run (e.g., 'task_0,task_1')"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Before running, scan --trajectory-dir for already-completed trajectories "
            "and only run the remaining eval IDs from --eval-file. A trajectory counts "
            "as completed when its JSON carries 'completed': true (written by the "
            "post-eval merge once ADK produced a final_response), or when its "
            "'final_answer' is a real (non-placeholder) value. Combine with --eval-ids "
            "to limit the candidate set. If nothing remains, exits successfully without "
            "invoking adk eval."
        ),
    )
    parser.add_argument(
        "--purge-incomplete",
        action="store_true",
        help=(
            "Before running, delete trajectory JSON, HTML, screenshots/case_<id>/, and "
            "prompt-stats sidecars for any trajectory in --trajectory-dir that does NOT "
            "have the 'completed: true' marker. The marker is written by the post-eval "
            "merge of new runs (and by --mark-all-completed for legacy dirs). Pair with "
            "--mark-all-completed when running this on a pre-marker trajectory dir, or "
            "you will purge everything."
        ),
    )
    parser.add_argument(
        "--purge-incomplete-dry-run",
        action="store_true",
        help="With --purge-incomplete, only print what would be removed without deleting.",
    )
    parser.add_argument(
        "--purge-eval-ids",
        type=str,
        metavar="LIST",
        help=(
            "Comma-separated list of eval IDs whose trajectory JSON, HTML, screenshots, "
            "and prompt-stats sidecars should be deleted under --trajectory-dir before "
            "any other step. Use to remove known partials (e.g., 'task_2,task_20'). "
            "Combine with --resume to immediately re-run them."
        ),
    )
    parser.add_argument(
        "--mark-all-completed",
        action="store_true",
        help=(
            "Stamp 'completed: true' on every trajectory JSON in --trajectory-dir that "
            "lacks the marker. Use this once on legacy trajectory directories so that "
            "--resume / --purge-incomplete can tell completed runs from partials going "
            "forward. Be sure to first delete partials (e.g., via --purge-eval-ids); "
            "this command marks whatever it finds, no questions asked. Exits after the "
            "operation if no eval-launching arguments require running adk eval."
        ),
    )
    parser.add_argument(
        "--no-run",
        action="store_true",
        help=(
            "Skip launching ``adk eval``. Useful when combining --purge-eval-ids, "
            "--mark-all-completed, or other maintenance flags without starting a run."
        ),
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip validation of eval file before running"
    )
    parser.add_argument(
        "--skip-auth-check",
        action="store_true",
        help="Skip checking for OPENAI_API_KEY before running"
    )
    parser.add_argument(
        "--skip-auto-login",
        action="store_true",
        help="Skip auto-login before evaluation (use when auth state is already valid or managed externally)"
    )
    parser.add_argument(
        "--auth-folder",
        type=str,
        default="./.auth",
        help="Folder for auth state files used by auto-login (default: ./.auth)"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="Path to save evaluation results (JSON or text file)"
    )
    parser.add_argument(
        "--adk-log-level",
        type=_parse_adk_log_level,
        default="INFO",
        help=(
            "Forwarded to ``adk eval --log_level``. Use DEBUG to log full LLM prompts "
            "(system instruction, contents, tools) per ADK docs; very verbose and may contain secrets. "
            "Prefer ``--adk-log-file`` or ``--output-file`` to capture. See https://adk.dev/observability/logging/"
        ),
    )
    parser.add_argument(
        "--adk-log-file",
        type=str,
        default=None,
        help=(
            "Write **only** the raw ``adk eval`` stdout/stderr stream to this file. "
            "Does not include post-eval output from this script (trajectory merge, HTML, etc.). "
            "When set, the eval stream is not printed to the terminal (use DEBUG here without flooding TTY). "
            "If omitted while trajectories are enabled, defaults to "
            "``<trajectory-dir>/adk_eval_<timestamp>.log`` (see --no-adk-log-file)."
        ),
    )
    parser.add_argument(
        "--no-adk-log-file",
        action="store_true",
        help=(
            "Do not write the default ``adk_eval_<timestamp>.log`` under --trajectory-dir. "
            "Ignored if you pass --adk-log-file explicitly."
        ),
    )

    # Trajectory logging options
    parser.add_argument(
        "--enable-trajectories",
        action="store_true",
        default=True,
        help="Enable trajectory logging (default: True)"
    )
    parser.add_argument(
        "--disable-trajectories",
        action="store_true",
        help="Disable trajectory logging"
    )
    parser.add_argument(
        "--trajectory-dir",
        type=str,
        default="eval_sets/trajectories",
        help="Directory for trajectory output (default: eval_sets/trajectories)"
    )
    parser.add_argument(
        "--trajectory-sync-interval",
        type=float,
        default=0.0,
        metavar="SEC",
        help=(
            "While adk eval runs, merge eval_history into trajectory JSONs every SEC seconds "
            "so ``completed: true`` stays accurate if the run is interrupted (default: 0 = off). "
            "A final merge still runs after subprocess exits."
        ),
    )
    parser.add_argument(
        "--adk-parallelism",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run eval via scripts/adk_eval_parallel.py so ADK uses N parallel inference jobs "
            "and N parallel metric evaluations (default ADK CLI value is 4). "
            "Higher N can speed large suites but may hit LLM rate limits."
        ),
    )
    parser.add_argument(
        "--generate-html",
        action="store_true",
        default=True,
        help="Generate HTML trajectory reports after evaluation (default: True)"
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip HTML trajectory generation"
    )
    parser.add_argument(
        "--no-screenshots",
        action="store_true",
        help="Do not capture or save screenshots in trajectory JSONs (smaller files, HTML reports will have no images)"
    )
    parser.add_argument(
        "--emit-prompt-stats",
        action="store_true",
        help=(
            "For each trajectory JSON saved during eval, also write a sidecar "
            "``<trajectory-dir>/<prompt-stats-dir>/trajectory_*.*.prompt_stats.json`` "
            "with per-step markdown/HTML/actions length stats (separate from HTML reports)."
        ),
    )
    parser.add_argument(
        "--prompt-stats-dir",
        type=str,
        default="prompt_stats",
        help="Subdirectory under --trajectory-dir for *.prompt_stats.json files (default: prompt_stats).",
    )
    parser.add_argument(
        "--enable-agent-reasoning",
        action="store_true",
        help=(
            "Register submit_plan + reflect_step and use the extended system instruction. "
            "Forwards via WEBAGENT_ENABLE_REASONING for the adk eval subprocess. "
            "When running ``adk eval`` directly, set WEBAGENT_ENABLE_REASONING=1 instead."
        ),
    )
    parser.add_argument(
        "--enable-context-summary",
        action="store_true",
        help=(
            "Enable periodic context summarization (before_model_callback) in the agent. "
            "Forwards WEBAGENT_ENABLE_CONTEXT_SUMMARY=1 for the adk eval subprocess. "
            "When running adk eval directly, set WEBAGENT_ENABLE_CONTEXT_SUMMARY=1 instead."
        ),
    )
    parser.add_argument(
        "--context-summary-every-n",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Summarize/compaction every N model invocations (default 3). "
            "Sets WEBAGENT_CONTEXT_SUMMARY_EVERY_N. Requires --enable-context-summary."
        ),
    )
    parser.add_argument(
        "--disable-url-restrictions",
        action="store_true",
        help=(
            "Allow navigation to any http(s) URL (disables benchmark URL guardrail). "
            "Forwards ENABLE_URL_RESTRICTIONS=0 for the adk eval subprocess. "
            "When running adk eval directly, set ENABLE_URL_RESTRICTIONS=0 instead."
        ),
    )
    parser.add_argument(
        "--observation-mode",
        type=str,
        default="legacy",
        metavar="MODE",
        help=(
            "Page observation pipeline for the eval subprocess: legacy (default), main_first, or dual. "
            "Sets WEBAGENT_OBSERVATION_MODE. dual uses compact skeleton by default; pass "
            "content_detail='full' to page_description for full fragment markdown. "
            "When running adk eval directly, set WEBAGENT_OBSERVATION_MODE instead."
        ),
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        metavar="NAME",
        help=(
            "Model profile from my_agent/model_profiles.yaml (default: default). "
            "Sets WEBAGENT_MODEL_PROFILE for the adk eval subprocess."
        ),
    )
    parser.add_argument(
        "--model-provider",
        type=str,
        choices=["openai", "anthropic", "litellm_local"],
        help="Override model provider (WEBAGENT_MODEL_PROVIDER).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        metavar="MODEL",
        help="Override model name (WEBAGENT_MODEL_NAME).",
    )
    parser.add_argument(
        "--model-api-base",
        type=str,
        metavar="URL",
        help="Override API base URL (WEBAGENT_MODEL_API_BASE).",
    )

    args = parser.parse_args()

    _om = (args.observation_mode or "legacy").strip().lower().replace("-", "_")
    if _om in ("mainfirst",):
        _om = "main_first"
    if _om not in ("legacy", "main_first", "dual"):
        print(
            f"Error: --observation-mode must be legacy, main_first, or dual, got {args.observation_mode!r}",
            file=sys.stderr,
        )
        return 1
    args.observation_mode = _om

    if args.context_summary_every_n < 1:
        print(
            "Error: --context-summary-every-n must be >= 1, got "
            f"{args.context_summary_every_n}",
            file=sys.stderr,
        )
        return 1

    if args.trajectory_sync_interval < 0:
        print(
            "Error: --trajectory-sync-interval must be >= 0, got "
            f"{args.trajectory_sync_interval}",
            file=sys.stderr,
        )
        return 1

    if args.adk_parallelism is not None and args.adk_parallelism < 1:
        print(
            "Error: --adk-parallelism must be >= 1, got "
            f"{args.adk_parallelism}",
            file=sys.stderr,
        )
        return 1

    # Validate eval file
    total_tasks: Optional[int] = None
    if not args.skip_validation:
        total_tasks = validate_eval_file(args.eval_file)
        if total_tasks is None:
            return 1

    # Prevent ADK from crashing on missing API key / endpoint for the selected model profile
    if not args.skip_auth_check:
        try:
            cfg = load_model_config(
                profile=args.model_profile,
                provider=args.model_provider,
                model_name=args.model_name,
                api_base=args.model_api_base,
                validate_credentials=True,
                use_cache=False,
            )
            print(f"Model auth check OK: {cfg.describe()}")
        except ValueError as e:
            print(f"Error: {e}")
            print("Set the required API key / base URL env vars, or pass --skip-auth-check.")
            return 1

    # WebArena-only: renew storage_state cookies when eval cases reference .auth/*.json
    if not args.skip_auto_login:
        if eval_requires_storage_state(args.eval_file):
            try:
                from scripts.auto_login import ensure_auth
                print("Ensuring WebArena auth state for evaluation...")
                ensure_auth(auth_folder=args.auth_folder)
                print("✓ Auth state ready.")
            except Exception as e:
                print(f"Warning: Auto-login failed: {e}")
                print(
                    "Evaluation may fail if eval cases require storage_state. "
                    "Use --skip-auto-login to suppress this step."
                )
        else:
            print(
                "ℹ Skipping auto-login: no eval cases require storage_state "
                "(Odysseys / open-web tasks)."
            )

    # Configure trajectory logging
    enable_trajectories = args.enable_trajectories and not args.disable_trajectories
    include_screenshots = not args.no_screenshots
    configure_trajectory_logging(
        enable_trajectories,
        args.trajectory_dir,
        include_screenshots=include_screenshots,
        write_prompt_stats=bool(enable_trajectories and args.emit_prompt_stats),
        prompt_stats_subdir=args.prompt_stats_dir,
    )

    # Parse eval IDs if provided
    specific_evals = None
    if args.eval_ids:
        specific_evals = [eid.strip() for eid in args.eval_ids.split(",") if eid.strip()]
        total_tasks = len(specific_evals)

    # Step 1: explicit deletion by task id (the most precise tool — runs first
    # so the subsequent backfill/mark steps don't accidentally re-mark deleted
    # partials in the same invocation).
    if args.purge_eval_ids:
        ids_to_purge = [
            eid.strip() for eid in args.purge_eval_ids.split(",") if eid.strip()
        ]
        affected = purge_eval_ids(
            args.trajectory_dir,
            ids_to_purge,
            prompt_stats_subdir=args.prompt_stats_dir,
        )
        print(
            f"Purged artifacts for {len(affected)} of {len(ids_to_purge)} requested "
            f"eval ID(s) under '{args.trajectory_dir}'."
        )
        if affected:
            preview = ", ".join(sorted(affected)[:10])
            suffix = ", ..." if len(affected) > 10 else ""
            print(f"  Affected eval IDs: {preview}{suffix}")

    # Step 2: opportunistic backfill of `completed: true` from ADK eval_history.
    # Cheap, accurate, but partial — ADK may not have flushed a result file for
    # every successful case if the run aborted mid-way. Use --mark-all-completed
    # below to cover the rest once partials are gone.
    if args.purge_incomplete or args.resume or args.mark_all_completed:
        backfilled = backfill_completed_marker(
            args.trajectory_dir, agent_dir=args.agent_module
        )
        if backfilled:
            print(
                f"Backfilled 'completed' marker on {backfilled} trajectory JSON(s) "
                f"using {args.agent_module}/.adk/eval_history."
            )

    # Step 3: blanket marker stamp — only run AFTER explicit purges so we don't
    # mark known-bad trajectories as completed by mistake.
    if args.mark_all_completed:
        marked = mark_all_completed(args.trajectory_dir)
        print(
            f"Marked 'completed: true' on {marked} additional trajectory JSON(s) "
            f"in '{args.trajectory_dir}'."
        )

    # Step 4: purge anything still not marked completed.
    if args.purge_incomplete:
        purged = purge_incomplete_trajectories(
            args.trajectory_dir,
            prompt_stats_subdir=args.prompt_stats_dir,
            dry_run=args.purge_incomplete_dry_run,
        )
        verb = "Would purge" if args.purge_incomplete_dry_run else "Purged"
        print(f"{verb} {len(purged)} incomplete trajectory(ies) from '{args.trajectory_dir}'.")
        if purged:
            preview = ", ".join(sorted(purged)[:10])
            suffix = ", ..." if len(purged) > 10 else ""
            print(f"  Affected eval IDs: {preview}{suffix}")

    # Step 5: figure out the resume set.
    progress_initial = 0
    if args.resume:
        candidate = set(specific_evals) if specific_evals else None
        missing, total_in_scope, completed_count = compute_missing_eval_ids(
            args.eval_file, args.trajectory_dir, candidate_set=candidate
        )
        print(
            f"Resume: {completed_count}/{total_in_scope} task(s) already completed "
            f"in '{args.trajectory_dir}'; {len(missing)} remaining."
        )
        if not missing:
            print("✓ Nothing to do — all tasks already completed.")
            return 0
        specific_evals = missing
        total_tasks = total_in_scope
        progress_initial = completed_count

    if args.no_run:
        print("--no-run set: skipping adk eval; maintenance-only invocation.")
        return 0

    # Record time just before launching so we can filter ADK result files to this run only
    import time as _time
    run_start_time = _time.time()

    adk_log_file = args.adk_log_file
    if adk_log_file is None and enable_trajectories and not args.no_adk_log_file:
        os.makedirs(args.trajectory_dir, exist_ok=True)
        adk_log_file = os.path.join(
            os.path.abspath(args.trajectory_dir),
            _time.strftime("adk_eval_%Y%m%d_%H%M%S.log", _time.localtime(run_start_time)),
        )

    if (
        args.adk_log_level == "DEBUG"
        and not args.output_file
        and not adk_log_file
    ):
        print(
            "Note: --adk-log-level DEBUG emits full LLM requests; use "
            "--adk-log-file or --output-file to capture them, or your terminal may be flooded."
        )

    # Run evaluation + post-processing (post-eval always runs so trajectories stay consistent
    # even after Ctrl+C or a non-zero adk exit code).
    exit_code = 1
    try:
        exit_code = run_evaluation(
            agent_module=args.agent_module,
            eval_file=args.eval_file,
            config_file=args.config_file if os.path.exists(args.config_file) else None,
            print_detailed_results=not args.no_detailed_results,
            specific_evals=specific_evals,
            output_file=args.output_file,
            trajectory_dir=args.trajectory_dir if enable_trajectories else None,
            include_screenshots=include_screenshots,
            total_tasks=total_tasks,
            progress_initial=progress_initial,
            adk_log_level=args.adk_log_level,
            adk_log_file=adk_log_file,
            enable_agent_reasoning=args.enable_agent_reasoning,
            observation_mode=args.observation_mode,
            enable_context_summary=args.enable_context_summary,
            context_summary_every_n=args.context_summary_every_n,
            enable_url_restrictions=not args.disable_url_restrictions,
            eval_file_for_merge=args.eval_file if enable_trajectories else None,
            trajectory_sync_interval_sec=args.trajectory_sync_interval,
            eval_run_started_at=run_start_time,
            adk_parallelism=args.adk_parallelism,
            model_profile=args.model_profile,
            model_provider=args.model_provider,
            model_name=args.model_name,
            model_api_base=args.model_api_base,
        )
    finally:
        # Always merge ADK eval_history into trajectory JSONs (even after Ctrl+C / errors)
        # so ``--resume`` and ``--purge-incomplete`` see accurate ``completed`` markers.
        if enable_trajectories:
            print("\n" + "=" * 80)
            print("Post-Evaluation: Processing Trajectories")
            print("=" * 80)

            finalize_trajectories()

            trajectory_files = list_trajectory_json_paths(args.trajectory_dir)
            n_adk = 0
            if trajectory_files:
                n_adk = sync_trajectories_from_adk(
                    args.trajectory_dir,
                    args.agent_module,
                    args.eval_file,
                    since_time=run_start_time,
                    show_progress=True,
                )
            if trajectory_files and not n_adk:
                print(
                    "ℹ No ADK eval_history files matched this run window; "
                    "if trajectories look stale, check my_agent/.adk/eval_history."
                )

            run_files = [
                f
                for f in trajectory_files
                if os.path.getmtime(f) >= run_start_time
            ]
            if not run_files:
                run_files = trajectory_files

            if args.emit_prompt_stats and trajectory_files:
                refresh_prompt_stats_sidecars(
                    trajectory_files,
                    args.trajectory_dir,
                    args.prompt_stats_dir,
                )

            if args.generate_html and not args.no_html:
                print()
                html_files = generate_html_trajectories(
                    trajectory_dir=args.trajectory_dir,
                    agent_dir=args.agent_module,
                    output_dir=args.trajectory_dir,
                    wait_for_files=True,
                    max_wait_seconds=3,
                    specific_files=run_files if run_files else None,
                )

                if html_files:
                    print("\n📊 Trajectory Reports:")
                    for html_file in html_files:
                        print(f"   file://{os.path.abspath(html_file)}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
