"""Batch-evaluate a directory of WebArena trajectory JSON files and emit an XLSX report.

This wraps the same evaluator logic used by `standalone_eval.webarena.run_eval`,
but records per-eval-type details (required/given strings, score, similarity) for
each trajectory file.

Example:
    python -m standalone_eval.webarena.run_eval_dir \
        --trajectories-dir eval_sets/test_na_5_cases_trajectories \
        --config-dir config_files

    Optional per-step observation length stats:
    python -m standalone_eval.webarena.run_eval_dir \
        --trajectories-dir eval_sets/test_na_5_cases_trajectories \
        --emit-prompt-stats

    Only specific eval / task ids (comma-separated, ``task_<n>`` or plain integers):
    python -m standalone_eval.webarena.run_eval_dir \
        --trajectories-dir eval_sets/my_run_trajectories \
        --eval-ids "task_6, task_8, 20"
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from tqdm import tqdm

from . import evaluators as _evaluators_mod
from .error_type_classifier import classify_trajectory_error_type
from .evaluators import HTMLContentEvaluator, StringEvaluator, URLEvaluator, evaluator_router
from .prompt_stats import build_prompt_stats_payload
from .task_config import task_config_path
from .trajectory_loader import open_trajectory


@dataclass(frozen=True)
class ReportRow:
    id: int
    json_file_name: str
    sites: str
    required_answer: str
    given_answer: str
    validation_type: str
    score: int
    similarity: float
    elapsed_seconds: float | None
    num_steps: int
    llm_prompt_tokens: int | None
    llm_completion_tokens: int | None
    llm_total_tokens: int | None
    llm_error_type: str


def _safe_similarity(a: str, b: str) -> float:
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


_TRAILING_ID_RE = re.compile(r"_(\d+)\.json$", re.IGNORECASE)
_TRAILING_UNKNOWN_RE = re.compile(r"_unknown\.json$", re.IGNORECASE)


def _infer_task_id(trajectory_json: dict[str, Any], trajectory_path: Path) -> int:
    raw = trajectory_json.get("task_id", None)
    if raw is not None and str(raw).strip() != "" and str(raw).strip().lower() != "unknown":
        s = str(raw).strip()
        if s.lower().startswith("task_"):
            s = s[5:]
        try:
            return int(s, 10)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Trajectory {trajectory_path.name!r} has non-integer task_id {raw!r}"
            ) from exc
    m = _TRAILING_ID_RE.search(trajectory_path.name)
    if not m:
        raise ValueError(
            f"Could not infer task id from trajectory JSON or filename: {trajectory_path.name}"
        )
    return int(m.group(1))


def _parse_eval_ids_filter(raw: str | None) -> set[int] | None:
    """Return a set of integer task ids, or None if ``raw`` is empty / omitted."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if part.lower().startswith("task_"):
            part = part[5:]
        try:
            out.add(int(part, 10))
        except ValueError:
            raise SystemExit(
                f"Invalid --eval-ids entry (expected integer task id): {part!r}"
            ) from None
    return out if out else None


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sites_cell(config: dict[str, Any]) -> str:
    raw = config.get("sites")
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        return ", ".join(str(x) for x in raw)
    return str(raw)


def _string_required_answer(config: dict[str, Any]) -> str:
    ref = config.get("eval", {}).get("reference_answers", {})
    if "exact_match" in ref:
        return str(ref["exact_match"])
    if "must_include" in ref:
        try:
            return " ; ".join(map(str, ref["must_include"]))
        except Exception:
            return str(ref["must_include"])
    if "fuzzy_match" in ref:
        try:
            return " ; ".join(map(str, ref["fuzzy_match"]))
        except Exception:
            return str(ref["fuzzy_match"])
    return json.dumps(ref, ensure_ascii=False)


def _eval_string_match(trajectory: list[dict[str, Any]], config_path: str) -> tuple[int, float, str, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    required = _string_required_answer(config)
    given = str(StringEvaluator.get_last_action(trajectory).get("answer", "") or "")

    evaluator = StringEvaluator()
    score_f = evaluator(trajectory=trajectory, config_file=config_path, page=None, client=None)
    score = int(float(score_f) == 1.0)
    sim = _safe_similarity(required, given)
    return score, sim, required, given


def _eval_url_match(trajectory: list[dict[str, Any]], config_path: str, page) -> tuple[int, float, str, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    required = str(config.get("eval", {}).get("reference_url", "") or "")
    given = str(getattr(page, "url", "") or "")

    evaluator = URLEvaluator()
    score_f = evaluator(trajectory=trajectory, config_file=config_path, page=page, client=None)
    score = int(float(score_f) == 1.0)
    sim = _safe_similarity(required, given)
    return score, sim, required, given


def _eval_program_html(trajectory: list[dict[str, Any]], config_path: str, page) -> tuple[int, float, str, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    targets: list[dict[str, Any]] = list(config.get("eval", {}).get("program_html", []) or [])
    if not targets:
        return 1, 1.0, "", ""

    evaluator = HTMLContentEvaluator()

    required_parts: list[str] = []
    given_parts: list[str] = []
    per_target_scores: list[float] = []
    per_target_sims: list[float] = []

    for target in targets:
        target_url: str = str(target.get("url", "") or "")
        if target_url.startswith("func:"):
            func = target_url.split("func:", 1)[1]
            func = func.replace("__last_url__", str(getattr(page, "url", "") or ""))
            target_url = eval(func, vars(_evaluators_mod))  # noqa: S307

        locator: str = str(target.get("locator", "") or "")
        required_contents = target.get("required_contents", {}) or {}
        required_str = json.dumps(required_contents, ensure_ascii=False)

        if target_url != "last":
            with evaluator._open_live_page(target_url, page) as live_page:  # noqa: SLF001
                selected = evaluator._eval_locator(live_page, target, locator)  # noqa: SLF001
        else:
            selected = evaluator._eval_locator(page, target, locator)  # noqa: SLF001

        selected = str(selected or "")
        required_parts.append(required_str)
        given_parts.append(selected)

        cur_score = 1.0
        if "exact_match" in required_contents:
            cur_score *= float(
                StringEvaluator.exact_match(ref=str(required_contents["exact_match"]), pred=selected)
            )
            sim = _safe_similarity(str(required_contents["exact_match"]), selected)
        elif "must_include" in required_contents:
            req_list = required_contents["must_include"]
            req_list = req_list if isinstance(req_list, list) else [str(req_list)]
            item_sims: list[float] = []
            for content in req_list:
                alts = str(content).split(" |OR| ")
                ok = any(
                    StringEvaluator.must_include(ref=alt, pred=selected, tokenize=False) == 1.0
                    for alt in alts
                )
                cur_score *= float(ok)
                item_sims.append(max(_safe_similarity(alt, selected) for alt in alts))
            sim = sum(item_sims) / max(1, len(item_sims))
        else:
            cur_score = 0.0
            sim = 0.0

        per_target_scores.append(cur_score)
        per_target_sims.append(float(sim))

    overall = 1.0
    for s in per_target_scores:
        overall *= float(s)
    score = int(float(overall) == 1.0)

    similarity = float(sum(per_target_sims) / max(1, len(per_target_sims)))
    required = " || ".join(required_parts)
    given = " || ".join(given_parts)
    return score, similarity, required, given


def _trajectory_paths(trajectories_dir: Path, pattern: str) -> list[Path]:
    paths = sorted(trajectories_dir.glob(pattern))
    out: list[Path] = []
    for p in paths:
        if not (p.is_file() and p.suffix.lower() == ".json"):
            continue
        if _TRAILING_UNKNOWN_RE.search(p.name):
            print(
                f"[run_eval_dir] Skipping orphan trajectory (no task id): {p.name}",
                file=sys.stderr,
            )
            continue
        out.append(p)
    return out


def _safe_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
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


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _wall_clock_seconds(traj_json: dict[str, Any]) -> float | None:
    start = _parse_iso_datetime(traj_json.get("start_time"))
    end = _parse_iso_datetime(traj_json.get("end_time"))
    if end is None:
        steps = traj_json.get("steps")
        if isinstance(steps, list) and steps:
            last = steps[-1] if isinstance(steps[-1], dict) else {}
            end = _parse_iso_datetime(last.get("timestamp"))
    if start is None or end is None:
        return None
    delta = (end - start).total_seconds()
    return delta if delta >= 0 else 0.0


def _step_count(traj_json: dict[str, Any]) -> int:
    steps = traj_json.get("steps")
    if not isinstance(steps, list):
        return 0
    return len(steps)


def _llm_usage_counts(traj_json: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = traj_json.get("llm_usage")
    if not isinstance(usage, dict):
        return None, None, None
    prompt = _safe_int_or_none(usage.get("prompt_tokens"))
    completion = _safe_int_or_none(usage.get("completion_tokens"))
    total = _safe_int_or_none(usage.get("total_tokens"))
    return prompt, completion, total


def _write_xlsx(out_path: Path, rows: Iterable[ReportRow]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "report"

    headers = [
        "id (0-6)",
        "json file name",
        "sites",
        "required answer",
        "given answer",
        "validation type",
        "score (0/1)",
        "similarity (0..1.00)",
        "time spent (sec)",
        "steps",
        "prompt tokens",
        "completion tokens",
        "total tokens",
        "error type",
    ]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r in rows:
        ws.append(
            [
                r.id,
                r.json_file_name,
                r.sites,
                r.required_answer,
                r.given_answer,
                r.validation_type,
                int(r.score),
                round(float(r.similarity), 2),
                round(float(r.elapsed_seconds), 2) if r.elapsed_seconds is not None else "",
                int(r.num_steps),
                r.llm_prompt_tokens if r.llm_prompt_tokens is not None else "",
                r.llm_completion_tokens if r.llm_completion_tokens is not None else "",
                r.llm_total_tokens if r.llm_total_tokens is not None else "",
                r.llm_error_type,
            ]
        )

    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 52
    ws.column_dimensions["C"].width = 28
    ws.column_dimensions["D"].width = 40
    ws.column_dimensions["E"].width = 40
    ws.column_dimensions["F"].width = 16
    ws.column_dimensions["G"].width = 12
    ws.column_dimensions["H"].width = 18
    ws.column_dimensions["I"].width = 16
    ws.column_dimensions["J"].width = 10
    ws.column_dimensions["K"].width = 16
    ws.column_dimensions["L"].width = 18
    ws.column_dimensions["M"].width = 14
    ws.column_dimensions["N"].width = 16

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=14):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Batch-evaluate WebArena trajectory JSON files.")
    parser.add_argument(
        "--trajectories-dir",
        required=True,
        help="Directory containing trajectory JSON files.",
    )
    parser.add_argument(
        "--config-dir",
        default="config_files",
        help="Directory containing <task_id>.json task configs (default: config_files).",
    )
    parser.add_argument(
        "--pattern",
        default="trajectory*.json",
        help="Glob pattern for trajectory files inside --trajectories-dir (default: trajectory*.json).",
    )
    parser.add_argument(
        "--report-name",
        default="validation_report.xlsx",
        help="XLSX filename to create inside --trajectories-dir.",
    )
    parser.add_argument(
        "--emit-prompt-stats",
        action="store_true",
        help=(
            "Also write one JSON file per trajectory with per-step length stats "
            "(markdown, HTML, actions JSON). Output stays separate from the XLSX report."
        ),
    )
    parser.add_argument(
        "--prompt-stats-dir",
        default="prompt_stats",
        help=(
            "Directory name (under --trajectories-dir) for prompt/observation stats JSON files "
            "(default: prompt_stats). Ignored unless --emit-prompt-stats is set."
        ),
    )
    parser.add_argument(
        "--return-error-types",
        action="store_true",
        help=(
            "Classify failed trajectories (score != 1) into one error category "
            "(navigational/logical/extraction/looping) and include it in the XLSX report."
        ),
    )
    parser.add_argument(
        "--eval-ids",
        type=str,
        default=None,
        help=(
            "Optional comma-separated task ids to validate (e.g. "
            "'task_6, task_8, 20'). Matches trajectory JSON task_id / filename."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    trajectories_dir = Path(args.trajectories_dir)
    config_dir = Path(args.config_dir)
    if not trajectories_dir.exists():
        raise SystemExit(f"--trajectories-dir does not exist: {trajectories_dir}")
    if not config_dir.is_dir():
        raise SystemExit(f"--config-dir is not a directory: {config_dir}")

    traj_paths = _trajectory_paths(trajectories_dir, args.pattern)
    if not traj_paths:
        raise SystemExit(f"No trajectory JSON files found in {trajectories_dir} matching {args.pattern!r}")

    eval_ids_filter = _parse_eval_ids_filter(args.eval_ids)
    if eval_ids_filter is not None:
        filtered: list[Path] = []
        for p in traj_paths:
            try:
                tid = _infer_task_id(_read_json(p), p)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logging.getLogger(__name__).warning("Skipping %s: %s", p.name, exc)
                continue
            if tid in eval_ids_filter:
                filtered.append(p)
        traj_paths = filtered
        if not traj_paths:
            raise SystemExit(
                "No trajectory JSON files matched --eval-ids "
                f"(after {args.pattern!r} under {trajectories_dir}); "
                f"wanted task id(s): {sorted(eval_ids_filter)}"
            )

    prompt_stats_root: Path | None = None
    if args.emit_prompt_stats:
        prompt_stats_root = trajectories_dir / args.prompt_stats_dir
        prompt_stats_root.mkdir(parents=True, exist_ok=True)

    rows: list[ReportRow] = []
    error_type_cache: dict[str, str] = {}

    progress = tqdm(
        traj_paths,
        desc="Validating trajectories",
        unit="traj",
        file=sys.stderr,
        dynamic_ncols=True,
        leave=True,
        disable=False,
    )
    for traj_path in progress:
        try:
            traj_json = _read_json(traj_path)
            if prompt_stats_root is not None:
                stats_name = f"{traj_path.stem}.prompt_stats.json"
                stats_path = prompt_stats_root / stats_name
                with open(stats_path, "w", encoding="utf-8") as sf:
                    json.dump(
                        build_prompt_stats_payload(traj_json, traj_path.name),
                        sf,
                        indent=2,
                        ensure_ascii=False,
                    )
            task_id = _infer_task_id(traj_json, traj_path)
            config_path = str(task_config_path(config_dir, task_id))

            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            eval_types = (config.get("eval", {}) or {}).get("eval_types", []) or []
            sites_cell = _sites_cell(config)
            elapsed_seconds = _wall_clock_seconds(traj_json)
            num_steps = _step_count(traj_json)
            llm_prompt_tokens, llm_completion_tokens, llm_total_tokens = _llm_usage_counts(traj_json)

            with open_trajectory(traj_path) as (trajectory, page):
                _ = evaluator_router(config_path)(trajectory, config_path, page, client=None)

                for eval_type in eval_types:
                    if eval_type == "string_match":
                        score, sim, required, given = _eval_string_match(trajectory, config_path)
                    elif eval_type == "url_match":
                        score, sim, required, given = _eval_url_match(trajectory, config_path, page)
                    elif eval_type == "program_html":
                        score, sim, required, given = _eval_program_html(trajectory, config_path, page)
                    else:
                        score, sim, required, given = 0, 0.0, "", ""

                    error_type = ""
                    if args.return_error_types and int(score) != 1:
                        cached = error_type_cache.get(traj_path.name)
                        if cached is None:
                            try:
                                cached = classify_trajectory_error_type(traj_json)
                            except Exception as exc:
                                logging.getLogger(__name__).warning(
                                    "Error type classification failed for %s: %s",
                                    traj_path.name,
                                    exc,
                                )
                                cached = "logical"
                            error_type_cache[traj_path.name] = cached
                        error_type = cached

                    rows.append(
                        ReportRow(
                            id=int(task_id),
                            json_file_name=traj_path.name,
                            sites=sites_cell,
                            required_answer=str(required),
                            given_answer=str(given),
                            validation_type=str(eval_type),
                            score=int(score),
                            similarity=float(sim),
                            elapsed_seconds=elapsed_seconds,
                            num_steps=num_steps,
                            llm_prompt_tokens=llm_prompt_tokens,
                            llm_completion_tokens=llm_completion_tokens,
                            llm_total_tokens=llm_total_tokens,
                            llm_error_type=error_type,
                        )
                    )
        except Exception as exc:
            tqdm.write(
                f"\n[run_eval_dir] ERROR while processing {traj_path.name!r}: {exc}",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)
            raise

    out_path = trajectories_dir / args.report_name
    _write_xlsx(out_path, rows)
    print(f"Wrote report: {out_path}", file=sys.stderr)
    if prompt_stats_root is not None:
        print(f"Wrote prompt/observation stats under: {prompt_stats_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
