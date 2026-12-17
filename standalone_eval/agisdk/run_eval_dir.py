"""Batch-evaluate a directory of ADK trajectory JSON files against agisdk (REAL-benchmark)
tasks and emit an XLSX report, mirroring ``standalone_eval.webarena.run_eval_dir``.

Each trajectory's task is resolved from its ``task_id`` field (or filename suffix),
which must be a canonical agisdk task reference such as ``v2.dashdish-1``.

Example:
    python -m standalone_eval.agisdk.run_eval_dir \\
        --trajectories-dir eval_sets/my_agisdk_run_trajectories

    # Only specific tasks, with the best-effort live env_state fallback enabled:
    python -m standalone_eval.agisdk.run_eval_dir \\
        --trajectories-dir eval_sets/my_agisdk_run_trajectories \\
        --eval-ids "v2.dashdish-1, v2.omnizon-3" \\
        --allow-live-fetch
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from tqdm import tqdm

from .evaluate import run_single
from .task_config import resolve_task_config
from .trajectory_loader import infer_task_ref


@dataclass(frozen=True)
class ReportRow:
    task_ref: str
    json_file_name: str
    site: str
    goal: str
    model_response: str
    env_state_source: str
    score: float
    reward: float
    points: Any
    elapsed_seconds: float | None
    num_steps: int
    error: str


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _site_name(task_config) -> str:
    website = getattr(task_config, "config_json", {}).get("website", {})
    if isinstance(website, dict):
        return str(website.get("name") or website.get("id") or "")
    return ""


def _parse_iso_datetime(value: Any):
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _elapsed_seconds(payload: dict[str, Any]) -> float | None:
    start = _parse_iso_datetime(payload.get("start_time"))
    end = _parse_iso_datetime(payload.get("end_time"))
    if start is None or end is None:
        return None
    delta = (end - start).total_seconds()
    return delta if delta >= 0 else 0.0


def _trajectory_paths(trajectories_dir: Path, pattern: str) -> list[Path]:
    return sorted(p for p in trajectories_dir.glob(pattern) if p.is_file() and p.suffix.lower() == ".json")


def _parse_eval_ids_filter(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    values = {part.strip() for part in raw.split(",") if part.strip()}
    return values or None


def _matches_eval_filter(task_ref: str, eval_filter: set[str] | None) -> bool:
    if eval_filter is None:
        return True
    return any(task_ref == item or task_ref.endswith(item) for item in eval_filter)


def _write_xlsx(out_path: Path, rows: list[ReportRow]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "report"

    headers = [
        "task ref",
        "json file name",
        "site",
        "goal",
        "model response",
        "env_state source",
        "score (0..1)",
        "reward",
        "points",
        "time spent (sec)",
        "steps",
        "error",
    ]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r in rows:
        ws.append(
            [
                r.task_ref,
                r.json_file_name,
                r.site,
                r.goal,
                r.model_response,
                r.env_state_source,
                round(float(r.score), 2),
                r.reward,
                r.points if r.points is not None else "",
                round(float(r.elapsed_seconds), 2) if r.elapsed_seconds is not None else "",
                int(r.num_steps),
                r.error,
            ]
        )

    ws.freeze_panes = "A2"
    widths = [22, 46, 18, 46, 46, 16, 14, 10, 10, 16, 10, 32]
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=len(headers)):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate ADK trajectories against agisdk/REAL-benchmark tasks."
    )
    parser.add_argument("--trajectories-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="trajectory*.json")
    parser.add_argument("--report-name", default="agisdk_validation_report.xlsx")
    parser.add_argument("--llm", default="gpt-4.1")
    parser.add_argument(
        "--allow-live-fetch",
        action="store_true",
        help="Best-effort env_state fallback for trajectories that didn't capture it.",
    )
    parser.add_argument(
        "--eval-ids",
        type=str,
        default=None,
        help="Comma-separated task refs (or suffixes) to include, e.g. 'v2.dashdish-1, omnizon-3'.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    trajectories_dir: Path = args.trajectories_dir
    if not trajectories_dir.exists():
        raise SystemExit(f"--trajectories-dir does not exist: {trajectories_dir}")

    traj_paths = _trajectory_paths(trajectories_dir, args.pattern)
    if not traj_paths:
        raise SystemExit(f"No trajectory JSON files found in {trajectories_dir} matching {args.pattern!r}")

    eval_filter = _parse_eval_ids_filter(args.eval_ids)

    rows: list[ReportRow] = []
    progress = tqdm(traj_paths, desc="Validating agisdk trajectories", unit="traj", file=sys.stderr, dynamic_ncols=True)
    for traj_path in progress:
        try:
            payload = _read_json(traj_path)
            task_ref = infer_task_ref(payload, traj_path)
        except Exception as exc:
            tqdm.write(f"[skip] {traj_path.name}: {exc}", file=sys.stderr)
            continue

        if not _matches_eval_filter(task_ref, eval_filter):
            continue

        try:
            task_config = resolve_task_config(task_ref)
        except Exception as exc:
            tqdm.write(f"[skip] {traj_path.name}: could not resolve task '{task_ref}': {exc}", file=sys.stderr)
            continue

        try:
            result = run_single(
                traj_path,
                task_ref,
                llm=args.llm,
                allow_live_fetch=args.allow_live_fetch,
            )
            rows.append(
                ReportRow(
                    task_ref=task_ref,
                    json_file_name=traj_path.name,
                    site=_site_name(task_config),
                    goal=result.get("goal", ""),
                    model_response=result.get("model_response", ""),
                    env_state_source=result.get("env_state_source", "missing"),
                    score=float(result.get("score", 0.0)),
                    reward=float(result.get("reward", 0.0) or 0.0),
                    points=result.get("points"),
                    elapsed_seconds=_elapsed_seconds(payload),
                    num_steps=int(result.get("num_steps", 0)),
                    error=str(result.get("error") or ""),
                )
            )
        except Exception as exc:
            tqdm.write(f"[error] {traj_path.name}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            rows.append(
                ReportRow(
                    task_ref=task_ref,
                    json_file_name=traj_path.name,
                    site=_site_name(task_config),
                    goal="",
                    model_response="",
                    env_state_source="missing",
                    score=0.0,
                    reward=0.0,
                    points=None,
                    elapsed_seconds=_elapsed_seconds(payload),
                    num_steps=_safe_step_count(payload),
                    error=str(exc),
                )
            )

    out_path = trajectories_dir / args.report_name
    _write_xlsx(out_path, rows)
    print(f"Wrote report: {out_path}", file=sys.stderr)
    if rows:
        avg_score = sum(r.score for r in rows) / len(rows)
        print(f"Evaluated {len(rows)} trajectorie(s); average score: {avg_score:.3f}", file=sys.stderr)


def _safe_step_count(payload: dict[str, Any]) -> int:
    steps = payload.get("steps")
    return len(steps) if isinstance(steps, list) else 0


if __name__ == "__main__":
    main()
