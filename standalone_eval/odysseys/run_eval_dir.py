"""Batch-evaluate ADK trajectories with Odysseys rubric scoring."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from .rubric_judge import DEFAULT_MODEL, evaluate_loaded_trajectory, make_client, summarize_results
from .task_index import load_task_index
from .trajectory_loader import load_adk_trajectory, is_completed_trajectory


def _parse_eval_ids(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    values = {part.strip() for part in raw.split(",") if part.strip()}
    return values or None


def _matches_eval_filter(task_id: str, eval_filter: set[str] | None) -> bool:
    if eval_filter is None:
        return True
    for item in eval_filter:
        if task_id == item or task_id.startswith(item):
            return True
    return False


def _trajectory_paths(trajectories_dir: Path, pattern: str) -> list[Path]:
    return sorted(p for p in trajectories_dir.glob(pattern) if p.is_file())


async def main_async(args: argparse.Namespace) -> None:
    if not args.trajectories_dir.exists():
        raise SystemExit(f"Trajectories directory not found: {args.trajectories_dir}")
    task_index = load_task_index(args.task_source_json)
    print(f"Loaded {len(task_index)} task(s) from {args.task_source_json}")

    all_paths = _trajectory_paths(args.trajectories_dir, args.pattern)
    if not all_paths:
        raise SystemExit(f"No trajectory JSON files found in {args.trajectories_dir} matching {args.pattern!r}")

    eval_filter = _parse_eval_ids(args.eval_ids)
    loaded_candidates = []
    for path in all_paths:
        try:
            loaded = load_adk_trajectory(path)
        except Exception as exc:
            print(f"[skip] {path.name}: {exc}")
            continue
        if not _matches_eval_filter(loaded.task_id, eval_filter):
            continue
        if loaded.task_id not in task_index:
            print(f"[skip] {path.name}: task_id {loaded.task_id} not found in task source")
            continue
        if not args.include_incomplete and not is_completed_trajectory(loaded):
            continue
        loaded_candidates.append(loaded)

    if not loaded_candidates:
        raise SystemExit("No trajectories eligible for scoring after filtering.")

    output_path = args.output or (args.trajectories_dir / "eval_results_full_traj_per_rubric.json")
    try:
        existing_payload = json.loads(output_path.read_text(encoding="utf-8"))
    except Exception:
        existing_payload = {}
    existing_by_path = {
        str(Path(item["trajectory_path"])): item
        for item in existing_payload.get("tasks", [])
        if isinstance(item, dict) and isinstance(item.get("trajectory_path"), str)
    }

    pending = [loaded for loaded in loaded_candidates if str(loaded.trajectory_path) not in existing_by_path]
    print(f"Found {len(loaded_candidates)} eligible trajectories; evaluating {len(pending)}, reusing {len(loaded_candidates) - len(pending)}.")
    if not pending and len(existing_by_path) >= len(loaded_candidates):
        print("Nothing new to score; regenerating summary from existing results.")

    new_results: list[dict[str, Any]] = []
    if pending:
        backend, client = make_client(
            model=args.model,
            api_key=args.api_key,
            api_base=args.api_base,
            gemini_api_key=args.gemini_api_key,
        )
        semaphore = asyncio.Semaphore(max(1, args.num_workers))

        async def run_one(loaded):
            async with semaphore:
                return await evaluate_loaded_trajectory(
                    loaded,
                    task_meta=task_index[loaded.task_id],
                    client=client,
                    backend=backend,
                    model=args.model,
                    max_images=args.max_images,
                )

        tasks = [asyncio.create_task(run_one(loaded)) for loaded in pending]
        for i, future in enumerate(asyncio.as_completed(tasks), start=1):
            result = await future
            new_results.append(result)
            print(f"Progress: {i}/{len(pending)}, task {result.get('task_id')} done")

    merged_by_path = dict(existing_by_path)
    for result in new_results:
        merged_by_path[str(Path(result["trajectory_path"]))] = result

    ordered_results = [merged_by_path[str(loaded.trajectory_path)] for loaded in loaded_candidates if str(loaded.trajectory_path) in merged_by_path]
    summary = summarize_results(ordered_results, task_index)
    payload = {"summary": summary, "tasks": ordered_results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Results written to: {output_path}")
    print(
        "Summary: average_rubric_score={avg:.4f}; perfect={perfect}/{total} ({rate:.1%}); "
        "trajectory_efficiency={eff:.6f}".format(
            avg=summary["average_rubric_score"],
            perfect=summary["perfect_tasks"],
            total=summary["total_tasks"],
            rate=summary["perfect_task_rate"],
            eff=summary["trajectory_efficiency"],
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch evaluate Odysseys trajectories.")
    parser.add_argument("--trajectories-dir", type=Path, required=True)
    parser.add_argument("--task-source-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pattern", type=str, default="trajectory*.json")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=0, help="Keep only last N screenshots per trajectory; 0 means all.")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--include-incomplete", action="store_true", default=False)
    parser.add_argument("--eval-ids", type=str, default=None, help="Comma-separated SHA or SHA-prefix task ids.")
    args = parser.parse_args()

    env_path = args.env_file if args.env_file is not None else Path(".env")
    if env_path.is_file():
        if load_dotenv is None:
            raise SystemExit(f"Found {env_path} but python-dotenv is not installed.")
        load_dotenv(dotenv_path=env_path, override=False)
    elif args.env_file is not None:
        raise SystemExit(f"--env-file path does not exist: {env_path}")

    if args.api_key is None:
        args.api_key = None
    if args.gemini_api_key is None:
        args.gemini_api_key = None

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
