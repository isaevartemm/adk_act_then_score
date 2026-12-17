"""Evaluate a single ADK trajectory with Odysseys rubric scoring."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from .rubric_judge import DEFAULT_MODEL, evaluate_loaded_trajectory, make_client
from .task_index import load_task_index
from .trajectory_loader import load_adk_trajectory


async def run(
    *,
    trajectory_path: Path,
    task_source_json: Path,
    model: str,
    api_key: str | None = None,
    api_base: str | None = None,
    gemini_api_key: str | None = None,
    max_images: int = 0,
) -> dict:
    loaded = load_adk_trajectory(trajectory_path)
    task_index = load_task_index(task_source_json)
    if loaded.task_id not in task_index:
        raise SystemExit(f"task_id {loaded.task_id} from {trajectory_path} not found in {task_source_json}")
    backend, client = make_client(
        model=model,
        api_key=api_key,
        api_base=api_base,
        gemini_api_key=gemini_api_key,
    )
    return await evaluate_loaded_trajectory(
        loaded,
        task_meta=task_index[loaded.task_id],
        client=client,
        backend=backend,
        model=model,
        max_images=max_images,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one trajectory using Odysseys rubric judge.")
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--task-source-json", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    env_path = args.env_file if args.env_file is not None else Path(".env")
    if env_path.is_file():
        if load_dotenv is None:
            raise SystemExit(f"Found {env_path} but python-dotenv is not installed.")
        load_dotenv(dotenv_path=env_path, override=False)
    elif args.env_file is not None:
        raise SystemExit(f"--env-file path does not exist: {env_path}")

    result = asyncio.run(
        run(
            trajectory_path=args.trajectory,
            task_source_json=args.task_source_json,
            model=args.model,
            api_key=args.api_key,
            api_base=args.api_base,
            gemini_api_key=args.gemini_api_key,
            max_images=args.max_images,
        )
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Result written to: {args.output}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
