#!/usr/bin/env python3
"""
Chunk ``eval_cases`` IDs and invoke ``scripts/run_evaluation.py`` once per chunk.

This is intentionally thin: each subprocess is identical to running
``run_evaluation.py`` yourself with ``--eval-ids`` set to that slice only.

If one batch exits non-zero (e.g. LLM ``ContextWindowExceededError``, flaky infra),
that reflects ``adk eval`` / runner behaviour — **not** this splitter. By default we
still **continue** remaining batches so long runs finish; pass
``--stop-on-batch-failure`` if you want the old \"abort on first bad batch\" behaviour.

Forwarded CLI tokens after ``--`` go to each child (except injected ``--eval-ids`` /
``--output-file`` pairs).

Example::

    python scripts/run_evaluation_batched.py \\
        --eval-file eval_sets/final_exp_100_subset \\
        --batch-size 10 \\
        --trajectory-dir eval_sets/run_$(date +%Y%m%d_%H%M%S) \\
        -- \\
        --enable-agent-reasoning \\
        --agent-module my_agent \\
        --no-html
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_eval_ids(eval_file: Path) -> List[str]:
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("eval_cases") or []
    ids: List[str] = []
    for case in cases:
        if isinstance(case, dict):
            eid = case.get("eval_id")
            if eid:
                ids.append(str(eid))
    return ids


def chunk_list(items: Sequence[str], size: int) -> Iterator[Tuple[int, List[str]]]:
    for i in range(0, len(items), size):
        batch_idx = i // size
        yield batch_idx, list(items[i : i + size])


def strip_forwarded_conflicts(forwarded: List[str]) -> List[str]:
    """Remove passthrough tokens that collide with injected parent args."""

    skip_next = False
    out: List[str] = []
    i = 0
    blocked = frozenset({"--eval-ids", "--output-file"})
    while i < len(forwarded):
        tok = forwarded[i]
        if skip_next:
            skip_next = False
            i += 1
            continue
        if tok in blocked:
            if i + 1 < len(forwarded) and not forwarded[i + 1].startswith("-"):
                skip_next = True
                i += 2
                continue
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


@dataclass
class BatchResult:
    batch_index: int
    eval_ids: List[str]
    output_file: str
    exit_code: int


def main() -> int:
    repo = _repo_root()
    defaults = argparse.ArgumentDefaultsHelpFormatter

    parser = argparse.ArgumentParser(
        description="Chunk an eval JSON into multiple run_evaluation.py subprocesses.",
        formatter_class=defaults,
        epilog=(
            "Pass flags for run_evaluation.py after `--`. "
            "Do not pass `--eval-ids` or `--output-file` there — injected per batch. "
            "Use `--stop-on-batch-failure` to abort on the first non-zero batch "
            "(previous default)."
        ),
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        required=True,
        help="Eval JSON (same as run_evaluation.py); used only to list eval_id order.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Tasks per subprocess (default 10 → 10 runs for a 100-case file).",
    )
    parser.add_argument(
        "--trajectory-dir",
        type=str,
        required=True,
        help=(
            "Directory forwarded to each run with --trajectory-dir. "
            "Use disjoint task batches + task-scoped filenames, so one dir is OK."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Where to write per-batch results files. "
            "Default: mkdir --trajectory-dir if missing, otherwise repo root."
        ),
    )
    parser.add_argument(
        "--runner",
        type=Path,
        default=repo / "scripts" / "run_evaluation.py",
        help="Path to run_evaluation.py",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        metavar="INT",
        help=(
            "If set, shuffle eval IDs with this RNG seed before chunking "
            "(reproducible non-sequential grouping)."
        ),
    )
    parser.add_argument(
        "--start-batch",
        type=int,
        default=0,
        metavar="N",
        help="0-based batch index to start from (resume partial suite).",
    )
    parser.add_argument(
        "--end-batch-exclusive",
        type=int,
        default=None,
        metavar="N",
        help="Upper bound batch index (default: all batches after --start-batch).",
    )
    parser.add_argument(
        "--stop-on-batch-failure",
        action="store_true",
        help=(
            "Exit after the first batch with non-zero status. "
            "Default is to keep running later batches (suite-wide exit code "
            "still reflects whether any batch failed)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands only; do not execute.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Append one JSON Lines record per batch (exit code, ids, paths, time).",
    )
    parser.add_argument(
        "forwarded",
        nargs=argparse.REMAINDER,
        help='Extra arguments for run_evaluation.py (recommended: after "--").',
    )

    args = parser.parse_args()
    forwarded_raw = args.forwarded
    if forwarded_raw and forwarded_raw[0] == "--":
        forwarded_raw = forwarded_raw[1:]
    forwarded = strip_forwarded_conflicts(forwarded_raw)

    eval_path = args.eval_file
    if not eval_path.is_absolute():
        eval_path = (repo / eval_path).resolve()
    if not eval_path.is_file():
        print(f"Error: eval file not found: {eval_path}", file=sys.stderr)
        return 2

    eval_ids = load_eval_ids(eval_path)
    if not eval_ids:
        print(f"Error: no eval_id entries in {eval_path}", file=sys.stderr)
        return 2

    if args.batch_size < 1:
        print("--batch-size must be >= 1", file=sys.stderr)
        return 2

    if args.shuffle_seed is not None:
        rng = random.Random(args.shuffle_seed)
        eval_ids = list(eval_ids)
        rng.shuffle(eval_ids)

    r = len(eval_ids) % args.batch_size
    if r != 0:
        print(
            f"Warning: {len(eval_ids)} tasks is not divisible by batch size "
            f"{args.batch_size}; last batch has {r} tasks.",
            file=sys.stderr,
        )

    batches = list(chunk_list(eval_ids, args.batch_size))
    if args.start_batch < 0 or args.start_batch > len(batches) - 1:
        print(
            f"Error: --start-batch {args.start_batch} out of range "
            f"(0..{max(0, len(batches) - 1)})",
            file=sys.stderr,
        )
        return 3

    end_excl = (
        args.end_batch_exclusive if args.end_batch_exclusive is not None else len(batches)
    )
    if end_excl < args.start_batch or end_excl > len(batches):
        print(
            f"Error: --end-batch-exclusive {end_excl} invalid "
            f"(must be > --start-batch and <= {len(batches)})",
            file=sys.stderr,
        )
        return 3

    runner = args.runner if args.runner.is_absolute() else (repo / args.runner).resolve()
    if not runner.is_file():
        print(f"Error: runner not found: {runner}", file=sys.stderr)
        return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    traj_dir_abs = Path(args.trajectory_dir)
    if not traj_dir_abs.is_absolute():
        traj_dir_abs = (repo / traj_dir_abs).resolve()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = traj_dir_abs
    elif not output_dir.is_absolute():
        output_dir = (repo / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    traj_dir_abs.mkdir(parents=True, exist_ok=True)

    print(
        f"Batch eval: {len(eval_ids)} tasks → {len(batches)} batches of "
        f"up to {args.batch_size}; running batches [{args.start_batch}, {end_excl})\n"
        f"eval_file={eval_path}\n"
        f"trajectory_dir={traj_dir_abs}\n"
        f"runner={runner}\n"
    )

    results: List[BatchResult] = []
    overall_exit = 0

    for batch_idx in range(args.start_batch, end_excl):
        chunk_ids = batches[batch_idx][1]
        eval_ids_csv = ",".join(chunk_ids)
        out_file = output_dir / f"results_batch{batch_idx + 1:02d}_of_{len(batches)}_{ts}.txt"

        cmd: List[str] = [
            sys.executable,
            str(runner),
            *forwarded,
            "--eval-file",
            str(eval_path),
            "--trajectory-dir",
            str(traj_dir_abs),
            "--eval-ids",
            eval_ids_csv,
            "--output-file",
            str(out_file),
        ]

        banner = (
            f"\n{'=' * 72}\n"
            f"BATCH {batch_idx + 1}/{len(batches)}  ({len(chunk_ids)} tasks)\n"
            f"{'=' * 72}\n"
            f"$ {' '.join(cmd)}\n"
        )
        print(banner)

        if args.dry_run:
            code = 0
        else:
            proc = subprocess.run(cmd, cwd=str(repo))
            code = int(proc.returncode)

        if code != 0:
            overall_exit = max(overall_exit, code)
        row = BatchResult(batch_index=batch_idx, eval_ids=list(chunk_ids), output_file=str(out_file), exit_code=code)
        results.append(row)

        if args.manifest:
            manifest_path = (
                args.manifest if args.manifest.is_absolute() else (repo / args.manifest).resolve()
            )
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "timestamp": ts,
                "batch_index": batch_idx,
                "batch_one_based": batch_idx + 1,
                "batch_count": len(batches),
                "exit_code": code,
                "eval_ids": chunk_ids,
                "output_file": str(out_file),
                "trajectory_dir": str(traj_dir_abs),
            }
            with open(manifest_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if code != 0 and not args.dry_run:
            hint = (
                f"\n⚠ Batch {batch_idx + 1} exited with code {code} "
                f"(often ADK/inference — check tail of:\n   {out_file}\n"
                f"   or adk_eval_*.log under {traj_dir_abs})."
            )
            if args.stop_on_batch_failure:
                print(
                    hint
                    + "\nStopping (--stop-on-batch-failure). "
                    + f"Resume with --start-batch {batch_idx}\n",
                    file=sys.stderr,
                )
                break
            print(hint + "\nContinuing remaining batches.\n", file=sys.stderr)

    failed_n = sum(1 for r in results if r.exit_code != 0)
    print("\nSummary")
    print("-------")
    for r in results:
        status = "ok" if r.exit_code == 0 else f"FAILED({r.exit_code})"
        ids_preview = ", ".join(r.eval_ids[:5])
        if len(r.eval_ids) > 5:
            ids_preview += ", …"
        print(f"batch {r.batch_index + 1}: {status} | {len(r.eval_ids)} ids [{ids_preview}]")
        print(f"           → {r.output_file}")
    if failed_n:
        print(f"\n{failed_n}/{len(results)} batch(es) non-zero exit — inspect logs above.")

    return overall_exit


if __name__ == "__main__":
    sys.exit(main())
