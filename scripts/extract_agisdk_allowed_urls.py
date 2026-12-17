#!/usr/bin/env python3
"""
Extract the agisdk / REAL-benchmark webclone URL allowlist and verify that no
task requires a general-use external website (google, bing, wikipedia, ...).

This backs the uniform URL guardrail in ``my_agent/agent.py``: the primary
mechanism allows each task's own ``start_url`` base at runtime, and this script
generates a static whitelist (``my_agent/agisdk_allowed_urls.json``) as a
documented backup and audit artifact.

What it does:
  1. Scans every task JSON under
     ``agisdk/src/agisdk/REAL/browsergym/webclones/{v1,v2}/tasks/*.json``.
  2. Collects each task's ``website.url`` origin (scheme://host), deduped and
     sorted, and writes them to ``my_agent/agisdk_allowed_urls.json``.
  3. Asserts every task has a non-empty ``website.url`` (proves each task has a
     start URL). Reports any task missing it.
  4. Scans each task's ``goal`` + ``evals`` text for external domains
     (google/bing/wikipedia/...) and asserts none are present (proves tasks are
     self-contained on their webclone domain and never need general-use sites).

Usage:
    python scripts/extract_agisdk_allowed_urls.py
    python scripts/extract_agisdk_allowed_urls.py --check   # exit 1 on any issue, do not write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WEBCLONES_DIR = _REPO_ROOT / "agisdk" / "src" / "agisdk" / "REAL" / "browsergym" / "webclones"
_DEFAULT_OUTPUT = _REPO_ROOT / "my_agent" / "agisdk_allowed_urls.json"

# General-use / external domains that must never be required by a REAL task.
# Matched as substrings against each task's goal + evals text.
_EXTERNAL_DOMAIN_MARKERS = [
    "google.com",
    "bing.com",
    "duckduckgo.com",
    "wikipedia.org",
    "youtube.com",
    "amazon.com",
    "facebook.com",
    "twitter.com",
    "x.com",
    "reddit.com",
    "yahoo.com",
]


def _origin(url: str) -> str | None:
    """Return the scheme://host origin for a URL (matches agent._normalize_base_url)."""
    parsed = urlparse(url.strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return None


def _iter_task_files() -> list[Path]:
    """All task JSON files under v1/tasks and v2/tasks (sorted, stable)."""
    files: list[Path] = []
    for version_dir in sorted(_WEBCLONES_DIR.glob("*/tasks")):
        files.extend(sorted(version_dir.glob("*.json")))
    return files


def _eval_text(config: dict) -> str:
    """Flatten the goal + evals of a task config into one searchable string."""
    parts: list[str] = [str(config.get("goal", ""))]
    for ev in config.get("evals", []) or []:
        if isinstance(ev, dict):
            for key in ("rubric", "query", "description", "expected_value", "script"):
                val = ev.get(key)
                if val is not None:
                    parts.append(str(val))
        else:
            parts.append(str(ev))
    return "\n".join(parts).lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=str,
        default=str(_DEFAULT_OUTPUT),
        help=f"Output whitelist JSON path (default: {_DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify only: do not write the whitelist; exit non-zero on any issue.",
    )
    args = parser.parse_args(argv)

    if not _WEBCLONES_DIR.is_dir():
        print(f"ERROR: webclones dir not found: {_WEBCLONES_DIR}", file=sys.stderr)
        return 2

    task_files = _iter_task_files()
    if not task_files:
        print(f"ERROR: no task JSON files found under {_WEBCLONES_DIR}", file=sys.stderr)
        return 2

    origins: set[str] = set()
    missing_start_url: list[str] = []
    unparseable_url: list[tuple[str, str]] = []
    external_hits: list[tuple[str, list[str]]] = []

    for path in task_files:
        rel = path.relative_to(_REPO_ROOT)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: could not read {rel}: {exc}", file=sys.stderr)
            return 2

        url = (config.get("website") or {}).get("url", "")
        if not url or not str(url).strip():
            missing_start_url.append(str(rel))
        else:
            origin = _origin(str(url))
            if origin is None:
                unparseable_url.append((str(rel), str(url)))
            else:
                origins.add(origin)

        text = _eval_text(config)
        hits = sorted({m for m in _EXTERNAL_DOMAIN_MARKERS if m in text})
        if hits:
            external_hits.append((str(rel), hits))

    print(f"Scanned {len(task_files)} task file(s) under {_WEBCLONES_DIR.relative_to(_REPO_ROOT)}")
    print(f"Distinct webclone origins: {len(origins)}")
    for origin in sorted(origins):
        print(f"  {origin}")

    ok = True

    print("\n[check] every task has a start URL (website.url):")
    if missing_start_url:
        ok = False
        print(f"  FAIL: {len(missing_start_url)} task(s) missing website.url:")
        for rel in missing_start_url:
            print(f"    {rel}")
    else:
        print("  PASS: all tasks have a non-empty website.url")

    if unparseable_url:
        ok = False
        print(f"\n  FAIL: {len(unparseable_url)} task(s) have an unparseable website.url:")
        for rel, url in unparseable_url:
            print(f"    {rel}: {url!r}")

    print("\n[check] no task requires an external / general-use website:")
    if external_hits:
        ok = False
        print(f"  FAIL: {len(external_hits)} task(s) reference external domains:")
        for rel, hits in external_hits:
            print(f"    {rel}: {', '.join(hits)}")
    else:
        print("  PASS: no external domains (google/bing/wikipedia/...) referenced")

    if not ok:
        print("\nVerification failed.", file=sys.stderr)
        return 1

    if args.check:
        print("\n--check: verification passed (no file written).")
        return 0

    payload = {
        "_comment": (
            "Auto-generated by scripts/extract_agisdk_allowed_urls.py. "
            "Static backup allowlist of agisdk/REAL webclone origins for the "
            "uniform URL guardrail in my_agent/agent.py. The agent primarily "
            "allows each task's own start_url base at runtime; regenerate this "
            "file when task webclone URLs change."
        ),
        "allowed_origins": sorted(origins),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n✓ Wrote {len(origins)} origin(s) to {out_path.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
