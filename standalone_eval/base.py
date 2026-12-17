"""Benchmark-agnostic base interface for evaluation harnesses.

Every benchmark plugin must subclass :class:`BenchmarkEvaluator` and register
itself in ``standalone_eval.BENCHMARK_REGISTRY``.

Minimal contract
----------------
* ``evaluate(trajectory_path, config_path) -> float``   – score in [0, 1]
* ``load_config(config_path) -> dict``                  – parse task config
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path


class BenchmarkEvaluator(ABC):
    """Abstract base for benchmark-specific evaluation logic.

    Subclasses are responsible for loading their own trajectory format,
    parsing their own config schema, and returning a scalar score.
    """

    # Human-readable name shown in CLI / reports.  Override in subclasses.
    benchmark_name: str = "unknown"

    @abstractmethod
    def evaluate(
        self,
        trajectory_path: str | Path,
        config_path: str | Path,
    ) -> float:
        """Evaluate one agent run and return a score in [0, 1].

        Parameters
        ----------
        trajectory_path:
            Path to the benchmark-specific trajectory file.
        config_path:
            Path to the benchmark-specific task configuration file.

        Returns
        -------
        float
            Score between 0.0 (failure) and 1.0 (success).
        """
        ...

    def load_config(self, config_path: str | Path) -> dict:
        """Parse a task config file.  Default implementation reads JSON.

        Override when the config format is not plain JSON (e.g. YAML, TOML).
        """
        with open(config_path, encoding="utf-8") as f:
            return json.load(f)
