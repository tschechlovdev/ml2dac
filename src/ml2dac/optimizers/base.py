"""Optimizer abstraction shared by Optuna, SMAC and random search backends."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pandas as pd

from ml2dac.clustering_cs.config_space import Config, SearchSpace
from ml2dac.clustering_cs.evaluation import ClusteringEvaluator, Evaluation


@dataclass
class TrialRecord:
    """One evaluated configuration."""

    number: int
    config: Config
    score: float
    valid: bool
    runtime: float
    n_clusters: int
    warmstart: bool
    best_so_far: float


@dataclass
class OptimizationResult:
    """History of an optimization run (all scores are maximised)."""

    trials: list[TrialRecord] = field(default_factory=list)
    best_evaluation: Evaluation | None = None
    elapsed: float = 0.0

    @property
    def best_config(self) -> Config | None:
        return None if self.best_evaluation is None else self.best_evaluation.config

    @property
    def best_score(self) -> float:
        return float("-inf") if self.best_evaluation is None else self.best_evaluation.score

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "trial": t.number,
                "algorithm": t.config["algorithm"],
                "score": t.score,
                "valid": t.valid,
                "runtime": t.runtime,
                "n_clusters": t.n_clusters,
                "warmstart": t.warmstart,
                "best_so_far": t.best_so_far,
                "params": t.config["params"],
            }
            for t in self.trials
        ]
        return pd.DataFrame(
            rows,
            columns=[
                "trial",
                "algorithm",
                "score",
                "valid",
                "runtime",
                "n_clusters",
                "warmstart",
                "best_so_far",
                "params",
            ],
        )


class Optimizer(ABC):
    """Base class: maximise a clustering evaluator over a :class:`SearchSpace`."""

    name = "base"

    def __init__(self, space: SearchSpace, seed: int = 0) -> None:
        self.space = space
        self.seed = seed

    def optimize(
        self,
        evaluator: ClusteringEvaluator,
        n_trials: int,
        warmstarts: Sequence[Config] = (),
        time_limit: float | None = None,
        callback: Callable[[TrialRecord], None] | None = None,
    ) -> OptimizationResult:
        """Run ``n_trials`` evaluations; ``warmstarts`` are evaluated first.

        Warmstart configurations are projected into the search space (and dropped if their
        algorithm is excluded). They count towards ``n_trials``. ``callback`` is called with
        every finished :class:`TrialRecord` (e.g. to report progress).
        """
        if n_trials < 1:
            raise ValueError("n_trials must be at least 1")
        if time_limit is not None and not time_limit > 0:
            raise ValueError("time_limit must be positive (seconds) or None")
        seeds = [c for c in (self.space.clip(w) for w in warmstarts) if c is not None]
        unique: list[Config] = []
        for c in seeds:
            if c not in unique:
                unique.append(c)
        unique = unique[:n_trials]
        tracker = _Tracker(evaluator, set(map(_freeze, unique)), time_limit, callback)
        self._run(tracker, n_trials, unique)
        tracker.result.elapsed = time.perf_counter() - tracker.start
        return tracker.result

    @abstractmethod
    def _run(self, tracker: _Tracker, n_trials: int, warmstarts: list[Config]) -> None:
        """Backend-specific loop; must call ``tracker(config)`` for every trial."""


def _freeze(config: Config) -> str:
    return repr((config["algorithm"], sorted(config["params"].items())))


class TimeLimitReached(Exception):
    """Raised by the tracker to stop a backend loop once the time budget is exhausted."""


class _Tracker:
    """Evaluates configurations, records history and enforces the time limit."""

    def __init__(
        self,
        evaluator: ClusteringEvaluator,
        warmstart_keys: set[str],
        time_limit: float | None,
        callback: Callable[[TrialRecord], None] | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.warmstart_keys = warmstart_keys
        self.time_limit = time_limit
        self.callback = callback
        self.result = OptimizationResult()
        self.start = time.perf_counter()

    def __call__(self, config: Config) -> float:
        if self.time_limit is not None and self.result.trials:
            if time.perf_counter() - self.start > self.time_limit:
                raise TimeLimitReached
        evaluation = self.evaluator(config)
        best = self.result.best_evaluation
        if best is None or evaluation.score > best.score:
            self.result.best_evaluation = best = evaluation
        record = TrialRecord(
            number=len(self.result.trials),
            config=config,
            score=evaluation.score,
            valid=evaluation.valid,
            runtime=evaluation.runtime,
            n_clusters=evaluation.n_clusters,
            warmstart=_freeze(config) in self.warmstart_keys,
            best_so_far=best.score,
        )
        self.result.trials.append(record)
        if self.callback is not None:
            self.callback(record)
        return evaluation.score
