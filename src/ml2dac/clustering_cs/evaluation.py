"""Objective evaluation of clustering configurations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ml2dac.clustering_cs.config_space import Config, SearchSpace, config_key, run_config
from ml2dac.cvis import CVIHandler

#: Score assigned to failed or degenerate configurations (all objectives are maximised).
FAILURE_SCORE = -1e6
#: Clusterings that label more than this fraction as noise are rejected.
MAX_NOISE_FRACTION = 0.5


@dataclass
class Evaluation:
    config: Config
    score: float
    valid: bool
    runtime: float
    n_clusters: int
    labels: np.ndarray = field(repr=False)


class ClusteringEvaluator:
    """Fit a configuration on ``X`` and score it with an internal CVI (larger is better)."""

    def __init__(
        self,
        X: np.ndarray,
        space: SearchSpace,
        cvi: str = "silhouette",
        seed: int = 0,
        handler: CVIHandler | None = None,
    ) -> None:
        self.X = np.asarray(X, dtype=float)
        self.space = space
        self.cvi = cvi
        self.seed = seed
        self.handler = handler or CVIHandler()
        if cvi not in self.handler.internal_names:
            raise ValueError(f"Unknown CVI '{cvi}'. Choose from {self.handler.internal_names}.")
        self._cache: dict[str, Evaluation] = {}

    def __call__(self, config: Config) -> Evaluation:
        key = config_key(config)
        if key in self._cache:
            return self._cache[key]
        start = time.perf_counter()
        try:
            labels = run_config(config, self.X, self.space, self.seed)
        except Exception:  # noqa: BLE001 - any estimator failure makes the configuration invalid
            labels = None
        runtime = time.perf_counter() - start

        if labels is None or labels.shape[0] != self.X.shape[0]:
            result = Evaluation(config, FAILURE_SCORE, False, runtime, 0, np.full(len(self.X), -1))
        else:
            noise_fraction = float(np.mean(labels == -1))
            n_clusters = len(np.unique(labels[labels != -1]))
            score = float("nan")
            if noise_fraction <= MAX_NOISE_FRACTION:
                try:
                    score = float(self.handler.score(self.cvi, self.X, labels))
                except Exception:  # noqa: BLE001 - a failing CVI must not abort the search
                    score = float("nan")
            valid = bool(np.isfinite(score))
            result = Evaluation(
                config, float(score) if valid else FAILURE_SCORE, valid, runtime, n_clusters, labels
            )
        self._cache[key] = result
        return result
