"""Objective evaluation of clustering configurations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ml2dac.clustering_cs.config_space import Config, SearchSpace, config_key, run_config
from ml2dac.cvis import CVIHandler

#: Score assigned to failed or degenerate configurations (all objectives are maximised).
FAILURE_SCORE = -1e6
#: Clusterings that label more than this fraction as noise are rejected, as are clusterings
#: with more clusters than the search space's ``max_clusters`` (also for DBSCAN, MeanShift and
#: Affinity Propagation, which have no cluster-count parameter).
MAX_NOISE_FRACTION = 0.5
#: Clusterings in which one cluster holds more than this fraction of all points are degenerate
#: (e.g. one giant cluster plus a few isolated outliers) and rejected. Several internal CVIs
#: (silhouette, Davies-Bouldin, Dunn, COP) otherwise prefer such solutions on real data.
MAX_CLUSTER_SHARE = 0.95
#: Bounded CVIs whose score is weighted by the fraction of non-noise points. Noise points
#: contribute 0, like singleton clusters in the silhouette and like noise in the original
#: DBCV definition (Moulavi et al., 2014). Without this, mostly-noise clusterings score well.
NOISE_WEIGHTED_CVIS = frozenset({"silhouette", "dbcv"})


def search_score(handler: CVIHandler, cvi: str, X: np.ndarray, labels: np.ndarray) -> float:
    """The score the search optimizes: direction-normalised CVI, noise-weighted for the CVIs in
    :data:`NOISE_WEIGHTED_CVIS`; ``nan`` if the CVI is undefined for ``labels``."""
    try:
        score = float(handler.score(cvi, X, labels))
    except Exception:  # noqa: BLE001 - a failing CVI must not abort the search
        return float("nan")
    if cvi in NOISE_WEIGHTED_CVIS:
        score *= 1.0 - float(np.mean(labels == -1))
    return score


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
            sizes = np.unique(labels[labels != -1], return_counts=True)[1]
            n_clusters = len(sizes)
            largest_share = float(sizes.max()) / len(labels) if n_clusters else 1.0
            score = float("nan")
            if (
                noise_fraction <= MAX_NOISE_FRACTION
                and n_clusters <= self.space.max_clusters
                and largest_share <= MAX_CLUSTER_SHARE
            ):
                score = search_score(self.handler, self.cvi, self.X, labels)
            valid = bool(np.isfinite(score))
            result = Evaluation(
                config, float(score) if valid else FAILURE_SCORE, valid, runtime, n_clusters, labels
            )
        self._cache[key] = result
        return result
