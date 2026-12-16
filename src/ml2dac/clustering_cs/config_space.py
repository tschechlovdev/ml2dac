"""Clustering algorithm configuration space (CASH: algorithm + hyperparameters).

A *configuration* is a plain, JSON-serialisable dict::

    {"algorithm": "kmeans", "params": {"n_clusters": 4, "init": "k-means++"}}

The :class:`SearchSpace` is optimizer-agnostic. It can draw random samples, define Optuna
trials (define-by-run) and be converted to a ``ConfigSpace`` for SMAC.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cluster import (
    DBSCAN,
    AffinityPropagation,
    AgglomerativeClustering,
    Birch,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    SpectralClustering,
    estimate_bandwidth,
)
from sklearn.metrics import pairwise_distances
from sklearn.mixture import GaussianMixture

Config = dict[str, Any]

#: Affinity propagation is O(n^2) in memory; larger datasets make the configuration invalid.
MAX_AFFINITY_SAMPLES = 3000
#: Agglomerative clustering stores ``n (n - 1) / 2`` distances (1.6 GB at 20,000 points);
#: larger datasets make the configuration invalid instead of running out of memory.
MAX_AGGLOMERATIVE_SAMPLES = 20000


@dataclass(frozen=True)
class Param:
    """A single hyperparameter definition."""

    name: str
    kind: str  # "int" | "float" | "cat"
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple[str, ...] = ()

    def sample(self, rng: np.random.Generator) -> Any:
        if self.kind == "cat":
            return self.choices[int(rng.integers(len(self.choices)))]
        if self.kind == "int":
            if self.log:
                value = math.exp(rng.uniform(math.log(self.low), math.log(self.high + 1)))
                return min(int(value), int(self.high))
            return int(rng.integers(int(self.low), int(self.high) + 1))
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def clip(self, value: Any) -> Any:
        """Project a value into the valid range / choice set."""
        if self.kind == "cat":
            return next((c for c in self.choices if c == value), self.choices[0])
        if self.kind == "int":
            return int(min(max(int(round(value)), int(self.low)), int(self.high)))
        return float(min(max(float(value), self.low), self.high))


def _silence(func: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func()


def _kmeans(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    return KMeans(
        n_clusters=p["n_clusters"], init=p["init"], n_init=5, random_state=seed
    ).fit_predict(X)


def _minibatch(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    return MiniBatchKMeans(
        n_clusters=p["n_clusters"],
        init=p["init"],
        batch_size=p["batch_size"],
        n_init=3,
        random_state=seed,
    ).fit_predict(X)


def _gmm(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    return GaussianMixture(
        n_components=p["n_components"],
        covariance_type=p["covariance_type"],
        init_params=p["init_params"],
        reg_covar=1e-5,
        random_state=seed,
    ).fit_predict(X)


def _agglomerative(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    if X.shape[0] > MAX_AGGLOMERATIVE_SAMPLES:
        raise ValueError("Agglomerative clustering needs n^2 / 2 distances; dataset too large")
    return AgglomerativeClustering(n_clusters=p["n_clusters"], linkage=p["linkage"]).fit_predict(X)


def _birch(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    return Birch(
        n_clusters=p["n_clusters"], threshold=p["threshold"], branching_factor=p["branching_factor"]
    ).fit_predict(X)


def _spectral(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    n_neighbors = min(p["n_neighbors"], X.shape[0] - 1)
    return SpectralClustering(
        n_clusters=p["n_clusters"],
        affinity="nearest_neighbors",
        n_neighbors=n_neighbors,
        assign_labels=p["assign_labels"],
        random_state=seed,
    ).fit_predict(X)


def _dbscan(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    return DBSCAN(eps=p["eps"], min_samples=p["min_samples"]).fit_predict(X)


def _meanshift(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    bandwidth = estimate_bandwidth(
        X, quantile=p["quantile"], n_samples=min(X.shape[0], 500), random_state=seed
    )
    if not bandwidth or bandwidth <= 0:
        raise ValueError("Could not estimate a positive bandwidth")
    return MeanShift(bandwidth=bandwidth, bin_seeding=True, max_iter=100).fit_predict(X)


def _affinity(p: Config, X: np.ndarray, seed: int) -> np.ndarray:
    if X.shape[0] > MAX_AFFINITY_SAMPLES:
        raise ValueError("Affinity propagation needs an n x n matrix; dataset too large")
    similarity = -pairwise_distances(X, metric="sqeuclidean")
    preference = float(np.quantile(similarity, p["preference_quantile"]))
    model = AffinityPropagation(
        damping=p["damping"],
        preference=preference,
        affinity="precomputed",
        max_iter=200,
        convergence_iter=15,
        random_state=seed,
    )
    labels = model.fit_predict(similarity)
    if model.cluster_centers_indices_ is None or len(model.cluster_centers_indices_) == 0:
        raise ValueError("Affinity propagation did not converge")
    return labels


@dataclass(frozen=True)
class AlgorithmSpec:
    """Definition of one clustering algorithm and its hyperparameters."""

    name: str
    label: str
    params: tuple[Param, ...]
    runner: Callable[[Config, np.ndarray, int], np.ndarray] = field(repr=False)

    def run(self, params: Config, X: np.ndarray, seed: int = 0) -> np.ndarray:
        return _silence(lambda: np.asarray(self.runner(params, X, seed)))


def _algorithms(max_k: int) -> dict[str, AlgorithmSpec]:
    k = Param("n_clusters", "int", 2, max_k)
    specs = [
        AlgorithmSpec(
            "kmeans",
            "K-Means",
            (k, Param("init", "cat", choices=("k-means++", "random"))),
            _kmeans,
        ),
        AlgorithmSpec(
            "minibatch_kmeans",
            "MiniBatch K-Means",
            (
                k,
                Param("init", "cat", choices=("k-means++", "random")),
                Param("batch_size", "int", 32, 1024, log=True),
            ),
            _minibatch,
        ),
        AlgorithmSpec(
            "gmm",
            "Gaussian Mixture",
            (
                Param("n_components", "int", 2, max_k),
                Param("covariance_type", "cat", choices=("full", "tied", "diag", "spherical")),
                Param(
                    "init_params",
                    "cat",
                    choices=("kmeans", "k-means++", "random", "random_from_data"),
                ),
            ),
            _gmm,
        ),
        AlgorithmSpec(
            "agglomerative",
            "Agglomerative",
            (k, Param("linkage", "cat", choices=("ward", "complete", "average", "single"))),
            _agglomerative,
        ),
        AlgorithmSpec(
            "birch",
            "BIRCH",
            (
                k,
                Param("threshold", "float", 0.01, 2.0, log=True),
                Param("branching_factor", "int", 10, 100),
            ),
            _birch,
        ),
        AlgorithmSpec(
            "spectral",
            "Spectral",
            (
                k,
                Param("n_neighbors", "int", 3, 30),
                Param("assign_labels", "cat", choices=("kmeans", "discretize")),
            ),
            _spectral,
        ),
        AlgorithmSpec(
            "dbscan",
            "DBSCAN",
            (Param("eps", "float", 0.05, 3.0, log=True), Param("min_samples", "int", 2, 30)),
            _dbscan,
        ),
        AlgorithmSpec(
            "meanshift",
            "Mean Shift",
            (Param("quantile", "float", 0.05, 0.5),),
            _meanshift,
        ),
        AlgorithmSpec(
            "affinity_propagation",
            "Affinity Propagation",
            (
                Param("damping", "float", 0.5, 0.99),
                Param("preference_quantile", "float", 0.001, 0.5),
            ),
            _affinity,
        ),
    ]
    return {s.name: s for s in specs}


ALGORITHM_NAMES: tuple[str, ...] = tuple(_algorithms(2))


class SearchSpace:
    """Conditional search space over clustering algorithms and their hyperparameters."""

    def __init__(self, max_clusters: int = 20, algorithms: Sequence[str] | None = None) -> None:
        if max_clusters < 2:
            raise ValueError("max_clusters must be at least 2")
        all_specs = _algorithms(max_clusters)
        names = list(algorithms) if algorithms else list(all_specs)
        unknown = [n for n in names if n not in all_specs]
        if unknown:
            raise ValueError(f"Unknown algorithms {unknown}. Choose from {list(all_specs)}.")
        self.max_clusters = max_clusters
        self.algorithms: dict[str, AlgorithmSpec] = {n: all_specs[n] for n in names}

    # -- sampling ---------------------------------------------------------------------------
    def sample(self, rng: np.random.Generator) -> Config:
        name = list(self.algorithms)[int(rng.integers(len(self.algorithms)))]
        spec = self.algorithms[name]
        return {"algorithm": name, "params": {p.name: p.sample(rng) for p in spec.params}}

    def default(self, algorithm: str) -> Config:
        """A mid-range configuration for ``algorithm``."""
        spec = self.algorithms[algorithm]
        params: Config = {}
        for p in spec.params:
            if p.kind == "cat":
                params[p.name] = p.choices[0]
            elif p.log:
                params[p.name] = p.clip(math.sqrt(p.low * p.high))
            else:
                params[p.name] = p.clip((p.low + p.high) / 2)
        return {"algorithm": algorithm, "params": params}

    # -- validation -------------------------------------------------------------------------
    def contains_algorithm(self, config: Config) -> bool:
        return config.get("algorithm") in self.algorithms

    def clip(self, config: Config) -> Config | None:
        """Project a configuration into this space; ``None`` if its algorithm is excluded."""
        if not self.contains_algorithm(config):
            return None
        spec = self.algorithms[config["algorithm"]]
        params = config.get("params", {})
        clipped = {
            p.name: p.clip(params[p.name])
            if p.name in params
            else self.default(spec.name)["params"][p.name]
            for p in spec.params
        }
        return {"algorithm": spec.name, "params": clipped}

    # -- Optuna -----------------------------------------------------------------------------
    @staticmethod
    def flat_name(algorithm: str, param: str) -> str:
        return f"{algorithm}:{param}"

    def to_flat(self, config: Config) -> dict[str, Any]:
        flat: dict[str, Any] = {"algorithm": config["algorithm"]}
        for k, v in config["params"].items():
            flat[self.flat_name(config["algorithm"], k)] = v
        return flat

    def suggest(self, trial: Any) -> Config:
        """Define-by-run suggestion for an ``optuna.trial.Trial``."""
        name = trial.suggest_categorical("algorithm", list(self.algorithms))
        params: Config = {}
        for p in self.algorithms[name].params:
            key = self.flat_name(name, p.name)
            if p.kind == "cat":
                params[p.name] = trial.suggest_categorical(key, list(p.choices))
            elif p.kind == "int":
                params[p.name] = trial.suggest_int(key, int(p.low), int(p.high), log=p.log)
            else:
                params[p.name] = trial.suggest_float(key, p.low, p.high, log=p.log)
        return {"algorithm": name, "params": params}

    # -- ConfigSpace / SMAC -----------------------------------------------------------------
    def to_configspace(self) -> Any:
        """Build a ``ConfigSpace.ConfigurationSpace`` with conditional hyperparameters."""
        from ConfigSpace import (
            CategoricalHyperparameter,
            ConfigurationSpace,
            EqualsCondition,
            Float,
            Integer,
        )

        cs = ConfigurationSpace(seed=0)
        algo = CategoricalHyperparameter("algorithm", list(self.algorithms))
        cs.add(algo)
        for spec in self.algorithms.values():
            for p in spec.params:
                key = self.flat_name(spec.name, p.name)
                if p.kind == "cat":
                    hp = CategoricalHyperparameter(key, list(p.choices))
                elif p.kind == "int":
                    hp = Integer(key, (int(p.low), int(p.high)), log=p.log)
                else:
                    hp = Float(key, (p.low, p.high), log=p.log)
                cs.add(hp)
                cs.add(EqualsCondition(hp, algo, spec.name))
        return cs

    def from_flat(self, flat: dict[str, Any]) -> Config:
        """Inverse of :meth:`to_flat` (ignores inactive keys)."""
        name = str(flat["algorithm"])
        spec = self.algorithms[name]
        params = {p.name: p.clip(flat[self.flat_name(name, p.name)]) for p in spec.params}
        return {"algorithm": name, "params": params}


def config_key(config: Config) -> str:
    """Stable hashable key for caching configurations."""
    items = sorted(
        (k, round(v, 10) if isinstance(v, float) else v) for k, v in config["params"].items()
    )
    return f"{config['algorithm']}|{items}"


def run_config(config: Config, X: np.ndarray, space: SearchSpace, seed: int = 0) -> np.ndarray:
    """Fit the configured algorithm and return integer labels (``-1`` = noise)."""
    spec = space.algorithms[config["algorithm"]]
    return spec.run(config["params"], X, seed)


def timed_run(
    config: Config, X: np.ndarray, space: SearchSpace, seed: int = 0
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    labels = run_config(config, X, space, seed)
    return labels, time.perf_counter() - start
