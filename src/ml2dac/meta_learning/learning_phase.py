"""Offline learning phase: build a Meta-Knowledge Repository from labeled meta-datasets.

For each meta-dataset, a pool of configurations is evaluated with *all* internal CVIs and
with the ground-truth ARI. The CVI whose scores correlate best (Spearman) with ARI is the
dataset's "best CVI". Two settings choose the pool and the warmstarts:

- ``strategy="random"`` (default): ``n_configs`` random configurations;
  ``strategy="optimize"``: an optimizer maximises ARI for ``n_configs`` trials, as in the
  SIGMOD '23 paper (which used SMAC with 100 loops; here Optuna TPE by default).
- ``warmstarts_by="cvi"`` (default): per CVI, its top configurations;
  ``warmstarts_by="ari"``: the top configurations by ARI for every CVI, as in the paper.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from ml2dac.clustering_cs.config_space import Config, SearchSpace, config_key, run_config
from ml2dac.clustering_cs.evaluation import FAILURE_SCORE, Evaluation
from ml2dac.cvis import CVIHandler
from ml2dac.cvis.external import ari
from ml2dac.meta_learning.meta_feature_extractor import MetaFeatureExtractor
from ml2dac.meta_learning.mkr import MetaDatasetRecord, MetaKnowledgeRepository
from ml2dac.optimizers import make_optimizer
from ml2dac.utils import normalize

STRATEGIES = ("random", "optimize")
WARMSTARTS_BY = ("cvi", "ari")

MetaDataset = tuple[str, np.ndarray, np.ndarray]  # (name, X, ground-truth labels)


def default_max_clusters(n_samples: int, cap: int = 20) -> int:
    """Upper bound of the cluster-count search range for a dataset of ``n_samples``."""
    return int(min(cap, max(2, n_samples // 10)))


@dataclass
class LearningPhase:
    """Build an MKR from meta-datasets.

    Parameters
    ----------
    n_configs:
        Random configurations evaluated per meta-dataset.
    top_k:
        Number of warmstart configurations stored per (dataset, CVI).
    max_clusters:
        Cap of the cluster-count range sampled per meta-dataset (also limited to n/10).
    cvi_max_samples:
        Subsample size for Dunn, COP and DBCV; ``None`` (default) uses all points, as in the
        paper. Set a number to bound memory on very large meta-datasets.
    strategy:
        ``"random"`` samples ``n_configs`` configurations; ``"optimize"`` lets ``optimizer``
        maximise ARI for ``n_configs`` trials (paper setting).
    warmstarts_by:
        ``"cvi"`` stores the top configurations per CVI; ``"ari"`` the top configurations by
        ARI for every CVI (paper setting).
    """

    extractor: MetaFeatureExtractor | None = None
    cvis: Sequence[str] | None = None
    algorithms: Sequence[str] | None = None
    n_configs: int = 40
    top_k: int = 3
    seed: int = 0
    n_jobs: int = 1
    max_clusters: int = 20
    cvi_max_samples: int | None = None
    strategy: str = "random"
    optimizer: str = "optuna"
    warmstarts_by: str = "cvi"

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if self.warmstarts_by not in WARMSTARTS_BY:
            raise ValueError(f"warmstarts_by must be one of {WARMSTARTS_BY}")

    def learn_dataset(
        self, name: str, X: np.ndarray, y: np.ndarray, seed: int
    ) -> MetaDatasetRecord:
        extractor = self.extractor or MetaFeatureExtractor()
        handler = CVIHandler(max_pairwise_samples=self.cvi_max_samples)
        cvis = list(self.cvis or handler.internal_names)
        Xn = normalize(X)
        space = SearchSpace(default_max_clusters(len(Xn), self.max_clusters), self.algorithms)
        pool = _ConfigPool(
            Xn, np.asarray(y), space, seed, handler, cvis, cache=self.strategy == "optimize"
        )
        if self.strategy == "random":
            rng = np.random.default_rng(seed)
            for _ in range(self.n_configs):
                pool(space.sample(rng))
        else:
            make_optimizer(self.optimizer, space, seed).optimize(pool, n_trials=self.n_configs)
        configs, aris = pool.configs, pool.aris
        scores = {c: [row[c] for row in pool.rows] for c in cvis}

        if len(configs) < 3:
            raise RuntimeError(f"Meta-dataset '{name}': fewer than 3 valid configurations")
        aris_arr = np.asarray(aris, dtype=float)
        correlation: dict[str, float] = {}
        warmstarts: dict[str, list] = {}
        for c in cvis:
            s = np.asarray(scores[c], dtype=float)
            ok = np.isfinite(s)
            corr = float("nan")
            if ok.sum() >= 3 and np.ptp(s[ok]) > 0 and np.ptp(aris_arr[ok]) > 0:
                corr = float(spearmanr(s[ok], aris_arr[ok]).statistic)
            correlation[c] = corr
            order = np.argsort(np.where(ok, -s, np.inf))
            warmstarts[c] = [configs[i] for i in order[: self.top_k] if ok[i]]
        if self.warmstarts_by == "ari":
            top = _top_by_ari(configs, aris_arr, self.top_k)
            warmstarts = {c: list(top) for c in cvis}
        finite = {c: v for c, v in correlation.items() if np.isfinite(v)}
        best = max(finite, key=finite.get) if finite else cvis[0]
        return MetaDatasetRecord(
            name=name,
            meta_features=[float(v) for v in extractor.extract_vector(Xn)],
            best_cvi=best,
            warmstarts=warmstarts,
            cvi_ari_correlation={
                k: (None if not np.isfinite(v) else v) for k, v in correlation.items()
            },
        )

    def build(
        self, datasets: Iterable[MetaDataset], indices: Sequence[int] | None = None
    ) -> MetaKnowledgeRepository:
        """Learn all ``datasets``. Dataset ``i`` uses seed ``seed + indices[i]``.

        ``indices`` (default ``0..n-1``) are the positions in the full list of meta-datasets,
        so that a shard built on its own gives the same records as a full build.
        """
        extractor = self.extractor or MetaFeatureExtractor()
        items = list(datasets)
        indices = list(range(len(items))) if indices is None else list(indices)
        if len(indices) != len(items):
            raise ValueError("indices must have one entry per dataset")
        records = Parallel(n_jobs=self.n_jobs)(
            delayed(self.learn_dataset)(name, X, y, self.seed + i)
            for i, (name, X, y) in zip(indices, items, strict=True)
        )
        return MetaKnowledgeRepository(
            extractor.feature_names, list(records), extractor.get_params(), seed=self.seed
        )


class _ConfigPool:
    """Evaluates configurations with ARI (the optimizer's objective) and all internal CVIs.

    Usable as an optimizer evaluator. Valid configurations (no failure, at most 50% noise,
    at least one finite CVI) are recorded in evaluation order; with ``cache`` each
    configuration is evaluated and recorded only once.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        space: SearchSpace,
        seed: int,
        handler: CVIHandler,
        cvis: list[str],
        cache: bool = True,
    ) -> None:
        self.X, self.y, self.space, self.seed = X, y, space, seed
        self.cache = cache
        self.handler, self.cvis = handler, cvis
        self.configs: list[Config] = []
        self.rows: list[dict[str, float]] = []
        self.aris: list[float] = []
        self._cache: dict[str, Evaluation] = {}

    def __call__(self, config: Config) -> Evaluation:
        key = config_key(config)
        if self.cache and key in self._cache:
            return self._cache[key]
        start = time.perf_counter()
        labels = np.full(len(self.X), -1)
        evaluation = None
        try:
            labels = run_config(config, self.X, self.space, self.seed)
        except Exception:  # noqa: BLE001 - failed estimators are simply skipped
            evaluation = self._failure(config, labels, start)
        if evaluation is None and (labels.shape[0] != len(self.X) or np.mean(labels == -1) > 0.5):
            evaluation = self._failure(config, labels, start)
        if evaluation is None:
            row = {c: self.handler.score(c, self.X, labels) for c in self.cvis}
            if not any(np.isfinite(v) for v in row.values()):
                evaluation = self._failure(config, labels, start)
            else:
                value = float(ari(self.y, labels))
                self.configs.append(config)
                self.rows.append(row)
                self.aris.append(value)
                n_clusters = int(len(np.unique(labels[labels != -1])))
                evaluation = Evaluation(
                    config, value, True, time.perf_counter() - start, n_clusters, labels
                )
        self._cache[key] = evaluation
        return evaluation

    @staticmethod
    def _failure(config: Config, labels: np.ndarray, start: float) -> Evaluation:
        return Evaluation(config, FAILURE_SCORE, False, time.perf_counter() - start, 0, labels)


def _top_by_ari(configs: list[Config], aris: np.ndarray, k: int) -> list[Config]:
    """Best ``k`` configurations by ARI, without repeating an (algorithm, ARI) pair (as in
    the paper, which dropped configurations that only differ in irrelevant parameters)."""
    top: list[Config] = []
    seen: set[tuple[str, float]] = set()
    for i in np.argsort(-aris, kind="stable"):
        key = (configs[i]["algorithm"], round(float(aris[i]), 10))
        if key in seen:
            continue
        seen.add(key)
        top.append(configs[i])
        if len(top) == k:
            break
    return top
