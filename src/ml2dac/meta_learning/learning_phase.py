"""Offline learning phase: build a Meta-Knowledge Repository from labeled meta-datasets.

For each meta-dataset, a pool of random configurations from the search space is evaluated
with *all* internal CVIs and with the ground-truth ARI. The CVI whose scores correlate best
(Spearman) with ARI is the dataset's "best CVI"; for every CVI the top configurations
become warmstart candidates.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from ml2dac.clustering_cs.config_space import SearchSpace, run_config
from ml2dac.cvis import CVIHandler
from ml2dac.cvis.external import ari
from ml2dac.meta_learning.meta_feature_extractor import MetaFeatureExtractor
from ml2dac.meta_learning.mkr import MetaDatasetRecord, MetaKnowledgeRepository
from ml2dac.utils import normalize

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

    def learn_dataset(
        self, name: str, X: np.ndarray, y: np.ndarray, seed: int
    ) -> MetaDatasetRecord:
        extractor = self.extractor or MetaFeatureExtractor()
        handler = CVIHandler(max_pairwise_samples=self.cvi_max_samples)
        cvis = list(self.cvis or handler.internal_names)
        Xn = normalize(X)
        space = SearchSpace(default_max_clusters(len(Xn), self.max_clusters), self.algorithms)
        rng = np.random.default_rng(seed)

        configs, scores, aris = [], {c: [] for c in cvis}, []
        for _ in range(self.n_configs):
            config = space.sample(rng)
            try:
                labels = run_config(config, Xn, space, seed)
            except Exception:  # noqa: BLE001 - failed estimators are simply skipped
                continue
            if labels.shape[0] != len(Xn) or np.mean(labels == -1) > 0.5:
                continue
            row = {c: handler.score(c, Xn, labels) for c in cvis}
            if not any(np.isfinite(v) for v in row.values()):
                continue
            configs.append(config)
            for c in cvis:
                scores[c].append(row[c])
            aris.append(ari(y, labels))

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
