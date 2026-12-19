"""CVI ranking and alternative runs: compare the predicted CVI with other CVIs, without labels.

The CVI classifier's probabilities give a ranking. Running ML2DAC once more with the next CVIs
of that ranking (in parallel) shows whether the choice of CVI matters for this dataset:

- *agreement*: ARI between the clusterings of the different CVIs (no ground truth needed);
- *cross ranks*: how every CVI ranks the clusterings of all CVIs (1 = best by that CVI), with
  the same noise weighting as the search;
- optionally, given known labels, the ARI against the ground truth.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from ml2dac.clustering_cs.evaluation import search_score
from ml2dac.cvis import CVIHandler
from ml2dac.meta_learning.application_phase import ML2DAC, ML2DACResult, NoValidClusteringError
from ml2dac.meta_learning.explain import explain_meta_learning
from ml2dac.meta_learning.mkr import MetaKnowledgeRepository

#: Two CVIs whose probabilities differ by less than this count as a near tie.
NEAR_TIE = 0.05


@dataclass
class CVIRanking:
    """CVIs sorted by the probability of the CVI classifier (highest first)."""

    entries: list[tuple[str, float]]
    out_of_distribution: bool

    @property
    def top(self) -> str:
        return self.entries[0][0]

    @property
    def near_tie(self) -> bool:
        return len(self.entries) > 1 and self.entries[0][1] - self.entries[1][1] < NEAR_TIE

    def next_after(self, used: str, k: int = 2) -> list[str]:
        """The ``k`` highest-ranked CVIs other than ``used``."""
        return [cvi for cvi, _ in self.entries if cvi != used][:k]


def rank_cvis(X: np.ndarray, mkr: MetaKnowledgeRepository) -> CVIRanking:
    view = explain_meta_learning(X, mkr)
    entries = sorted(view.cvi_probabilities.items(), key=lambda t: (-t[1], t[0]))
    return CVIRanking([(c, float(p)) for c, p in entries], view.out_of_distribution)


@dataclass
class Alternative:
    cvi: str
    result: ML2DACResult | None = field(repr=False)
    seconds: float = 0.0

    @property
    def labels(self) -> np.ndarray | None:
        return None if self.result is None else self.result.labels

    @property
    def algorithm(self) -> str | None:
        return None if self.result is None else self.result.best_config["algorithm"]

    @property
    def n_clusters(self) -> int:
        labels = self.labels
        return 0 if labels is None else int(len(np.unique(labels[labels != -1])))


@dataclass
class AlternativesReport:
    alternatives: list[Alternative]
    agreement: pd.DataFrame  # ARI between the clusterings (symmetric, NaN if missing)
    cross_ranks: pd.DataFrame  # rows: clustering of CVI r, columns: rank by CVI c (1 = best)
    ari_truth: dict[str, float] | None


def _fit_one(
    X: np.ndarray, mkr: MetaKnowledgeRepository, cvi: str, seed: int, optimizer: str, fit_kwargs
) -> Alternative:
    start = time.perf_counter()
    model = ML2DAC(mkr, optimizer=optimizer, seed=seed, normalize=False)
    try:
        result = model.fit(X, cvi=cvi, **fit_kwargs)
    except NoValidClusteringError:
        result = None
    return Alternative(cvi, result, time.perf_counter() - start)


def run_alternatives(
    X: np.ndarray,
    mkr: MetaKnowledgeRepository,
    cvis: list[str],
    seed: int = 0,
    optimizer: str = "optuna",
    existing: dict[str, ML2DACResult] | None = None,
    y: np.ndarray | None = None,
    n_jobs: int | None = None,
    **fit_kwargs,
) -> AlternativesReport:
    """Run ML2DAC once per CVI in ``cvis`` (in parallel) and compare all clusterings.

    ``existing`` holds results that are already available (e.g. the main run) and are not
    recomputed. All runs use the same seed and settings; the data must already be preprocessed.
    """
    existing = dict(existing or {})
    todo = [c for c in dict.fromkeys(cvis) if c not in existing]
    n_jobs = n_jobs or max(1, min(len(todo), os.cpu_count() or 1))
    computed = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_one)(X, mkr, cvi, seed, optimizer, fit_kwargs) for cvi in todo
    ) if todo else []  # fmt: skip
    alternatives = [Alternative(c, r) for c, r in existing.items()] + list(computed)
    names = [a.cvi for a in alternatives]

    agreement = pd.DataFrame(np.nan, index=names, columns=names)
    for a in alternatives:
        for b in alternatives:
            if a.labels is not None and b.labels is not None:
                agreement.loc[a.cvi, b.cvi] = adjusted_rand_score(a.labels, b.labels)

    handler = CVIHandler()
    scores = pd.DataFrame(np.nan, index=names, columns=names)
    for a in alternatives:
        if a.labels is None or len(np.unique(a.labels[a.labels != -1])) < 2:
            continue
        Xn = a.result.X_normalized
        for c in names:
            scores.loc[a.cvi, c] = search_score(handler, c, Xn, a.labels)
    cross_ranks = scores.rank(ascending=False, method="min")

    ari_truth = None
    if y is not None:
        y = np.asarray(y)
        ari_truth = {
            a.cvi: float(adjusted_rand_score(y, a.labels))
            for a in alternatives
            if a.labels is not None
        }
    return AlternativesReport(alternatives, agreement, cross_ranks, ari_truth)
