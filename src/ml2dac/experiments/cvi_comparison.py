"""Which CVI would have been best? Run ML2DAC once per CVI on the same data.

Only meaningful with ground truth: the CVI scores of different CVIs are not comparable, so the
comparison uses ARI against known labels. Useful to show when the predicted CVI does not fit
the data (e.g. after preprocessing that the meta-features do not see).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.meta_learning import (
    ML2DAC,
    MetaKnowledgeRepository,
    NoValidClusteringError,
    explain_meta_learning,
)


@dataclass
class CVIOutcome:
    cvi: str
    predicted: bool
    algorithm: str | None
    n_clusters: int
    ari: float | None
    labels: np.ndarray | None = field(default=None, repr=False)


def compare_cvis(
    X: np.ndarray,
    y: np.ndarray,
    mkr: MetaKnowledgeRepository,
    cvis: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    seed: int = 0,
    optimizer: str = "optuna",
    normalize: bool = False,
    **fit_kwargs,
) -> list[CVIOutcome]:
    """One ML2DAC run per CVI (same seed, trials, warmstart setting); sorted by ARI."""
    y = np.asarray(y)
    if len(y) != len(X):
        raise ValueError("Need one ground-truth label per row")
    cvis = list(cvis or INTERNAL_CVIS)
    predicted = explain_meta_learning(X, mkr).cvi
    outcomes: list[CVIOutcome] = []
    for i, cvi in enumerate(cvis, start=1):
        model = ML2DAC(mkr, optimizer=optimizer, seed=seed, normalize=normalize)
        try:
            result = model.fit(X, cvi=cvi, **fit_kwargs)
        except NoValidClusteringError:
            outcomes.append(CVIOutcome(cvi, cvi == predicted, None, 0, None))
        else:
            labels = result.labels
            outcomes.append(
                CVIOutcome(
                    cvi=cvi,
                    predicted=cvi == predicted,
                    algorithm=result.best_config["algorithm"],
                    n_clusters=int(len(np.unique(labels[labels != -1]))),
                    ari=float(adjusted_rand_score(y, labels)),
                    labels=labels,
                )
            )
        if progress is not None:
            progress(i, len(cvis))
    return sorted(outcomes, key=lambda o: -1.0 if o.ari is None else o.ari, reverse=True)
