"""Unified access to internal and external cluster validity indices."""

from __future__ import annotations

import numpy as np

from ml2dac.cvis.external import EXTERNAL_CVIS
from ml2dac.cvis.internal import (
    CVI_DIRECTION,
    INTERNAL_CVIS,
    MAX_PAIRWISE_SAMPLES,
    pairwise_sample_limit,
)


class CVIHandler:
    """Compute CVIs with a uniform "higher is better" convention.

    ``score`` multiplies the raw value of "lower is better" indices (Davies-Bouldin, COP) by
    ``-1`` so that an optimizer can always maximise.

    ``max_pairwise_samples`` is the subsample size for Dunn, COP and DBCV on large datasets
    (``None``: always use all points, e.g. in the learning phase).
    """

    def __init__(self, max_pairwise_samples: int | None = MAX_PAIRWISE_SAMPLES) -> None:
        self.max_pairwise_samples = max_pairwise_samples

    internal_names: tuple[str, ...] = tuple(INTERNAL_CVIS)
    external_names: tuple[str, ...] = tuple(EXTERNAL_CVIS)

    def raw(self, name: str, X: np.ndarray, labels: np.ndarray) -> float:
        """Raw (unsigned) value of an internal CVI."""
        if name not in INTERNAL_CVIS:
            raise ValueError(f"Unknown internal CVI '{name}'. Choose from {self.internal_names}.")
        with pairwise_sample_limit(self.max_pairwise_samples):
            return INTERNAL_CVIS[name](X, labels)

    def score(self, name: str, X: np.ndarray, labels: np.ndarray) -> float:
        """Direction-normalised internal CVI (larger is always better); ``nan`` if invalid."""
        raw = self.raw(name, X, labels)
        return CVI_DIRECTION[name] * raw

    def all_scores(
        self, X: np.ndarray, labels: np.ndarray, names: list[str] | None = None
    ) -> dict[str, float]:
        """Direction-normalised scores for several internal CVIs."""
        return {n: self.score(n, X, labels) for n in (names or self.internal_names)}

    def external(self, name: str, labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
        """Value of an external CVI against ground truth."""
        if name not in EXTERNAL_CVIS:
            raise ValueError(f"Unknown external CVI '{name}'. Choose from {self.external_names}.")
        return EXTERNAL_CVIS[name](labels_true, labels_pred)

    def all_external(self, labels_true: np.ndarray, labels_pred: np.ndarray) -> dict[str, float]:
        """All external CVIs."""
        return {n: self.external(n, labels_true, labels_pred) for n in self.external_names}
