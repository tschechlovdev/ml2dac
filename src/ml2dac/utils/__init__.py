"""Shared helpers."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler


def normalize(X: np.ndarray) -> np.ndarray:
    """Standardise features to zero mean / unit variance (constant columns become 0).

    Values so large that scaling overflows yield non-finite output (callers must check)
    instead of a flood of numpy ``RuntimeWarning``s.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return StandardScaler().fit_transform(np.asarray(X, dtype=float))
