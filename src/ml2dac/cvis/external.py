"""External (ground-truth based) cluster validity indices. All are maximised."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn import metrics


def _wrap(
    func: Callable[[np.ndarray, np.ndarray], float],
) -> Callable[[np.ndarray, np.ndarray], float]:
    def wrapper(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
        labels_true = np.asarray(labels_true)
        labels_pred = np.asarray(labels_pred)
        if labels_true.shape != labels_pred.shape or labels_true.size == 0:
            return float("nan")
        value = float(func(labels_true, labels_pred))
        return value if np.isfinite(value) else float("nan")

    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


@_wrap
def ari(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Adjusted Rand index."""
    return metrics.adjusted_rand_score(labels_true, labels_pred)


@_wrap
def ami(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Adjusted mutual information."""
    return metrics.adjusted_mutual_info_score(labels_true, labels_pred)


@_wrap
def homogeneity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Homogeneity score."""
    return metrics.homogeneity_score(labels_true, labels_pred)


@_wrap
def completeness(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Completeness score."""
    return metrics.completeness_score(labels_true, labels_pred)


@_wrap
def v_measure(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """V-measure."""
    return metrics.v_measure_score(labels_true, labels_pred)


@_wrap
def fowlkes_mallows(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Fowlkes-Mallows index."""
    return metrics.fowlkes_mallows_score(labels_true, labels_pred)


EXTERNAL_CVIS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "ari": ari,
    "ami": ami,
    "homogeneity": homogeneity,
    "completeness": completeness,
    "v_measure": v_measure,
    "fowlkes_mallows": fowlkes_mallows,
}
