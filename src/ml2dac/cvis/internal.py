"""Internal (label-free) cluster validity indices.

Every function takes a feature matrix ``X`` and integer ``labels`` and returns a float.
Noise points (label ``-1``) are removed first via :func:`prepare_clustering`.
Functions return ``nan`` when the clustering is degenerate (fewer than two clusters,
as many clusters as samples, non-finite values, or a numerical failure) instead of raising.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from sklearn import metrics
from sklearn.metrics import pairwise_distances

NOISE_LABEL = -1
#: Indices that need an ``n x n`` distance matrix (Dunn, COP, DBCV) are evaluated on a fixed
#: random subsample above this size to keep memory (``8 n^2`` bytes) bounded. This protects
#: the UI and the application phase against large uploads; the learning phase can lift it
#: with :func:`pairwise_sample_limit`.
MAX_PAIRWISE_SAMPLES = 5000
#: Silhouette is computed on a random subsample above this size (runtime is quadratic).
MAX_SILHOUETTE_SAMPLES = 10000

_DEFAULT = object()
_pairwise_limit: ContextVar[object] = ContextVar("pairwise_limit", default=_DEFAULT)


@contextmanager
def pairwise_sample_limit(limit: int | None) -> Iterator[None]:
    """Temporarily set the subsample size of pairwise CVIs (``None``: use all points)."""
    token = _pairwise_limit.set(limit)
    try:
        yield
    finally:
        _pairwise_limit.reset(token)


def _subsample(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic random subsample of at most ``MAX_PAIRWISE_SAMPLES`` points."""
    limit = _pairwise_limit.get()
    limit = MAX_PAIRWISE_SAMPLES if limit is _DEFAULT else limit
    if limit is None or X.shape[0] <= limit:
        return X, labels
    idx = np.random.default_rng(0).choice(X.shape[0], limit, replace=False)
    _, labels = np.unique(labels[idx], return_inverse=True)
    return X[idx], labels


def prepare_clustering(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Drop noise points and validate a clustering.

    Returns ``(X, labels)`` with consecutive labels ``0..k-1`` or ``None`` if the
    clustering is degenerate (``k < 2``, ``k >= n`` or non-finite data).
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2 or X.shape[0] != labels.shape[0]:
        return None
    mask = labels != NOISE_LABEL
    X, labels = X[mask], labels[mask]
    if X.shape[0] == 0 or not np.all(np.isfinite(X)):
        return None
    _, labels = np.unique(labels, return_inverse=True)
    k = int(labels.max()) + 1
    if k < 2 or k >= X.shape[0]:
        return None
    return X, labels


def _safe(
    func: Callable[[np.ndarray, np.ndarray], float],
) -> Callable[[np.ndarray, np.ndarray], float]:
    def wrapper(X: np.ndarray, labels: np.ndarray) -> float:
        prepared = prepare_clustering(X, labels)
        if prepared is None:
            return float("nan")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = float(func(*prepared))
        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
            ZeroDivisionError,
            MemoryError,
        ):
            return float("nan")
        return value if np.isfinite(value) else float("nan")

    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


@_safe
def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette coefficient in [-1, 1]; higher is better."""
    sample_size = MAX_SILHOUETTE_SAMPLES if X.shape[0] > MAX_SILHOUETTE_SAMPLES else None
    return metrics.silhouette_score(X, labels, sample_size=sample_size, random_state=0)


@_safe
def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Davies-Bouldin index in [0, inf); lower is better."""
    return metrics.davies_bouldin_score(X, labels)


@_safe
def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Calinski-Harabasz (variance ratio) index; higher is better."""
    return metrics.calinski_harabasz_score(X, labels)


@_safe
def dunn(X: np.ndarray, labels: np.ndarray) -> float:
    """Dunn index: min inter-cluster distance / max cluster diameter; higher is better."""
    X, labels = _subsample(X, labels)
    D = pairwise_distances(X)
    same = labels[:, None] == labels[None, :]
    max_diameter = D[same].max()
    min_separation = D[~same].min()
    if max_diameter <= 0:
        return float("nan")
    return min_separation / max_diameter


@_safe
def cop(X: np.ndarray, labels: np.ndarray) -> float:
    """COP index (Gurrutxaga et al., 2010); lower is better."""
    X, labels = _subsample(X, labels)
    D = pairwise_distances(X)
    n = X.shape[0]
    total = 0.0
    for k in np.unique(labels):
        members = labels == k
        n_k = int(members.sum())
        centroid = X[members].mean(axis=0)
        compactness = np.linalg.norm(X[members] - centroid, axis=1).mean()
        # distance from the cluster to its nearest foreign point, measured by the
        # farthest in-cluster point for each foreign point (Gurrutxaga et al.)
        separation = D[np.ix_(~members, members)].max(axis=1).min()
        if separation <= 0:
            return float("nan")
        total += n_k * compactness / separation
    return total / n


@_safe
def coggins_jain(X: np.ndarray, labels: np.ndarray) -> float:
    """Coggins-Jain index as in the SIGMOD '23 implementation; higher is better.

    For each cluster, the distance from its centroid to the nearest other centroid
    (separation) is divided by the mean distance of its points to its centroid (compactness).
    The index is the minimum of this ratio over all clusters.
    """
    ks = np.unique(labels)
    centroids = np.array([X[labels == k].mean(axis=0) for k in ks])
    compactness = np.array(
        [
            np.linalg.norm(X[labels == k] - c, axis=1).mean()
            for k, c in zip(ks, centroids, strict=True)
        ]
    )
    dist = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    dist[dist == 0] = np.inf  # the centroid itself (as in the paper's implementation)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = dist.min(axis=1) / compactness
    return float(np.min(ratio))


def dbcv(X: np.ndarray, labels: np.ndarray) -> float:
    """Density-Based Clustering Validation in [-1, 1]; higher is better.

    Noise points are passed through to ``hdbscan.validity.validity_index``.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    non_noise = labels != NOISE_LABEL
    if prepare_clustering(X, labels) is None:
        return float("nan")
    try:
        from hdbscan.validity import validity_index

        X_eval, labels_eval = _subsample(X[non_noise], labels[non_noise])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = float(validity_index(X_eval, labels_eval))
    except (ImportError, ValueError, FloatingPointError, np.linalg.LinAlgError, MemoryError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


INTERNAL_CVIS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "silhouette": silhouette,
    "davies_bouldin": davies_bouldin,
    "calinski_harabasz": calinski_harabasz,
    "dunn": dunn,
    "dbcv": dbcv,
    "cop": cop,
    "coggins_jain": coggins_jain,
}

#: ``+1`` if a larger raw value is better, ``-1`` if a smaller raw value is better.
CVI_DIRECTION: dict[str, int] = {
    "silhouette": 1,
    "davies_bouldin": -1,
    "calinski_harabasz": 1,
    "dunn": 1,
    "dbcv": 1,
    "cop": -1,
    "coggins_jain": 1,
}
