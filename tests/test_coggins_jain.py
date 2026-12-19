"""Coggins-Jain index as in the SIGMOD '23 implementation (branch ``paper``)."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances

from ml2dac.cvis import CVIHandler
from ml2dac.cvis.internal import coggins_jain


def _paper_coggins_jain(X, labels):
    """Verbatim logic of src/ClusterValidityIndices/CogginsJain.py on the paper branch."""
    ks = np.unique(labels)
    intra = np.zeros(len(ks))
    centroids = np.zeros((len(ks), X.shape[1]))
    for i, k in enumerate(ks):
        cluster = X[labels == k]
        centroids[i] = cluster.mean(axis=0)
        intra[i] = np.average(pairwise_distances(cluster, [centroids[i]]))
    d = pairwise_distances(centroids)
    d[d == 0] = np.inf
    return np.min(d.min(axis=1) / intra)


def test_matches_paper_implementation():
    for seed in range(5):
        X, y = make_blobs(300, n_features=4, centers=5, random_state=seed)
        labels = np.random.default_rng(seed).permutation(y)  # also a poor labeling
        for lab in (y, labels):
            assert coggins_jain(X, lab) == np.float64(
                _paper_coggins_jain(X, lab)
            ).item() or np.isclose(coggins_jain(X, lab), _paper_coggins_jain(X, lab))


def test_higher_is_better():
    X, y = make_blobs(300, n_features=3, centers=4, cluster_std=0.5, random_state=0)
    shuffled = np.random.default_rng(0).permutation(y)
    handler = CVIHandler()
    assert handler.score("coggins_jain", X, y) > handler.score("coggins_jain", X, shuffled)


def test_single_cluster_is_not_scored():
    X, _ = make_blobs(50, n_features=2, centers=1, random_state=0)
    assert not np.isfinite(CVIHandler().score("coggins_jain", X, np.zeros(50, dtype=int)))
