"""Subsampling of pairwise CVIs and memory guards."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs

import ml2dac.clustering_cs.config_space as config_space
import ml2dac.cvis.internal as internal
from ml2dac.clustering_cs.config_space import SearchSpace, run_config
from ml2dac.cvis import CVIHandler


@pytest.fixture(scope="module")
def clustering():
    X, y = make_blobs(400, n_features=3, centers=4, cluster_std=2.5, random_state=0)
    labels = (y + (np.arange(400) % 7 == 0)) % 4  # some mixed points
    return X, labels


@pytest.mark.parametrize("cvi", ["dunn", "cop", "dbcv"])
def test_handler_limit_controls_subsample(clustering, cvi):
    X, labels = clustering
    full = CVIHandler(max_pairwise_samples=None).raw(cvi, X, labels)
    if np.isnan(full):
        pytest.skip(f"{cvi} not available")
    assert full == pytest.approx(CVIHandler(max_pairwise_samples=10_000).raw(cvi, X, labels))
    assert full != pytest.approx(CVIHandler(max_pairwise_samples=60).raw(cvi, X, labels))


def test_limit_is_restored(clustering, monkeypatch):
    X, labels = clustering
    monkeypatch.setattr(internal, "MAX_PAIRWISE_SAMPLES", 60)
    default = internal.dunn(X, labels)
    CVIHandler(max_pairwise_samples=None).raw("dunn", X, labels)
    assert internal.dunn(X, labels) == default
    with internal.pairwise_sample_limit(None):
        assert internal.dunn(X, labels) != default


def test_default_handler_keeps_ui_limit(clustering, monkeypatch):
    X, labels = clustering
    monkeypatch.setattr(internal, "MAX_PAIRWISE_SAMPLES", 60)
    assert CVIHandler(max_pairwise_samples=60).raw("cop", X, labels) == internal.cop(X, labels)


def test_memory_error_gives_nan(clustering, monkeypatch):
    X, labels = clustering

    def boom(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(internal, "pairwise_distances", boom)
    assert np.isnan(internal.dunn(X, labels))


def test_agglomerative_guard(monkeypatch):
    monkeypatch.setattr(config_space, "MAX_AGGLOMERATIVE_SAMPLES", 50)
    X = np.random.default_rng(0).normal(size=(80, 2))
    config = {"algorithm": "agglomerative", "params": {"n_clusters": 3, "linkage": "ward"}}
    with pytest.raises(ValueError, match="too large"):
        run_config(config, X, SearchSpace(10), 0)
    assert len(run_config(config, X[:40], SearchSpace(10), 0)) == 40
