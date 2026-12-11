"""Internal and external cluster validity indices."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from ml2dac.cvis import CVI_DIRECTION, EXTERNAL_CVIS, INTERNAL_CVIS, CVIHandler
from ml2dac.cvis.internal import prepare_clustering

INTERNAL_NAMES = list(INTERNAL_CVIS)


@pytest.fixture(scope="module")
def good_and_bad() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.5, random_state=3)
    bad = np.random.default_rng(0).integers(0, 3, size=len(y))
    return X, y, bad


def test_direction_covers_all_internal_cvis() -> None:
    assert set(CVI_DIRECTION) == set(INTERNAL_CVIS)
    assert set(CVI_DIRECTION.values()) <= {-1, 1}


@pytest.mark.parametrize("name", INTERNAL_NAMES)
def test_internal_cvi_prefers_true_clustering(name, good_and_bad) -> None:
    X, y, bad = good_and_bad
    handler = CVIHandler()
    good_score = handler.score(name, X, y)
    bad_score = handler.score(name, X, bad)
    assert np.isfinite(good_score)
    assert good_score > bad_score


@pytest.mark.parametrize("name", INTERNAL_NAMES)
def test_internal_cvi_edge_cases_return_nan(name) -> None:
    X = np.random.default_rng(1).normal(size=(30, 2))
    cvi = INTERNAL_CVIS[name]
    assert np.isnan(cvi(X, np.zeros(30, dtype=int)))  # single cluster
    assert np.isnan(cvi(X, np.arange(30)))  # as many clusters as samples
    assert np.isnan(cvi(X, np.full(30, -1)))  # everything is noise
    assert np.isnan(cvi(X, np.zeros(10, dtype=int)))  # shape mismatch
    X_bad = X.copy()
    X_bad[0, 0] = np.nan
    assert np.isnan(cvi(X_bad, np.arange(30) % 2))


@pytest.mark.parametrize("name", INTERNAL_NAMES)
def test_internal_cvi_ignores_noise_points(name, good_and_bad) -> None:
    X, y, _ = good_and_bad
    noisy = y.copy()
    noisy[:5] = -1
    assert np.isfinite(INTERNAL_CVIS[name](X, noisy))


def test_known_values() -> None:
    # two tight, far apart clusters on a line
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    assert INTERNAL_CVIS["dunn"](X, labels) == pytest.approx(9.0)  # min sep 9 / max diameter 1
    assert INTERNAL_CVIS["silhouette"](X, labels) > 0.85


def test_scale_invariance_of_silhouette(good_and_bad) -> None:
    X, y, _ = good_and_bad
    assert INTERNAL_CVIS["silhouette"](X, y) == pytest.approx(
        INTERNAL_CVIS["silhouette"](X * 10, y)
    )


def test_handler_direction_normalisation(good_and_bad) -> None:
    X, y, _ = good_and_bad
    handler = CVIHandler()
    raw = handler.raw("davies_bouldin", X, y)
    assert handler.score("davies_bouldin", X, y) == pytest.approx(-raw)
    assert handler.score("silhouette", X, y) == pytest.approx(handler.raw("silhouette", X, y))
    scores = handler.all_scores(X, y)
    assert set(scores) == set(INTERNAL_CVIS)
    assert list(handler.all_scores(X, y, ["dunn"])) == ["dunn"]


def test_handler_rejects_unknown_names(good_and_bad) -> None:
    X, y, _ = good_and_bad
    with pytest.raises(ValueError, match="Unknown internal CVI"):
        CVIHandler().score("nope", X, y)
    with pytest.raises(ValueError, match="Unknown external CVI"):
        CVIHandler().external("nope", y, y)


def test_prepare_clustering_relabels_and_drops_noise() -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    labels = np.array([5, 5, -1, 9, 9, 9])
    prepared = prepare_clustering(X, labels)
    assert prepared is not None
    Xp, lp = prepared
    assert Xp.shape == (5, 2)
    assert sorted(set(lp)) == [0, 1]


@pytest.mark.parametrize("name", list(EXTERNAL_CVIS))
def test_external_cvi_perfect_and_permuted(name, good_and_bad) -> None:
    _, y, bad = good_and_bad
    cvi = EXTERNAL_CVIS[name]
    assert cvi(y, y) == pytest.approx(1.0)
    assert cvi(y, (y + 1) % 3) == pytest.approx(1.0)  # label permutation invariant
    assert cvi(y, bad) < 0.5


@pytest.mark.parametrize("name", list(EXTERNAL_CVIS))
def test_external_cvi_edge_cases(name) -> None:
    cvi = EXTERNAL_CVIS[name]
    assert np.isnan(cvi(np.array([0, 1]), np.array([0, 1, 1])))
    assert np.isnan(cvi(np.array([]), np.array([])))


def test_handler_all_external(good_and_bad) -> None:
    _, y, _ = good_and_bad
    result = CVIHandler().all_external(y, y)
    assert set(result) == set(EXTERNAL_CVIS)
    assert all(v == pytest.approx(1.0) for v in result.values())


@pytest.mark.parametrize("name", ["silhouette", "dunn", "cop", "dbcv"])
def test_large_datasets_are_subsampled_and_stay_finite(name, monkeypatch) -> None:
    from ml2dac.cvis import internal

    monkeypatch.setattr(internal, "MAX_PAIRWISE_SAMPLES", 200)
    monkeypatch.setattr(internal, "MAX_SILHOUETTE_SAMPLES", 200)
    X, y = make_blobs(n_samples=600, centers=3, cluster_std=0.5, random_state=0)
    value = INTERNAL_CVIS[name](X, y)
    assert np.isfinite(value)
    assert value == INTERNAL_CVIS[name](X, y)  # deterministic
