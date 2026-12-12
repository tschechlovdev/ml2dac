"""End-to-end ML2DAC pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score

from ml2dac import ML2DAC
from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.meta_learning import NoValidClusteringError


def test_fit_on_blobs_recovers_structure(blobs, default_mkr) -> None:
    X, y = blobs
    result = ML2DAC(default_mkr, seed=0).fit(X, n_trials=20, n_warmstarts=5)
    assert adjusted_rand_score(y, result.labels) > 0.9
    assert result.cvi in INTERNAL_CVIS and result.cvi_predicted
    assert sum(result.cvi_probabilities.values()) == pytest.approx(1.0)
    assert result.labels.shape == (len(X),)
    assert len(result.history) == 20
    assert result.best_score == result.history["score"].max()
    assert result.similar_datasets and result.warmstarts
    warm_algorithms = set(result.history.loc[result.history["warmstart"], "algorithm"])
    assert warm_algorithms <= {c["algorithm"] for c in result.warmstarts}


def test_manual_cvi_and_cold_start(blobs, default_mkr) -> None:
    X, _ = blobs
    result = ML2DAC(default_mkr).fit(X, n_trials=8, n_warmstarts=0, cvi="calinski_harabasz")
    assert result.cvi == "calinski_harabasz" and not result.cvi_predicted
    assert result.cvi_probabilities == {} and result.warmstarts == []
    assert not result.history["warmstart"].any()


def test_algorithm_and_cluster_restrictions(blobs, default_mkr) -> None:
    X, _ = blobs
    result = ML2DAC(default_mkr, optimizer="random").fit(
        X, n_trials=10, algorithms=["kmeans", "gmm"], max_clusters=4
    )
    assert set(result.history["algorithm"]) <= {"kmeans", "gmm"}
    assert result.history["n_clusters"].max() <= 4
    assert result.best_config["algorithm"] in {"kmeans", "gmm"}


def test_default_mkr_is_loaded_lazily() -> None:
    model = ML2DAC()
    assert model.mkr is None
    X, _ = make_blobs(60, centers=2, random_state=0)
    model.fit(X, n_trials=3, n_warmstarts=1)
    assert model.mkr is not None and model.result_ is not None


def test_evaluate_with_and_without_ground_truth(blobs, default_mkr) -> None:
    X, y = blobs
    result = ML2DAC(default_mkr).fit(X, n_trials=6)
    assert set(result.evaluate()) == set(INTERNAL_CVIS)
    assert {"ari", "ami", "v_measure"} <= set(result.evaluate(y))


def test_fit_predict(blobs, default_mkr) -> None:
    X, _ = blobs
    labels = ML2DAC(default_mkr).fit_predict(X, n_trials=5)
    assert labels.shape == (len(X),)


def test_normalize_flag(default_mkr) -> None:
    X, _ = make_blobs(100, centers=2, random_state=1)
    X = X * np.array([1.0, 1000.0])
    result = ML2DAC(default_mkr, normalize=True).fit(X, n_trials=3)
    assert np.allclose(result.X_normalized.mean(axis=0), 0, atol=1e-9)
    raw = ML2DAC(default_mkr, normalize=False).fit(X, n_trials=3)
    assert np.array_equal(raw.X_normalized, X)


def test_input_validation(default_mkr) -> None:
    model = ML2DAC(default_mkr)
    good = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(ValueError, match="2D"):
        model.fit(np.zeros(30))
    with pytest.raises(ValueError, match="at least 10"):
        model.fit(good[:5])
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.fit(bad)
    with pytest.raises(ValueError, match="Unknown CVI"):
        model.fit(good, cvi="bogus")
    with pytest.raises(ValueError, match="n_warmstarts"):
        model.fit(good, n_warmstarts=-1)


def test_constant_data_raises_clear_error(default_mkr) -> None:
    with pytest.raises(NoValidClusteringError, match="valid clustering"):
        ML2DAC(default_mkr).fit(np.ones((50, 3)), n_trials=5)


def test_overflowing_scale_is_rejected_cleanly(default_mkr) -> None:
    X = np.random.default_rng(0).normal(size=(50, 2)) * 1e300
    with pytest.raises(ValueError, match="scaled safely"):
        ML2DAC(default_mkr).fit(X, n_trials=3)


def test_time_limit_is_forwarded_and_validated(blobs, default_mkr) -> None:
    X, _ = blobs
    result = ML2DAC(default_mkr).fit(X, n_trials=10_000, time_limit=0.5)
    assert 1 <= len(result.history) < 10_000
    with pytest.raises(ValueError, match="time_limit"):
        ML2DAC(default_mkr).fit(X, n_trials=3, time_limit=-1)


@pytest.mark.parametrize(
    "X",
    [
        pytest.param(np.random.default_rng(0).normal(size=(100, 1)), id="one-feature"),
        pytest.param(np.repeat(np.random.default_rng(0).normal(size=(5, 2)), 10, 0), id="dups"),
        pytest.param(np.random.default_rng(0).integers(0, 3, size=(100, 2)), id="integers"),
    ],
)
def test_degenerate_but_valid_inputs_do_not_crash(X, default_mkr) -> None:
    result = ML2DAC(default_mkr).fit(X, n_trials=6)
    assert result.labels.shape == (len(X),)


@pytest.mark.slow
@pytest.mark.parametrize(
    "maker",
    [
        lambda: make_blobs(250, centers=4, cluster_std=0.7, random_state=0),
        lambda: make_moons(250, noise=0.06, random_state=0),
        lambda: make_circles(250, noise=0.04, factor=0.4, random_state=0),
    ],
    ids=["blobs", "moons", "circles"],
)
def test_synthetic_datasets_warm_vs_cold(maker, default_mkr) -> None:
    X, y = maker()
    warm = ML2DAC(default_mkr, seed=0).fit(X, n_trials=25, n_warmstarts=5, max_clusters=8)
    cold = ML2DAC(default_mkr, seed=0).fit(X, n_trials=25, n_warmstarts=0, max_clusters=8)
    assert warm.history["warmstart"].sum() >= 1
    assert warm.best_score > 0 and cold.best_score > 0
    assert adjusted_rand_score(y, warm.labels) > 0.2


@pytest.mark.slow
def test_density_based_search_beats_ground_truth_under_its_own_objective(default_mkr) -> None:
    """The optimizer maximises the chosen CVI; DBCV of the true moons is easy to reach.

    A single seed can get stuck on KMeans within 40 trials (#4), so the property is checked
    over several seeds. The best clusterings must not be dominated by noise points.
    """
    from ml2dac.cvis import CVIHandler
    from ml2dac.utils import normalize

    X, y = make_moons(300, noise=0.05, random_state=0)
    reference = CVIHandler().score("dbcv", normalize(X), y)
    results = [
        ML2DAC(default_mkr, seed=seed).fit(
            X, n_trials=40, n_warmstarts=5, cvi="dbcv", algorithms=["dbscan", "kmeans"]
        )
        for seed in range(8)
    ]
    assert sum(r.best_score >= reference for r in results) >= 6
    assert np.median([np.mean(r.labels == -1) for r in results]) < 0.1


def test_meta_features_do_not_depend_on_the_scale_of_unnormalized_input(default_mkr) -> None:
    """With normalize=False the clustering uses X as given, meta-learning still matches the MKR."""
    X, _ = make_blobs(150, centers=3, random_state=0)
    scaled = X * np.array([1.0, 1000.0])
    a = ML2DAC(default_mkr, seed=0, normalize=False).fit(X, n_trials=3)
    b = ML2DAC(default_mkr, seed=0, normalize=False).fit(scaled, n_trials=3)
    assert a.meta_features == pytest.approx(b.meta_features)
    assert a.cvi == b.cvi and a.warmstarts == b.warmstarts
    np.testing.assert_allclose(b.X_normalized, scaled)  # clustering input unchanged
