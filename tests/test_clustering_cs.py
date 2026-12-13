"""Search space, algorithm execution and configuration evaluation."""

from __future__ import annotations

import json

import numpy as np
import optuna
import pytest

from ml2dac.clustering_cs import (
    ALGORITHM_NAMES,
    FAILURE_SCORE,
    MAX_CLUSTER_SHARE,
    MAX_NOISE_FRACTION,
    NOISE_WEIGHTED_CVIS,
    ClusteringEvaluator,
    SearchSpace,
    config_key,
    run_config,
)


def test_nine_algorithms() -> None:
    assert len(ALGORITHM_NAMES) == 9
    assert set(ALGORITHM_NAMES) == {
        "kmeans", "minibatch_kmeans", "gmm", "agglomerative", "birch",
        "spectral", "dbscan", "meanshift", "affinity_propagation",
    }  # fmt: skip


@pytest.mark.parametrize("algorithm", ALGORITHM_NAMES)
def test_default_config_fits_every_algorithm(algorithm, blobs) -> None:
    X, _ = blobs
    space = SearchSpace(max_clusters=8)
    config = space.default(algorithm)
    labels = run_config(config, X, space, seed=0)
    assert labels.shape == (len(X),)
    assert np.issubdtype(labels.dtype, np.integer)


@pytest.mark.parametrize("algorithm", ALGORITHM_NAMES)
def test_random_samples_are_valid_and_json_serialisable(algorithm, blobs) -> None:
    X, _ = blobs
    space = SearchSpace(max_clusters=8, algorithms=[algorithm])
    rng = np.random.default_rng(0)
    for _ in range(3):
        config = space.sample(rng)
        assert space.clip(config) == config
        json.dumps(config)
        labels = run_config(config, X, space, seed=0)
        assert labels.shape == (len(X),)


def test_kmeans_recovers_blobs(blobs) -> None:
    X, y = blobs
    space = SearchSpace(8)
    labels = run_config(
        {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}, X, space
    )
    from sklearn.metrics import adjusted_rand_score

    assert adjusted_rand_score(y, labels) > 0.95


def test_seeded_runs_are_reproducible(blobs) -> None:
    X, _ = blobs
    space = SearchSpace(8)
    config = space.default("gmm")
    assert np.array_equal(run_config(config, X, space, 1), run_config(config, X, space, 1))


def test_space_validation() -> None:
    with pytest.raises(ValueError, match="max_clusters"):
        SearchSpace(1)
    with pytest.raises(ValueError, match="Unknown algorithms"):
        SearchSpace(5, ["kmeans", "bogus"])


def test_algorithm_restriction() -> None:
    space = SearchSpace(6, ["kmeans", "dbscan"])
    assert list(space.algorithms) == ["kmeans", "dbscan"]
    rng = np.random.default_rng(0)
    assert {space.sample(rng)["algorithm"] for _ in range(30)} <= {"kmeans", "dbscan"}


def test_clip_projects_and_drops() -> None:
    space = SearchSpace(5, ["kmeans"])
    clipped = space.clip({"algorithm": "kmeans", "params": {"n_clusters": 99, "init": "weird"}})
    assert clipped == {"algorithm": "kmeans", "params": {"n_clusters": 5, "init": "k-means++"}}
    assert space.clip({"algorithm": "kmeans", "params": {}})["params"]["n_clusters"] >= 2
    assert space.clip({"algorithm": "dbscan", "params": {"eps": 1.0, "min_samples": 3}}) is None


def test_flat_roundtrip() -> None:
    space = SearchSpace(10)
    rng = np.random.default_rng(4)
    for _ in range(10):
        config = space.sample(rng)
        flat = space.to_flat(config)
        assert flat["algorithm"] == config["algorithm"]
        assert space.from_flat(flat) == config


def test_optuna_suggest_matches_space() -> None:
    space = SearchSpace(6)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    seen = []

    def objective(trial):
        config = space.suggest(trial)
        assert space.clip(config) == config
        seen.append(config["algorithm"])
        return 0.0

    study.optimize(objective, n_trials=25)
    assert len(set(seen)) > 1


def test_configspace_has_conditional_structure() -> None:
    pytest.importorskip("ConfigSpace")
    space = SearchSpace(6, ["kmeans", "dbscan"])
    cs = space.to_configspace()
    names = set(cs.keys())
    assert {"algorithm", "kmeans:n_clusters", "dbscan:eps"} <= names
    sample = cs.sample_configuration()
    flat = dict(sample)
    assert space.from_flat(flat)["algorithm"] == flat["algorithm"]


def test_config_key_is_stable() -> None:
    a = {"algorithm": "dbscan", "params": {"eps": 0.5, "min_samples": 3}}
    b = {"algorithm": "dbscan", "params": {"min_samples": 3, "eps": 0.5 + 1e-13}}
    assert config_key(a) == config_key(b)
    assert config_key(a) != config_key(
        {"algorithm": "dbscan", "params": {"eps": 0.6, "min_samples": 3}}
    )


def test_evaluator_scores_and_caches(blobs) -> None:
    X, _ = blobs
    space = SearchSpace(6)
    evaluator = ClusteringEvaluator(X, space, cvi="silhouette")
    config = {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}
    first = evaluator(config)
    assert first.valid and first.n_clusters == 3 and first.score > 0.5
    assert evaluator(config) is first  # cached


def test_evaluator_direction_and_failures(blobs) -> None:
    X, _ = blobs
    space = SearchSpace(6)
    config = {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}
    assert ClusteringEvaluator(X, space, cvi="davies_bouldin")(config).score < 0

    broken = {"algorithm": "kmeans", "params": {"n_clusters": 0, "init": "k-means++"}}
    result = ClusteringEvaluator(X, space)(broken)
    assert not result.valid and result.score == FAILURE_SCORE

    # DBSCAN with a tiny eps labels everything as noise -> rejected
    noisy = {"algorithm": "dbscan", "params": {"eps": 0.05, "min_samples": 30}}
    result = ClusteringEvaluator(X, space)(noisy)
    assert not result.valid and result.score == FAILURE_SCORE

    # one huge cluster only -> degenerate
    one = {"algorithm": "dbscan", "params": {"eps": 3.0, "min_samples": 2}}
    assert not ClusteringEvaluator(X * 0.01, space)(one).valid


def _dbscan_with_noise(blobs):
    """A DBSCAN configuration on ``blobs`` that labels some, but not too many, points as noise."""
    X, _ = blobs
    config = {"algorithm": "dbscan", "params": {"eps": 0.4, "min_samples": 8}}
    labels = run_config(config, X, SearchSpace(6), seed=0)
    noise = float(np.mean(labels == -1))
    assert 0.05 < noise <= MAX_NOISE_FRACTION, noise  # precondition of the noise tests
    return config, labels, noise


@pytest.mark.parametrize("cvi", sorted(NOISE_WEIGHTED_CVIS))
def test_noise_points_count_as_zero_for_bounded_cvis(cvi, blobs) -> None:
    from ml2dac.cvis import CVIHandler

    X, _ = blobs
    config, labels, noise = _dbscan_with_noise(blobs)
    raw = CVIHandler().score(cvi, X, labels)  # noise removed before scoring
    result = ClusteringEvaluator(X, SearchSpace(6), cvi=cvi)(config)
    assert result.valid
    assert result.score == pytest.approx(raw * (1.0 - noise))


def test_unbounded_cvis_are_not_noise_weighted(blobs) -> None:
    from ml2dac.cvis import CVIHandler

    X, _ = blobs
    config, labels, _ = _dbscan_with_noise(blobs)
    result = ClusteringEvaluator(X, SearchSpace(6), cvi="calinski_harabasz")(config)
    assert result.score == pytest.approx(CVIHandler().score("calinski_harabasz", X, labels))


def test_max_clusters_applies_to_algorithms_without_a_cluster_parameter(blobs) -> None:
    X, _ = blobs
    # small eps -> DBSCAN finds many small clusters; the limit must also hold for it
    config = {"algorithm": "dbscan", "params": {"eps": 0.2, "min_samples": 2}}
    n_found = ClusteringEvaluator(X, SearchSpace(30), cvi="silhouette")(config).n_clusters
    assert n_found > 4
    result = ClusteringEvaluator(X, SearchSpace(4), cvi="silhouette")(config)
    assert not result.valid and result.score == FAILURE_SCORE
    assert result.n_clusters == n_found  # still reported for the history


def test_failing_cvi_makes_configuration_invalid_instead_of_raising(blobs) -> None:
    class Broken:
        internal_names = ("silhouette",)

        def score(self, name, X, labels):
            raise MemoryError("simulated")

    space = SearchSpace(max_clusters=6, algorithms=["kmeans"])
    evaluator = ClusteringEvaluator(blobs[0], space, handler=Broken())
    result = evaluator(space.default("kmeans"))
    assert not result.valid and result.score == FAILURE_SCORE


def test_evaluator_rejects_unknown_cvi(blobs) -> None:
    with pytest.raises(ValueError, match="Unknown CVI"):
        ClusteringEvaluator(blobs[0], SearchSpace(max_clusters=4), cvi="bogus")


def test_affinity_propagation_refuses_huge_datasets(monkeypatch, blobs) -> None:
    from ml2dac.clustering_cs import config_space

    monkeypatch.setattr(config_space, "MAX_AFFINITY_SAMPLES", 50)
    space = SearchSpace(max_clusters=4, algorithms=["affinity_propagation"])
    config = space.default("affinity_propagation")
    with pytest.raises(ValueError, match="too large"):
        run_config(config, blobs[0], space)
    assert not ClusteringEvaluator(blobs[0], space)(config).valid


def test_degenerate_clusterings_are_rejected() -> None:
    """One giant cluster plus isolated outliers must not win (e.g. silhouette prefers it)."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(198, 2)), [[25.0, 25.0], [-25.0, 25.0]]])
    space = SearchSpace(6)
    # single linkage with 3 clusters isolates the two outliers: 198 + 1 + 1 points
    config = {"algorithm": "agglomerative", "params": {"n_clusters": 3, "linkage": "single"}}
    labels = run_config(config, X, space, seed=0)
    assert np.bincount(labels).max() / len(X) > MAX_CLUSTER_SHARE  # precondition
    result = ClusteringEvaluator(X, space, cvi="silhouette")(config)
    assert not result.valid and result.score == FAILURE_SCORE
    assert result.n_clusters == 3  # still reported for the history


def test_balanced_clusterings_pass_the_size_guard(blobs) -> None:
    X, _ = blobs
    config = {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}
    result = ClusteringEvaluator(X, SearchSpace(6), cvi="silhouette")(config)
    assert result.valid and result.score > 0
