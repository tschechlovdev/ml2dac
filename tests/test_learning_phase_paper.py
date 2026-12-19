"""Paper-like learning phase: optimizer on ARI and warmstarts by ARI."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from ml2dac.meta_learning.learning_phase import LearningPhase, _top_by_ari


@pytest.fixture(scope="module")
def dataset():
    X, y = make_blobs(200, n_features=3, centers=4, cluster_std=1.5, random_state=1)
    return "blobs", X, y


@pytest.fixture(scope="module")
def optimized(dataset):
    phase = LearningPhase(n_configs=25, strategy="optimize", warmstarts_by="ari", top_k=3)
    return phase.learn_dataset(*dataset, seed=0)


def test_optimize_strategy_is_deterministic(dataset, optimized):
    again = LearningPhase(n_configs=25, strategy="optimize", warmstarts_by="ari", top_k=3)
    record = again.learn_dataset(*dataset, seed=0)
    assert record.best_cvi == optimized.best_cvi
    assert record.warmstarts == optimized.warmstarts


def test_ari_warmstarts_are_shared_and_good(dataset, optimized):
    lists = list(optimized.warmstarts.values())
    assert all(w == lists[0] for w in lists)
    assert 1 <= len(lists[0]) <= 3
    # the optimizer on ARI finds the 4 blobs
    from ml2dac.clustering_cs.config_space import SearchSpace, run_config
    from ml2dac.cvis.external import ari
    from ml2dac.utils import normalize

    _, X, y = dataset
    labels = run_config(lists[0][0], normalize(X), SearchSpace(20), 0)
    assert ari(y, labels) > 0.8


def test_optimizer_drives_the_pool(dataset):
    """The optimizer evaluates through the pool: every valid trial is recorded once."""
    from ml2dac.clustering_cs.config_space import SearchSpace
    from ml2dac.cvis import CVIHandler
    from ml2dac.meta_learning.learning_phase import _ConfigPool
    from ml2dac.optimizers import make_optimizer
    from ml2dac.utils import normalize

    _, X, y = dataset
    space = SearchSpace(20)
    pool = _ConfigPool(normalize(X), y, space, 0, CVIHandler(), ["silhouette"])
    result = make_optimizer("optuna", space, 0).optimize(pool, n_trials=15)
    valid = {repr(t.config) for t in result.trials if t.valid}
    assert len(pool.configs) == len(valid)
    assert result.best_score == pytest.approx(max(pool.aris))


def test_pool_caches_duplicates(dataset):
    from ml2dac.clustering_cs.config_space import SearchSpace
    from ml2dac.cvis import CVIHandler
    from ml2dac.meta_learning.learning_phase import _ConfigPool
    from ml2dac.utils import normalize

    _, X, y = dataset
    config = {"algorithm": "kmeans", "params": {"n_clusters": 4}}
    space = SearchSpace(20)
    config = space.clip(config) or config
    cached = _ConfigPool(normalize(X), y, space, 0, CVIHandler(), ["silhouette"])
    uncached = _ConfigPool(normalize(X), y, space, 0, CVIHandler(), ["silhouette"], cache=False)
    for pool in (cached, uncached):
        pool(config)
        pool(config)
    assert len(cached.configs) == 1 and len(uncached.configs) == 2


def test_top_by_ari_skips_equivalent_configs():
    configs = [
        {"algorithm": "kmeans", "params": {"n_clusters": 3, "x": 1}},
        {"algorithm": "kmeans", "params": {"n_clusters": 3, "x": 2}},
        {"algorithm": "gmm", "params": {"n_clusters": 3}},
        {"algorithm": "dbscan", "params": {"eps": 0.5}},
    ]
    top = _top_by_ari(configs, np.array([0.9, 0.9, 0.8, 0.1]), 2)
    assert [c["algorithm"] for c in top] == ["kmeans", "gmm"]


def test_invalid_settings():
    with pytest.raises(ValueError):
        LearningPhase(strategy="grid")
    with pytest.raises(ValueError):
        LearningPhase(warmstarts_by="both")
