import numpy as np
import pytest
from sklearn.datasets import make_blobs

from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, rank_cvis, run_alternatives
from ml2dac.meta_learning.alternatives import NEAR_TIE, CVIRanking

FIT = {"n_trials": 8, "n_warmstarts": 2, "max_clusters": 6}


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=150, centers=3, n_features=3, random_state=0)
    return X, y


@pytest.fixture(scope="module")
def mkr():
    return MetaKnowledgeRepository.default()


def test_rank_cvis_sorted_probabilities(blobs, mkr):
    ranking = rank_cvis(blobs[0], mkr)
    probabilities = [p for _, p in ranking.entries]
    assert probabilities == sorted(probabilities, reverse=True)
    assert sum(probabilities) == pytest.approx(1.0)
    assert ranking.next_after(ranking.top, 2) == [c for c, _ in ranking.entries[1:3]]


def test_near_tie_flag():
    assert CVIRanking([("a", 0.40), ("b", 0.40 - NEAR_TIE / 2)], False).near_tie
    assert not CVIRanking([("a", 0.60), ("b", 0.20)], False).near_tie


def test_run_alternatives_reuses_main_run_and_compares(blobs, mkr):
    X, y = blobs
    main = ML2DAC(mkr, seed=0, normalize=False).fit(X, cvi="silhouette", **FIT)
    report = run_alternatives(
        X, mkr, ["silhouette", "calinski_harabasz", "davies_bouldin"], seed=0,
        existing={"silhouette": main}, y=y, n_jobs=1, **FIT,
    )  # fmt: skip
    names = [a.cvi for a in report.alternatives]
    assert names == ["silhouette", "calinski_harabasz", "davies_bouldin"]
    assert report.alternatives[0].result is main  # not recomputed
    assert np.allclose(np.diag(report.agreement.to_numpy()), 1.0)
    assert np.allclose(report.agreement.to_numpy(), report.agreement.to_numpy().T)
    # every CVI ranks its own clustering at least as high as it ranks the others
    for cvi in names:
        assert report.cross_ranks.loc[cvi, cvi] == report.cross_ranks[cvi].min()
    assert set(report.ari_truth) == set(names)


def test_run_alternatives_without_labels(blobs, mkr):
    report = run_alternatives(blobs[0], mkr, ["silhouette"], seed=0, n_jobs=1, **FIT)
    assert report.ari_truth is None
    assert report.alternatives[0].n_clusters >= 2


def test_cross_ranks_use_noise_weighting_of_the_search(blobs, mkr):
    from ml2dac.clustering_cs.evaluation import search_score
    from ml2dac.cvis import CVIHandler

    X, _ = blobs
    labels = ML2DAC(mkr, seed=0, normalize=False).fit(X, cvi="silhouette", **FIT).labels.copy()
    noisy = labels.copy()
    noisy[::3] = -1
    handler = CVIHandler()
    plain = handler.score("dbcv", X, noisy)
    assert search_score(handler, "dbcv", X, noisy) == pytest.approx(
        plain * (1 - np.mean(noisy == -1))
    )
    assert search_score(handler, "calinski_harabasz", X, noisy) == pytest.approx(
        handler.score("calinski_harabasz", X, noisy)
    )
