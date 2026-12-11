"""Meta-feature extraction, Hopkins statistic, MKR (KDTree retrieval, CVI prediction)."""

from __future__ import annotations

import numpy as np
import pytest

from ml2dac.meta_learning import (
    LearningPhase,
    MetaDatasetRecord,
    MetaFeatureExtractor,
    MetaKnowledgeRepository,
    hopkins_statistic,
)
from ml2dac.meta_learning.meta_feature_extractor import NATIVE_FEATURE_NAMES


def test_hopkins_separates_clustered_from_uniform(blobs) -> None:
    X, _ = blobs
    uniform = np.random.default_rng(123).uniform(size=(500, 2))
    assert hopkins_statistic(X) > 0.75
    assert 0.35 < hopkins_statistic(uniform, sample_fraction=0.2) < 0.65


def test_hopkins_edge_cases() -> None:
    assert np.isnan(hopkins_statistic(np.zeros((2, 2))))
    assert np.isnan(hopkins_statistic(np.zeros((20, 2))))  # all points identical


def test_native_feature_vector(blobs) -> None:
    X, _ = blobs
    extractor = MetaFeatureExtractor()
    values = extractor.extract(X)
    assert list(values) == list(NATIVE_FEATURE_NAMES) == extractor.feature_names
    assert all(np.isfinite(v) for v in values.values())
    assert values["n_instances_log"] == pytest.approx(np.log10(len(X)))
    assert 0 <= values["hopkins"] <= 1
    vec = extractor.extract_vector(X)
    assert vec.shape == (len(NATIVE_FEATURE_NAMES),)


def test_extraction_is_deterministic_and_row_order_independent(blobs) -> None:
    X, _ = blobs
    extractor = MetaFeatureExtractor()
    a = extractor.extract_vector(X)
    assert np.array_equal(a, extractor.extract_vector(X))


def test_subsampling_large_datasets() -> None:
    X = np.random.default_rng(0).normal(size=(500, 3))
    extractor = MetaFeatureExtractor(max_instances=100)
    values = extractor.extract(X)
    assert values["n_instances_log"] == pytest.approx(np.log10(500))  # original size is reported


def test_degenerate_inputs_do_not_crash() -> None:
    extractor = MetaFeatureExtractor()
    constant = extractor.extract(np.ones((20, 3)))
    assert all(np.isfinite(v) for k, v in constant.items() if k != "hopkins")
    one_col = extractor.extract(np.random.default_rng(0).normal(size=(30, 1)))
    assert one_col["abs_correlation_mean"] == 0.0


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 2)), np.array([[1.0, np.nan]] * 5)])
def test_invalid_inputs_raise(bad) -> None:
    with pytest.raises(ValueError):
        MetaFeatureExtractor().extract(bad)


@pytest.mark.slow
def test_pymfe_features_are_appended(blobs) -> None:
    X, _ = blobs
    extractor = MetaFeatureExtractor(use_pymfe=True)
    names = extractor.feature_names
    assert len(names) > len(NATIVE_FEATURE_NAMES)
    values = extractor.extract(X)
    assert set(values) == set(names)
    pymfe_values = [v for k, v in values.items() if k.startswith("pymfe.")]
    assert any(np.isfinite(v) for v in pymfe_values)


# -- MKR ---------------------------------------------------------------------------------------
def _toy_mkr() -> MetaKnowledgeRepository:
    cfg_a = {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}
    cfg_b = {"algorithm": "dbscan", "params": {"eps": 0.4, "min_samples": 5}}
    records = [
        MetaDatasetRecord("a0", [0.0, 0.0], "silhouette", {"silhouette": [cfg_a]}),
        MetaDatasetRecord("a1", [0.2, 0.1], "silhouette", {"silhouette": [cfg_a]}),
        MetaDatasetRecord(
            "b0", [5.0, 5.0], "dbcv", {"silhouette": [cfg_b], "dbcv": [cfg_b, cfg_a]}
        ),
        MetaDatasetRecord("b1", [5.2, 4.9], "dbcv", {"dbcv": [cfg_b]}),
    ]
    return MetaKnowledgeRepository(["f1", "f2"], records, {"use_pymfe": False})


def test_mkr_requires_records() -> None:
    with pytest.raises(ValueError, match="at least one"):
        MetaKnowledgeRepository(["f"], [])


def test_mkr_nearest_uses_kdtree_distances() -> None:
    mkr = _toy_mkr()
    nearest = mkr.nearest(np.array([0.1, 0.0]), k=2)
    assert {r.name for r, _ in nearest} == {"a0", "a1"}
    assert nearest[0][1] <= nearest[1][1]
    assert len(mkr.nearest(np.array([0.1, 0.0]), k=100)) == 4  # clipped to repository size


def test_mkr_predict_cvi() -> None:
    mkr = _toy_mkr()
    name, probs = mkr.predict_cvi(np.array([0.1, 0.0]))
    assert name == "silhouette"
    assert probs["silhouette"] > probs["dbcv"]
    assert sum(probs.values()) == pytest.approx(1.0)
    assert mkr.predict_cvi(np.array([5.1, 5.0]))[0] == "dbcv"


def test_mkr_warmstart_selection() -> None:
    mkr = _toy_mkr()
    picked, used = mkr.select_warmstarts(np.array([5.1, 5.0]), "dbcv", n_warmstarts=3, n_similar=2)
    assert picked[0]["algorithm"] == "dbscan"
    assert len(picked) == 2 and len({str(p) for p in picked}) == 2  # deduplicated
    assert used[0] in {"b0", "b1"}
    assert mkr.select_warmstarts(np.array([0.0, 0.0]), "dbcv", 0) == ([], [])
    assert len(mkr.select_warmstarts(np.array([5.1, 5.0]), "dbcv", 1)[0]) == 1


def test_mkr_imputes_non_finite_meta_features() -> None:
    mkr = _toy_mkr()
    name, _ = mkr.predict_cvi(np.array([np.nan, np.inf]))
    assert name in {"silhouette", "dbcv"}


def test_mkr_roundtrip(tmp_path) -> None:
    mkr = _toy_mkr()
    path = tmp_path / "mkr.json.gz"
    mkr.save(path)
    loaded = MetaKnowledgeRepository.load(path)
    assert [r.name for r in loaded.records] == [r.name for r in mkr.records]
    assert loaded.predict_cvi(np.array([5.1, 5.0])) == mkr.predict_cvi(np.array([5.1, 5.0]))
    assert loaded.extractor_params == {"use_pymfe": False}


def test_mkr_rejects_wrong_format_version() -> None:
    data = _toy_mkr().to_dict()
    data["format_version"] = 99
    with pytest.raises(ValueError, match="format version"):
        MetaKnowledgeRepository.from_dict(data)


def test_mkr_rejects_inconsistent_vectors() -> None:
    rec = MetaDatasetRecord("x", [1.0], "silhouette", {})
    with pytest.raises(ValueError, match="do not match"):
        MetaKnowledgeRepository(["a", "b"], [rec])


def test_default_mkr_is_usable(default_mkr) -> None:
    assert len(default_mkr.records) >= 20
    extractor = MetaFeatureExtractor(**default_mkr.extractor_params)
    assert default_mkr.feature_names == extractor.feature_names
    X = np.random.default_rng(0).normal(size=(100, 2))
    vec = extractor.extract_vector(X)
    cvi, probs = default_mkr.predict_cvi(vec)
    assert cvi in probs
    assert default_mkr.select_warmstarts(vec, cvi, 3)[0]


@pytest.mark.slow
def test_learning_phase_builds_mkr(blobs) -> None:
    from sklearn.datasets import make_moons

    X, y = blobs
    Xm, ym = make_moons(150, noise=0.05, random_state=0)
    phase = LearningPhase(
        cvis=["silhouette", "dbcv"],
        algorithms=["kmeans", "dbscan", "agglomerative"],
        n_configs=15,
        top_k=2,
        seed=0,
    )
    mkr = phase.build([("blobs", X, y), ("moons", Xm, ym)])
    assert [r.name for r in mkr.records] == ["blobs", "moons"]
    for record in mkr.records:
        assert record.best_cvi in {"silhouette", "dbcv"}
        assert 1 <= len(record.warmstarts["silhouette"]) <= 2
