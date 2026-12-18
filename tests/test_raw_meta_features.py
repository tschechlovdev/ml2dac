"""Meta-features on the data as given (standardize=False), as in the SIGMOD '23 paper."""

import numpy as np
import pytest

from ml2dac.meta_learning import MetaKnowledgeRepository, explain_meta_learning
from ml2dac.meta_learning.build_default_mkr import make_extractor
from ml2dac.meta_learning.meta_feature_extractor import (
    PAPER_RAW_EXTRACTOR_PARAMS,
    MetaFeatureExtractor,
)
from ml2dac.utils import normalize


@pytest.fixture(scope="module")
def X():
    return np.random.default_rng(0).normal(size=(400, 5)) * [1, 10, 100, 1000, 1] + 50


def test_default_standardises_internally(X):
    default = MetaFeatureExtractor()
    np.testing.assert_allclose(default.extract_vector(X), default.extract_vector(normalize(X)))
    np.testing.assert_allclose(default.extract_vector(X), default.extract_vector(7 * X + 3))


def test_raw_features_see_the_scale(X):
    raw = MetaFeatureExtractor(standardize=False)
    assert not np.allclose(raw.extract_vector(X), raw.extract_vector(normalize(X)))
    assert raw.get_params()["standardize"] is False
    assert "standardize" not in MetaFeatureExtractor().get_params()  # old files unchanged
    assert MetaFeatureExtractor(**raw.get_params()).standardize is False


def test_no_subsampling(X):
    big = np.vstack([X] * 6)  # 2,400 rows > default max_instances
    full = MetaFeatureExtractor(standardize=False, max_instances=None)
    sub = MetaFeatureExtractor(standardize=False)
    assert full.get_params()["max_instances"] is None
    assert not np.allclose(full.extract_vector(big), sub.extract_vector(big))


@pytest.mark.parametrize("name", ["native-raw", "paper-raw"])
def test_make_extractor_raw(name):
    pytest.importorskip("pymfe")
    assert make_extractor(name).standardize is False


def test_paper_raw_matches_paper_values():
    """Spot check against src/MetaKnowledgeRepository/meta_features/statistical+general on the
    paper branch for type=moons-k=2-n=1000-d=2-noise=0.05."""
    pytest.importorskip("pymfe")
    from ml2dac.meta_learning.paper_datasets import paper_meta_datasets

    ((_, X, _),) = paper_meta_datasets(["type=moons-k=2-n=1000-d=2-noise=0.05"])
    values = MetaFeatureExtractor(**PAPER_RAW_EXTRACTOR_PARAMS).extract(X)
    assert values["pymfe.nr_inst"] == 1000 and values["pymfe.nr_attr"] == 2
    assert values["pymfe.mean.mean"] == pytest.approx(np.mean(X.mean(axis=0)), rel=1e-6)


def test_shipped_paper_raw_mkr_applies():
    pytest.importorskip("pymfe")
    from importlib import resources

    path = resources.files("ml2dac") / "data" / "paper_mkr_pymfe_raw.json.gz"
    mkr = MetaKnowledgeRepository.load(path)
    assert mkr.extractor_params["standardize"] is False
    X = np.random.default_rng(1).normal(size=(200, 4)) * 30
    view = explain_meta_learning(X, mkr)
    assert view.cvi in mkr.records[0].cvi_ari_correlation
