"""Paper meta-features (pymfe groups) and swapping meta-features of an MKR."""

import numpy as np
import pytest

from ml2dac.meta_learning import MetaKnowledgeRepository
from ml2dac.meta_learning.build_default_mkr import build_mkr, main, make_extractor
from ml2dac.meta_learning.meta_feature_extractor import (
    PAPER_EXTRACTOR_PARAMS,
    MetaFeatureExtractor,
    pymfe_group_names,
)

pytest.importorskip("pymfe")


@pytest.fixture(scope="module")
def X():
    return np.random.default_rng(0).normal(size=(300, 6)) * [1, 10, 100, 1, 1, 5]


def test_paper_extractor_names_and_values(X):
    extractor = MetaFeatureExtractor(**PAPER_EXTRACTOR_PARAMS)
    names = extractor.feature_names
    assert names == list(pymfe_group_names(("statistical", "general")))
    assert "pymfe.nr_inst" in names and "pymfe.cor.mean" in names
    values = extractor.extract_vector(X)
    assert values.shape == (len(names),) and np.all(np.isfinite(values))


def test_minmax_makes_features_scale_free(X):
    extractor = MetaFeatureExtractor(**PAPER_EXTRACTOR_PARAMS)
    np.testing.assert_allclose(extractor.extract_vector(X), extractor.extract_vector(3 * X - 7))


def test_params_roundtrip_and_old_params(X):
    paper = MetaFeatureExtractor(**PAPER_EXTRACTOR_PARAMS)
    again = MetaFeatureExtractor(**paper.get_params())
    assert again.feature_names == paper.feature_names
    # files written before this option keep loading with the same features
    assert MetaFeatureExtractor().get_params() == {
        "use_pymfe": False,
        "max_instances": 2000,
        "seed": 0,
    }


def test_no_features_rejected():
    with pytest.raises(ValueError):
        MetaFeatureExtractor(native=False)


def test_build_with_paper_meta_features():
    mkr = build_mkr("synthetic", n_datasets=3, n_configs=5, meta_features="paper")
    assert mkr.extractor_params["pymfe_groups"] == ["statistical", "general"]
    assert len(mkr.records[0].meta_features) == len(mkr.feature_names)
    with pytest.raises(ValueError):
        make_extractor("unknown")


def test_reuse_learning_swaps_only_meta_features(tmp_path):
    base = build_mkr("synthetic", n_datasets=3, n_configs=5)
    base_path = tmp_path / "base.json.gz"
    base.save(base_path)
    out = tmp_path / "swapped.json.gz"
    main(["--n-datasets", "3", "--meta-features", "paper", "--reuse-learning", str(base_path),
          "--out", str(out)])  # fmt: skip
    swapped = MetaKnowledgeRepository.load(out)
    assert swapped.feature_names == make_extractor("paper").feature_names
    for old, new in zip(base.records, swapped.records, strict=True):
        assert (old.name, old.best_cvi, old.warmstarts) == (new.name, new.best_cvi, new.warmstarts)


def test_reuse_learning_needs_out(tmp_path):
    with pytest.raises(SystemExit):
        main(["--reuse-learning", str(tmp_path / "x.json.gz")])
