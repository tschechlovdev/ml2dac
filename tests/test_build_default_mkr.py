"""Default-MKR builder."""

from __future__ import annotations

import numpy as np

from ml2dac.meta_learning import MetaKnowledgeRepository
from ml2dac.meta_learning.build_default_mkr import (
    build_default_mkr,
    default_mkr_path,
    main,
    synthetic_meta_datasets,
)
from ml2dac.ui.data_generator import GENERATORS


def test_synthetic_meta_datasets_cover_all_generators() -> None:
    datasets = synthetic_meta_datasets(len(GENERATORS), seed=0)
    assert {name.rsplit("_", 1)[0] for name, _, _ in datasets} == set(GENERATORS)
    for _, X, y in datasets:
        assert X.shape[0] == y.shape[0] and np.all(np.isfinite(X))
    again = synthetic_meta_datasets(len(GENERATORS), seed=0)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(datasets, again, strict=True))


def test_build_and_main_write_loadable_mkr(tmp_path) -> None:
    mkr = build_default_mkr(n_datasets=6, n_configs=10, seed=1)
    assert len(mkr.records) == 6

    out = tmp_path / "sub" / "mkr.json.gz"
    main(["--n-datasets", "6", "--n-configs", "10", "--out", str(out)])
    loaded = MetaKnowledgeRepository.load(out)
    assert len(loaded.records) == 6
    assert loaded.feature_names == mkr.feature_names


def test_shipped_default_mkr_exists() -> None:
    assert default_mkr_path().is_file()
