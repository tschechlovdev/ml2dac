"""Paper meta-datasets, sharded MKR builds and the build CLI."""

import json
from collections import Counter

import numpy as np
import pytest

from ml2dac.meta_learning import MetaKnowledgeRepository
from ml2dac.meta_learning.build_default_mkr import build_mkr, dataset_names, main
from ml2dac.meta_learning.learning_phase import default_max_clusters
from ml2dac.meta_learning.paper_datasets import paper_dataset_names, paper_meta_datasets


def test_paper_dataset_names_match_paper_grid():
    names = paper_dataset_names()
    assert len(names) == len(set(names)) == 78
    kinds = Counter(name.split("-")[0].removeprefix("type=") for name in names)
    assert kinds == {"gaussian": 27, "varied": 27, "circles": 12, "moons": 12}
    assert "type=varied-k=50-n=10000-d=50-noise=0" in names
    assert "type=moons-k=2-n=1000-d=2-noise=0.05" in names


def test_paper_datasets_have_declared_shape_and_are_reproducible():
    names = ["type=gaussian-k=10-n=1000-d=30-noise=0", "type=circles-k=2-n=1000-d=2-noise=0.1"]
    first = paper_meta_datasets(names)
    second = paper_meta_datasets(names)
    assert [d[0] for d in first] == names
    (_, X, y), (_, Xc, yc) = first
    assert X.shape == (1000, 30) and len(np.unique(y)) == 10
    assert Xc.shape == (1000, 2) and len(np.unique(yc)) == 2
    for (_, a, _), (_, b, _) in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_unknown_paper_dataset():
    with pytest.raises(ValueError, match="Unknown"):
        paper_meta_datasets(["type=gaussian-k=99-n=1-d=1-noise=0"])


def test_max_clusters_cap():
    assert default_max_clusters(1000) == 20
    assert default_max_clusters(1000, cap=200) == 100
    assert default_max_clusters(10000, cap=200) == 200


def _records(mkr):
    return {r.name: (r.meta_features, r.best_cvi, r.warmstarts) for r in mkr.records}


def test_shards_merge_to_full_build():
    kwargs = {"n_datasets": 4, "n_configs": 6, "seed": 3}
    names = dataset_names("synthetic", 4, 3)
    full = build_mkr("synthetic", **kwargs)
    parts = [build_mkr("synthetic", names=[name], **kwargs) for name in names]
    merged = MetaKnowledgeRepository.merge(parts)
    assert _records(merged) == _records(full)


def test_merge_rejects_duplicates_and_mismatches():
    part = build_mkr("synthetic", n_datasets=3, n_configs=6)
    with pytest.raises(ValueError, match="Duplicate"):
        MetaKnowledgeRepository.merge([part, part])
    other = MetaKnowledgeRepository([f"x{i}" for i in range(len(part.feature_names))], part.records)
    with pytest.raises(ValueError, match="different meta-features"):
        MetaKnowledgeRepository.merge([part, other])


def test_cli_list_shard_and_merge(tmp_path, capsys):
    main(["--source", "paper", "--list"])
    assert json.loads(capsys.readouterr().out) == paper_dataset_names()

    names = dataset_names("synthetic", 2, 0)
    for name in names:
        main(["--n-datasets", "2", "--n-configs", "5", "--names", name,
              "--out", str(tmp_path / f"{name}.json.gz")])  # fmt: skip
    out = tmp_path / "merged.json.gz"
    main(["--merge", *map(str, tmp_path.glob("*.json.gz")), "--out", str(out)])
    assert sorted(r.name for r in MetaKnowledgeRepository.load(out).records) == sorted(names)


def test_cli_merge_needs_out(tmp_path):
    with pytest.raises(SystemExit):
        main(["--merge", str(tmp_path / "a.json.gz")])


def test_cli_cvi_max_samples_default_is_all_points(monkeypatch, tmp_path):
    seen = {}

    def fake_build(*args, **kwargs):
        seen.update(kwargs)
        return build_mkr("synthetic", n_datasets=2, n_configs=4)

    monkeypatch.setattr("ml2dac.meta_learning.build_default_mkr.build_mkr", fake_build)
    main(["--n-datasets", "2", "--out", str(tmp_path / "a.json.gz")])
    assert seen["cvi_max_samples"] is None
    main(["--n-datasets", "2", "--cvi-max-samples", "300", "--out", str(tmp_path / "b.json.gz")])
    assert seen["cvi_max_samples"] == 300


def test_cli_paper_settings(monkeypatch, tmp_path):
    seen = {}

    def fake_build(*args, **kwargs):
        seen.update(kwargs)
        return build_mkr("synthetic", n_datasets=2, n_configs=4)

    monkeypatch.setattr("ml2dac.meta_learning.build_default_mkr.build_mkr", fake_build)
    main(["--n-datasets", "2", "--paper-settings", "--out", str(tmp_path / "a.json.gz")])
    assert (seen["strategy"], seen["warmstarts_by"], seen["n_configs"]) == ("optimize", "ari", 100)
    assert seen["top_k"] == 50
    assert seen["cvi_max_samples"] is None
