"""Smoke tests for the paper experiment runner and summary (small grid, few trials)."""

import json

import numpy as np
import pandas as pd
import pytest

import ml2dac.clustering_cs.evaluation as evaluation
from ml2dac.experiments import real_world, summary
from ml2dac.meta_learning import MetaKnowledgeRepository


@pytest.fixture(scope="module")
def labelled_csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [6, 6, 0], [0, 6, 6]])
    X = np.vstack([rng.normal(c, 1.0, size=(40, 3)) * [1, 50, 1] for c in centers])
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df.loc[3, "a"] = np.nan  # imputed by the column plan
    df["class"] = np.repeat(["x", "y", "z"], 40)
    path = tmp_path_factory.mktemp("data") / "toy.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def results(labelled_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    real_world.main(
        ["--data", str(labelled_csv), "--out", str(out), "--seeds", "0,1",
         "--n-trials", "4", "--pipelines", "raw,standard"]
    )  # fmt: skip
    return out


def test_load_labelled_csv(labelled_csv):
    features, y = real_world.load_labelled_csv(labelled_csv, max_rows=50)
    assert list(features.columns) == ["a", "b", "c"]
    assert len(features) == len(y) == 50
    assert set(np.unique(y)) <= {0, 1, 2}


def test_grid_rows(results):
    rows = [json.loads(line) for line in (results / "toy.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    n_cvis = len(real_world.INTERNAL_CVIS)
    # 2 pipelines x (2 oracle seeds + 2 guards x 2 seeds x all CVIs)
    assert len(df) == 2 * (2 + 2 * 2 * n_cvis)
    assert df.ari.between(-1, 1).all()
    runs = df[df.cvi != "oracle_kmeans"]
    assert (runs.groupby(["pipeline", "guard", "seed"]).is_predicted.sum() == 1).all()
    assert (df.true_k == 3).all()


def test_guard_is_restored(results):
    assert evaluation.MAX_CLUSTER_SHARE == real_world.GUARD_ON


def test_guard_off_allows_one_dominant_cluster(labelled_csv):
    features, y = real_world.load_labelled_csv(labelled_csv)
    mkr = MetaKnowledgeRepository.default()
    rows = list(
        real_world.run_dataset("toy", features, y, mkr, seeds=[0], pipelines=["raw"],
                               cvis=["silhouette"], guards=[False], n_trials=3)
    )  # fmt: skip
    assert [r.guard for r in rows if r.cvi != "oracle_kmeans"] == [False]


def test_summary(results, tmp_path):
    path = summary.write_summary(summary.load(results), tmp_path)
    text = path.read_text()
    for heading in ["Preprocessing", "Cluster-size guard", "Predicted vs. best", "Wilcoxon"]:
        assert heading in text
    table = summary.preprocessing_table(summary.load(results))
    assert list(table.index) == ["raw", "standard"]
    assert table["k-means, true k"].notna().all()


def test_summary_without_results(tmp_path):
    with pytest.raises(ValueError):
        summary.load(tmp_path)


def test_custom_mkr(labelled_csv, tmp_path):
    custom = tmp_path / "small_mkr.json.gz"
    MetaKnowledgeRepository.default().save(custom)
    out = real_world.main(
        ["--data", str(labelled_csv), "--out", str(tmp_path), "--seeds", "0",
         "--n-trials", "3", "--pipelines", "raw", "--mkr", str(custom)]
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {row["mkr"] for row in rows} == {"small_mkr"}


def test_paper_preset(labelled_csv, tmp_path, monkeypatch):
    seen = {}
    original = real_world.run_dataset

    def spy(*args, **kwargs):
        seen.update(kwargs)
        kwargs.update(n_trials=4, seeds=[0])  # keep the test fast
        yield from original(*args, **kwargs)

    monkeypatch.setattr(real_world, "run_dataset", spy)
    out = real_world.main(
        ["--data", str(labelled_csv), "--out", str(tmp_path), "--preset", "paper"]
    )
    assert (seen["n_trials"], seen["n_warmstarts"], seen["n_similar"]) == (100, 50, 1)
    assert seen["limit_algorithms"] is True and seen["cvis"] == ["auto"]
    assert seen["max_clusters"] is None and seen["pipelines"] == ["raw", "standard"]
    assert seen["time_limit"] == 900 and seen["normalize"] is True
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    runs = [r for r in rows if r["cvi"] != "oracle_kmeans"]
    assert all(r["is_predicted"] for r in runs)
    assert {r["guard"] for r in runs} == {True, False}
    # the summary copes with a single (predicted) CVI per run
    text = summary.write_summary(summary.load(tmp_path), tmp_path / "s").read_text()
    assert "ML2DAC median" in text and "Per dataset" in text
    assert "Predicted vs. best" not in text


def test_limit_algorithms(labelled_csv):
    features, y = real_world.load_labelled_csv(labelled_csv)
    from ml2dac.meta_learning import ML2DAC

    X = features.fillna(0).to_numpy()
    result = ML2DAC(seed=0).fit(X, n_trials=8, n_warmstarts=3, n_similar=1, limit_algorithms=True)
    allowed = {w["algorithm"] for w in result.warmstarts}
    assert allowed and {t.config["algorithm"] for t in result.optimization.trials} <= allowed


def test_per_dataset_cvi_table(results):
    df = summary.load(results)
    table = summary.per_dataset_cvi_table(df, "raw")
    assert list(table.index) == ["toy"]
    row = table.loc["toy"]
    assert row["ARI best"] >= row["ARI predicted"] - 1e-9
    assert row["gap"] == pytest.approx(row["ARI best"] - row["ARI predicted"])
    assert row["seeds predicted worse"].endswith("/2")
    assert "Predicted vs. best CVI per dataset (raw" in (
        summary.write_summary(df, results / "s2").read_text()
    )
