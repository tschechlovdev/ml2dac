"""Plotly figures and result tables used by the UI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml2dac import ML2DAC
from ml2dac.ui.visualizations import benchmark_table, convergence_figure, project, scatter_figure


def test_project_keeps_low_dimensional_data() -> None:
    X = np.random.default_rng(0).normal(size=(20, 2))
    assert np.array_equal(project(X, 2), X)
    assert project(X, 3).shape == (20, 3) and np.all(project(X, 3)[:, 2] == 0)
    assert project(X[:, :1], 2).shape == (20, 2)


def test_project_reduces_with_pca() -> None:
    X = np.random.default_rng(0).normal(size=(50, 8))
    assert project(X, 2).shape == (50, 2)
    assert project(X, 3).shape == (50, 3)
    with pytest.raises(ValueError, match="n_components"):
        project(X, 4)


@pytest.mark.parametrize("dims", [2, 3])
def test_scatter_figure_groups_and_noise(dims) -> None:
    X = np.random.default_rng(0).normal(size=(30, 4))
    labels = np.array([0] * 10 + [1] * 10 + [-1] * 10)
    fig = scatter_figure(X, labels, "title", dims)
    assert [t.name for t in fig.data] == ["cluster 0", "cluster 1", "noise"]
    assert fig.data[0].type == ("scatter3d" if dims == 3 else "scatter")
    assert fig.layout.title.text == "title"


def test_scatter_figure_without_labels_and_validation() -> None:
    X = np.random.default_rng(0).normal(size=(30, 2))
    fig = scatter_figure(X, None, "raw")
    assert len(fig.data) == 1 and fig.layout.showlegend is False
    with pytest.raises(ValueError, match="one entry per row"):
        scatter_figure(X, np.zeros(5), "bad")


@pytest.fixture(scope="module")
def fitted(blobs, default_mkr):
    X, y = blobs
    return ML2DAC(default_mkr, seed=0).fit(X, n_trials=10, n_warmstarts=3), y


def test_convergence_figure(fitted) -> None:
    result, _ = fitted
    fig = convergence_figure(result.history, result.cvi)
    names = [t.name for t in fig.data]
    assert "best so far" in names and "warmstart" in names
    best = next(t for t in fig.data if t.name == "best so far")
    assert len(best.x) == 10


def test_convergence_figure_hides_failures() -> None:
    history = pd.DataFrame(
        {
            "trial": [0, 1],
            "algorithm": ["kmeans", "dbscan"],
            "score": [-1e6, 0.4],
            "valid": [False, True],
            "warmstart": [False, False],
            "best_so_far": [-1e6, 0.4],
        }
    )
    fig = convergence_figure(history, "silhouette")
    best = next(t for t in fig.data if t.name == "best so far")
    assert np.isnan(best.y[0]) and best.y[1] == pytest.approx(0.4)
    assert list(fig.data[0].x) == [1]  # failed trial is not plotted


def test_benchmark_table(fitted) -> None:
    result, y = fitted
    table = benchmark_table(result.X_normalized, result.labels, y)
    assert len(table) == 1
    assert {"silhouette", "davies_bouldin", "calinski_harabasz", "dbcv", "ARI", "AMI"} <= set(
        table.columns
    )
    assert table["davies_bouldin"].iloc[0] > 0  # natural orientation, not sign-flipped
    assert "ARI" not in benchmark_table(result.X_normalized, result.labels).columns
    noisy = result.labels.copy()
    noisy[:9] = -1
    fraction = benchmark_table(result.X_normalized, noisy)["noise_fraction"].iloc[0]
    assert fraction == pytest.approx(np.mean(noisy == -1))
