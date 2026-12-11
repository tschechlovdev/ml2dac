"""Optimizer backends: loops, warmstarts, incumbent retrieval and history."""

from __future__ import annotations

import pytest

from ml2dac.clustering_cs import ClusteringEvaluator, SearchSpace
from ml2dac.optimizers import OPTIMIZER_NAMES, make_optimizer

WARM = {"algorithm": "kmeans", "params": {"n_clusters": 3, "init": "k-means++"}}


@pytest.fixture()
def space() -> SearchSpace:
    return SearchSpace(6, ["kmeans", "agglomerative", "dbscan"])


@pytest.fixture()
def evaluator(blobs, space) -> ClusteringEvaluator:
    return ClusteringEvaluator(blobs[0], space, cvi="silhouette")


@pytest.mark.parametrize("name", ["optuna", "random"])
def test_optimizer_runs_and_tracks_history(name, space, evaluator) -> None:
    result = make_optimizer(name, space, seed=1).optimize(evaluator, n_trials=12)
    assert len(result.trials) == 12
    assert [t.number for t in result.trials] == list(range(12))
    best_so_far = [t.best_so_far for t in result.trials]
    assert best_so_far == sorted(best_so_far)  # monotone non-decreasing
    assert result.best_score == pytest.approx(max(t.score for t in result.trials))
    assert result.best_config is not None
    assert result.best_evaluation.labels.shape[0] == 180
    assert result.elapsed > 0
    df = result.to_dataframe()
    assert len(df) == 12
    assert {"trial", "algorithm", "score", "best_so_far", "warmstart", "params"} <= set(df.columns)


@pytest.mark.parametrize("name", ["optuna", "random"])
def test_warmstart_is_evaluated_first_and_flagged(name, space, evaluator) -> None:
    result = make_optimizer(name, space, seed=0).optimize(evaluator, 8, warmstarts=[WARM])
    first = result.trials[0]
    assert first.config == WARM
    assert first.warmstart
    assert first.score > 0.5
    assert not any(t.warmstart for t in result.trials[1:])
    assert result.trials[0].best_so_far == first.score


def test_warmstarts_outside_space_are_dropped_and_deduplicated(space, evaluator) -> None:
    foreign = {
        "algorithm": "birch",
        "params": {"n_clusters": 3, "threshold": 0.5, "branching_factor": 50},
    }
    result = make_optimizer("random", space).optimize(
        evaluator, 5, warmstarts=[foreign, WARM, WARM]
    )
    assert sum(t.warmstart for t in result.trials) == 1
    assert all(t.config["algorithm"] != "birch" for t in result.trials)


def test_warmstarts_are_clipped_into_space(space, evaluator) -> None:
    out_of_range = {"algorithm": "kmeans", "params": {"n_clusters": 50, "init": "k-means++"}}
    result = make_optimizer("random", space).optimize(evaluator, 3, warmstarts=[out_of_range])
    assert result.trials[0].config["params"]["n_clusters"] == 6


def test_warmstarts_count_towards_budget(space, evaluator) -> None:
    other = {"algorithm": "kmeans", "params": {"n_clusters": 4, "init": "random"}}
    result = make_optimizer("random", space).optimize(evaluator, 1, warmstarts=[WARM, other])
    assert len(result.trials) == 1


def test_time_limit_stops_early(space, evaluator) -> None:
    result = make_optimizer("random", space).optimize(evaluator, 10_000, time_limit=0.3)
    assert 1 <= len(result.trials) < 10_000
    result = make_optimizer("optuna", space).optimize(evaluator, 10_000, time_limit=0.3)
    assert 1 <= len(result.trials) < 10_000


def test_optimizer_is_reproducible(space, blobs) -> None:
    runs = []
    for _ in range(2):
        ev = ClusteringEvaluator(blobs[0], space, cvi="silhouette")
        runs.append(make_optimizer("optuna", space, seed=5).optimize(ev, 10))
    assert [t.config for t in runs[0].trials] == [t.config for t in runs[1].trials]


def test_optuna_finds_good_solution_on_blobs(space, evaluator) -> None:
    result = make_optimizer("optuna", space, seed=2).optimize(evaluator, 25)
    assert result.best_score >= 0.6


def test_time_limit_stop_is_clean_for_optuna(space, evaluator, capfd) -> None:
    """Hitting the time budget must not log a failed trial / traceback."""
    make_optimizer("optuna", space).optimize(evaluator, 10_000, time_limit=0.2)
    captured = capfd.readouterr()
    assert "Traceback" not in captured.err + captured.out
    assert "failed" not in captured.err + captured.out


@pytest.mark.parametrize("limit", [0, -1.0, float("nan")])
def test_non_positive_time_limit_is_rejected(limit, space, evaluator) -> None:
    with pytest.raises(ValueError, match="time_limit"):
        make_optimizer("random", space).optimize(evaluator, 3, time_limit=limit)


def test_invalid_arguments(space, evaluator) -> None:
    with pytest.raises(ValueError, match="n_trials"):
        make_optimizer("random", space).optimize(evaluator, 0)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        make_optimizer("nope", space)
    assert set(OPTIMIZER_NAMES) == {"optuna", "random", "smac"}


@pytest.mark.slow
def test_smac_backend_with_warmstart(space, evaluator) -> None:
    pytest.importorskip("smac")
    result = make_optimizer("smac", space, seed=0).optimize(evaluator, 10, warmstarts=[WARM])
    assert 1 <= len(result.trials) <= 12
    assert result.best_score > 0.5
    assert any(t.config == WARM for t in result.trials)
