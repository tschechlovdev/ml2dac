"""Comparing clustering results across preprocessing stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml2dac import ML2DAC
from ml2dac.clustering_cs import config_key
from ml2dac.experiments import evaluate_stages, top_configs
from ml2dac.preprocessing import PipelineStep, PreprocessingConfig, Preprocessor, default_config
from ml2dac.ui.data_generator import generate_dataset


@pytest.fixture()
def staged():
    X, y = generate_dataset("blobs", 150, 2, 3, 1.0, seed=0)
    df = pd.DataFrame(X * np.array([1.0, 100.0]), columns=["a", "b"])
    cfg = PreprocessingConfig(
        columns=default_config(df).columns,
        steps=[
            PipelineStep("scaling", "standard"),
            PipelineStep("outliers", "iqr", {"factor": 1.0}),
        ],
    )
    result = Preprocessor(cfg).fit_transform(df)
    ys = [y[s.kept_rows] for s in result.stages]
    return result, ys


def test_top_configs_are_distinct_valid_and_sorted(default_mkr, blobs) -> None:
    X, _ = blobs
    result = ML2DAC(default_mkr, seed=0).fit(X, n_trials=12)
    configs = top_configs(result, k=3)
    assert len(configs) == 3
    assert len({config_key(c) for c in configs}) == 3
    trials = {config_key(t.config): t for t in result.optimization.trials}
    outcomes = {
        (round(trials[config_key(c)].score, 9), trials[config_key(c)].n_clusters) for c in configs
    }
    assert len(outcomes) == 3  # no two configurations with the same clustering result
    assert config_key(configs[0]) == config_key(result.best_config)
    scores = {config_key(t.config): t.score for t in result.optimization.trials if t.valid}
    assert [scores[config_key(c)] for c in configs] == sorted(
        (scores[config_key(c)] for c in configs), reverse=True
    )


def test_apply_mode_uses_the_same_configurations_on_every_stage(default_mkr, staged) -> None:
    result, ys = staged
    base = ML2DAC(default_mkr, seed=0, normalize=False).fit(result.X, n_trials=8)
    outcomes = evaluate_stages(result.stages, "apply", base, k=2, y_per_stage=ys)
    assert len(outcomes) == len(result.stages) * 2
    by_stage = {}
    for o in outcomes:
        by_stage.setdefault(o.stage, []).append(o)
        assert o.cvi == base.cvi
        assert len(o.labels) == len(o.X)
        assert o.ari is not None and -1 <= o.ari <= 1
    keys = [[config_key(o.config) for o in group] for group in by_stage.values()]
    assert all(k == keys[0] for k in keys)  # identical configurations per stage
    final = by_stage[result.stages[-1].name][0]
    assert final.score == pytest.approx(base.best_score)  # same data, same config


def test_rerun_mode_searches_again_on_every_stage(default_mkr, staged) -> None:
    result, ys = staged
    base = ML2DAC(default_mkr, seed=0, normalize=False).fit(result.X, n_trials=6)
    calls = []
    outcomes = evaluate_stages(
        result.stages, "rerun", base, k=1, y_per_stage=ys, mkr=default_mkr, n_trials=6,
        progress=lambda done, total: calls.append((done, total)),
    )  # fmt: skip
    assert [o.stage for o in outcomes] == [s.name for s in result.stages]
    assert calls == [(1, 3), (2, 3), (3, 3)]
    rerun_final = ML2DAC(default_mkr, seed=0, normalize=False).fit(
        result.X, n_trials=6, max_clusters=12
    )
    assert outcomes[-1].score == pytest.approx(rerun_final.best_score)


def test_invalid_arguments(default_mkr, staged) -> None:
    result, ys = staged
    base = ML2DAC(default_mkr, seed=0, normalize=False).fit(result.X, n_trials=3)
    with pytest.raises(ValueError, match="mode"):
        evaluate_stages(result.stages, "both", base)
    with pytest.raises(ValueError, match="k must"):
        evaluate_stages(result.stages, "apply", base, k=0)
    with pytest.raises(ValueError, match="per stage"):
        evaluate_stages(result.stages, "apply", base, y_per_stage=ys[:1])
