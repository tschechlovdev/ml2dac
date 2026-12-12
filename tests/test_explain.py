"""Visible meta-learning: explanation per dataset and meta-feature shift between stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml2dac import ML2DAC
from ml2dac.meta_learning import explain_meta_learning, meta_feature_shift
from ml2dac.preprocessing import PipelineStep, PreprocessingConfig, Preprocessor, default_config
from ml2dac.ui.data_generator import generate_dataset, make_messy


def test_explanation_matches_what_fit_uses(default_mkr, blobs) -> None:
    X, _ = blobs
    view = explain_meta_learning(X, default_mkr)
    result = ML2DAC(default_mkr, seed=0).fit(X, n_trials=3)
    assert view.meta_features == pytest.approx(result.meta_features)
    assert view.cvi == result.cvi
    assert view.cvi_probabilities == pytest.approx(result.cvi_probabilities)
    assert view.warmstarts == result.warmstarts
    assert view.warmstart_sources == result.similar_datasets
    assert sum(view.cvi_probabilities.values()) == pytest.approx(1.0)


def test_neighbours_are_sorted_and_scaled_vector_matches_features(default_mkr, blobs) -> None:
    X, _ = blobs
    view = explain_meta_learning(X, default_mkr, n_similar=4)
    distances = [d for _, d in view.neighbours]
    assert len(distances) == 4 and distances == sorted(distances)
    assert view.scaled.shape == (len(default_mkr.feature_names),)
    vector = np.array([view.meta_features[n] for n in default_mkr.feature_names])
    np.testing.assert_allclose(view.scaled, default_mkr.scale(vector))


def test_manual_cvi_only_changes_the_warmstarts(default_mkr, blobs) -> None:
    X, _ = blobs
    auto = explain_meta_learning(X, default_mkr)
    other = next(c for c in default_mkr.cvi_names if c != auto.cvi)
    manual = explain_meta_learning(X, default_mkr, cvi=other)
    assert manual.cvi == auto.cvi  # the prediction is still reported
    assert manual.neighbours == auto.neighbours


def test_scaling_does_not_change_meta_learning_but_outlier_removal_does(default_mkr) -> None:
    X, y = generate_dataset("blobs", 300, 2, 3, 1.0, seed=0)
    df = make_messy(X, y, seed=0)
    cfg = default_config(df)
    cfg.columns["x1"].missing = "median"
    cfg = PreprocessingConfig(
        columns=cfg.columns,
        steps=[
            PipelineStep("scaling", "min-max"),
            PipelineStep("outliers", "iqr", {"factor": 1.5}),
        ],
    )
    stages = Preprocessor(cfg).fit_transform(df).stages
    views = [explain_meta_learning(s.X, default_mkr) for s in stages]
    shift = meta_feature_shift(views, [s.name for s in stages], default_mkr.feature_names)
    assert list(shift.columns) == default_mkr.feature_names
    assert np.allclose(shift.iloc[0], 0)
    # meta-features are computed on a standardised copy: linear scaling is invisible
    assert np.allclose(shift.iloc[1], 0, atol=1e-6)
    assert views[1].cvi == views[0].cvi
    assert [n for n, _ in views[1].neighbours] == [n for n, _ in views[0].neighbours]
    # removing the injected extreme values moves the data much closer to the MKR datasets
    assert shift.iloc[2].abs().max() > 0.1
    assert views[2].neighbours[0][1] < views[0].neighbours[0][1]
    assert views[0].out_of_distribution and not views[2].out_of_distribution


def test_invalid_inputs(default_mkr) -> None:
    with pytest.raises(ValueError):
        explain_meta_learning(np.array([[1.0, np.nan], [2.0, 3.0]]), default_mkr)
    with pytest.raises(ValueError):
        explain_meta_learning(np.arange(5.0), default_mkr)
    view = explain_meta_learning(np.random.default_rng(0).normal(size=(30, 2)), default_mkr)
    with pytest.raises(ValueError, match="one name per view"):
        meta_feature_shift([view], ["a", "b"], default_mkr.feature_names)
    assert meta_feature_shift([], [], ["f"]).equals(pd.DataFrame(columns=["f"]))


def test_typical_neighbour_distance(default_mkr) -> None:
    d95 = default_mkr.typical_neighbour_distance()
    assert 0 < default_mkr.typical_neighbour_distance(0.5) <= d95 < float("inf")
    record = default_mkr.records[0]  # a meta-dataset itself is in distribution
    view_distance = default_mkr.nearest(np.array(record.meta_features), 1)[0][1]
    assert view_distance == pytest.approx(0.0, abs=1e-9)
