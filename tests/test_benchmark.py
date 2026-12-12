"""Warmstart/coldstart benchmark helper and the optimizer progress callback."""

from __future__ import annotations

import numpy as np

from ml2dac import ML2DAC
from ml2dac.experiments import compare_warm_cold


def test_progress_callback_receives_every_trial(blobs, default_mkr) -> None:
    X, _ = blobs
    seen = []
    result = ML2DAC(default_mkr).fit(X, n_trials=7, n_warmstarts=2, callback=seen.append)
    assert [r.number for r in seen] == list(range(7))
    assert seen[-1].best_so_far == result.best_score


def test_compare_warm_cold(blobs, default_mkr) -> None:
    X, y = blobs
    comparison = compare_warm_cold(X, default_mkr, n_trials=10, n_warmstarts=3, seed=0)
    assert comparison.warm.cvi == comparison.cold.cvi
    assert comparison.warm.history["warmstart"].sum() >= 1
    assert not comparison.cold.history["warmstart"].any()

    curve = comparison.convergence()
    assert len(curve) == 10
    assert (np.diff(curve["warmstart"]) >= 0).all() and (np.diff(curve["coldstart"]) >= 0).all()

    summary = comparison.summary(y)
    assert list(summary["strategy"]) == ["warmstart", "coldstart"]
    assert {"best_score", "trials_to_best", "ari"} <= set(summary.columns)
    assert (summary["trials_to_best"].between(1, 10)).all()
    assert "ari" not in comparison.summary().columns


def test_compare_pads_runs_of_unequal_length(blobs, default_mkr) -> None:
    X, _ = blobs
    comparison = compare_warm_cold(X, default_mkr, n_trials=6, n_warmstarts=2)
    comparison.cold.optimization.trials = comparison.cold.optimization.trials[:4]
    curve = comparison.convergence()
    assert len(curve) == 6 and curve["coldstart"].iloc[-1] == curve["coldstart"].iloc[3]


def test_compare_warm_cold_can_skip_internal_scaling(blobs, default_mkr) -> None:
    X, _ = blobs
    X = X * 100.0
    comparison = compare_warm_cold(X, default_mkr, n_trials=3, normalize=False)
    np.testing.assert_allclose(comparison.warm.X_normalized, X)
    np.testing.assert_allclose(comparison.cold.X_normalized, X)
