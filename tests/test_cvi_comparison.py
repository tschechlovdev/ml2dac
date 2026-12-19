"""Example datasets and the per-CVI comparison."""

from __future__ import annotations

import numpy as np
import pytest

from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.experiments import compare_cvis
from ml2dac.meta_learning import explain_meta_learning
from ml2dac.ui.data_generator import EXAMPLES, load_example


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_examples_load_with_ground_truth(name) -> None:
    df, y = load_example(name)
    assert len(df) == len(y) >= 100  # smallest example: Zoo with 101 animals
    assert df.select_dtypes("number").shape[1] == df.shape[1]  # numeric features only
    assert not df.isna().any().any()
    assert len(np.unique(y)) >= 2


def test_unknown_example() -> None:
    with pytest.raises(ValueError, match="Unknown example"):
        load_example("titanic")


def test_compare_cvis_runs_every_cvi_and_marks_the_prediction(default_mkr, blobs) -> None:
    X, y = blobs
    calls = []
    outcomes = compare_cvis(
        X, y, default_mkr, n_trials=4, n_warmstarts=2,
        progress=lambda done, total: calls.append((done, total)),
    )  # fmt: skip
    assert {o.cvi for o in outcomes} == set(INTERNAL_CVIS)
    assert calls[-1] == (len(INTERNAL_CVIS), len(INTERNAL_CVIS))
    predicted = [o for o in outcomes if o.predicted]
    assert len(predicted) == 1 and predicted[0].cvi == explain_meta_learning(X, default_mkr).cvi
    aris = [o.ari for o in outcomes if o.ari is not None]
    assert aris == sorted(aris, reverse=True)
    assert max(aris) > 0.5  # easy blobs: at least one CVI finds them


def test_compare_cvis_needs_one_label_per_row(default_mkr, blobs) -> None:
    X, y = blobs
    with pytest.raises(ValueError, match="one ground-truth label"):
        compare_cvis(X, y[:-1], default_mkr, n_trials=2)
