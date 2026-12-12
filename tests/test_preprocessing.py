"""Manual, transparent preprocessing pipeline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml2dac.preprocessing import (
    DEFAULT_PARAMS,
    ColumnPlan,
    PipelineStep,
    PreprocessingConfig,
    Preprocessor,
    column_kind,
    default_config,
    profile_dataframe,
)
from ml2dac.ui.data_generator import generate_dataset, make_messy


@pytest.fixture()
def messy() -> tuple[pd.DataFrame, np.ndarray]:
    X, y = generate_dataset("blobs", 200, 2, 3, 0.8, seed=1)
    return make_messy(X, y, seed=1), y


def usable(df: pd.DataFrame, *steps: PipelineStep) -> PreprocessingConfig:
    """Minimal plan for the messy data: impute x1, use segment, then the given steps."""
    columns = default_config(df).columns
    columns["x1"].missing = "median"
    columns["segment"].role = "feature"
    columns["segment"].missing = "most frequent"
    return PreprocessingConfig(columns=columns, steps=list(steps))


def _reports(result) -> dict[str, object]:
    return {s.step.split(" · ")[0]: s for s in result.steps}


# -- profile and defaults ------------------------------------------------------------------------
def test_profile_lists_every_column(messy) -> None:
    df, _ = messy
    profile = profile_dataframe(df).set_index("column")
    assert list(profile.index) == list(df.columns)
    assert profile.loc["x1", "kind"] == "numeric"
    assert profile.loc["segment", "kind"] == "categorical"
    assert profile.loc["x1", "missing"] == int(df["x1"].isna().sum()) > 0
    assert profile.loc["record_id", "distinct"] == len(df)


def test_column_kind_treats_booleans_as_categorical() -> None:
    assert column_kind(pd.Series([True, False])) == "categorical"
    assert column_kind(pd.Series([1, 2])) == "numeric"
    assert column_kind(pd.Series(["a", "b"])) == "categorical"


def test_default_is_no_preprocessing() -> None:
    X, _ = generate_dataset("blobs", 100, 3, 3, 1.0, seed=0)
    df = pd.DataFrame(X * 50, columns=["a", "b", "c"]).assign(tag=["u", "v"] * 50)
    cfg = default_config(df)
    assert cfg.steps == []
    assert cfg.feature_columns == ["a", "b", "c"]  # numeric columns as they are
    assert cfg.columns["tag"].role == "ignore"  # categorical columns need an encoding first
    assert all(p.missing == "none" for p in cfg.columns.values())
    result = Preprocessor(cfg).fit_transform(df)
    np.testing.assert_array_equal(result.X, X * 50)  # unchanged values
    assert [s.name for s in result.stages] == ["Columns"]
    assert result.rows_removed == 0


def test_missing_values_must_be_handled_explicitly(messy) -> None:
    df, _ = messy
    with pytest.raises(ValueError, match=r"x1 \(\d+\).*choose how to handle"):
        Preprocessor(default_config(df)).fit_transform(df)


# -- column plan -----------------------------------------------------------------------------
def test_column_plan_imputes_and_encodes(messy) -> None:
    df, _ = messy
    result = Preprocessor(usable(df)).fit_transform(df)
    assert result.X.shape == (len(df), 2 + df["segment"].nunique())
    assert np.all(np.isfinite(result.X))
    assert result.feature_names[:2] == ["x1", "x2"]
    assert all(name.startswith("segment_") for name in result.feature_names[2:])
    reports = _reports(result)
    assert "record_id" in reports["Select columns"].detail
    assert "x1:" in reports["Missing values"].detail
    assert reports["Encode categories"].columns_after == result.X.shape[1]
    np.testing.assert_allclose(result.X[:, 1], df["x2"])  # no scaling without a step


def test_ordinal_encoding_mean_imputation_and_label_column() -> None:
    df = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0] * 5, "c": ["lo", "hi", "mid"] * 5, "y": [0, 1, 2] * 5}
    )
    cfg = default_config(df, label_column="y")
    cfg.columns["a"].missing = "mean"
    cfg.columns["c"].role = "feature"
    cfg.columns["c"].encoding = "ordinal"
    result = Preprocessor(cfg).fit_transform(df)
    assert result.feature_names == ["a", "c"]
    assert set(result.X[:, 0]) == {1.0, 2.0, 3.0}  # NaN -> mean 2.0
    assert set(result.X[:, 1]) == {0.0, 1.0, 2.0}  # hi, lo, mid
    np.testing.assert_array_equal(result.y, [0, 1, 2] * 5)


def test_unlabelled_rows_are_dropped_and_reported() -> None:
    df = pd.DataFrame({"a": np.arange(20.0), "label": ["x", "y"] * 9 + [None, None]})
    cfg = default_config(df, label_column="label")
    result = Preprocessor(cfg).fit_transform(df)
    assert result.X.shape == (18, 1) and len(result.y) == 18
    assert "label (label): drop 2" in _reports(result)["Missing values"].detail


# -- pipeline steps --------------------------------------------------------------------------
def test_steps_run_in_the_given_order_and_every_stage_is_kept(messy) -> None:
    df, _ = messy
    scale, outliers = PipelineStep("scaling", "standard"), PipelineStep("outliers", "iqr")
    result = Preprocessor(usable(df, scale, outliers)).fit_transform(df)
    assert [s.name.split(" · ")[0] for s in result.stages] == ["Columns", "Scaling", "Outliers"]
    columns, scaled, cleaned = result.stages
    np.testing.assert_allclose(scaled.X.mean(axis=0), 0, atol=1e-9)
    assert len(cleaned.X) < len(scaled.X) == len(columns.X)
    assert cleaned.kept_rows.sum() == len(cleaned.X)
    reversed_ = Preprocessor(usable(df, outliers, scale)).fit_transform(df)
    np.testing.assert_allclose(reversed_.X.mean(axis=0), 0, atol=1e-9)  # scaled after removal
    assert not np.allclose(reversed_.X.mean(axis=0), cleaned.X.mean(axis=0))


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("iqr", {"factor": 1.5}),
        ("z-score", {"threshold": 2.5}),
        ("isolation forest", {"contamination": 0.05}),
        ("lof", {"n_neighbors": 15, "contamination": 0.05}),
    ],
)
def test_outlier_methods_remove_and_report_rows(messy, method, params) -> None:
    df, y = messy
    cfg = usable(df, PipelineStep("scaling", "standard"), PipelineStep("outliers", method, params))
    result = Preprocessor(cfg, seed=0).fit_transform(df)
    report = result.steps[-1]
    assert report.rows_removed == result.rows_removed > 0
    assert report.detail == f"{report.rows_removed} outlier row(s) removed"
    assert len(y[result.kept_rows]) == len(result.X)


def test_outlier_parameters_change_the_result() -> None:
    df = pd.DataFrame({"a": np.random.default_rng(0).normal(size=300)})
    removed = [
        Preprocessor(
            PreprocessingConfig(
                columns=default_config(df).columns,
                steps=[PipelineStep("outliers", "iqr", {"factor": factor})],
            )
        )
        .fit_transform(df)
        .rows_removed
        for factor in (3.0, 1.5, 0.5)
    ]
    assert removed[0] < removed[1] < removed[2]


def test_clipping_keeps_rows_and_leaves_encoded_columns_alone(messy) -> None:
    df, _ = messy
    step = PipelineStep("outliers", "z-score", {"threshold": 2.0, "action": "clip"})
    before = Preprocessor(usable(df)).fit_transform(df).X
    result = Preprocessor(usable(df, step)).fit_transform(df)
    assert result.rows_removed == 0 and "clipped" in result.steps[-1].detail
    assert result.X[:, 0].max() < before[:, 0].max()
    np.testing.assert_array_equal(result.X[:, 2:], before[:, 2:])  # one-hot columns unchanged


@pytest.mark.parametrize(
    ("method", "params", "check"),
    [
        ("standard", {}, lambda X: np.allclose(X.std(axis=0), 1)),
        ("min-max", {"low": -1.0, "high": 2.0}, lambda X: np.allclose(X.min(0), -1)),
        ("robust", {"q_low": 10.0, "q_high": 90.0}, lambda X: np.allclose(np.median(X, 0), 0)),
    ],
)
def test_scaling_methods_and_parameters(messy, method, params, check) -> None:
    df, _ = messy
    X = Preprocessor(usable(df, PipelineStep("scaling", method, params))).fit_transform(df).X
    assert check(X)


def test_step_defaults_are_explicit_and_labelled() -> None:
    step = PipelineStep("outliers", "iqr")
    assert step.params == DEFAULT_PARAMS["iqr"]
    assert step.label == "IQR (factor 1.5, remove rows)"
    assert PipelineStep("scaling", "standard").label == "Standard"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "cleaning", "method": "iqr"},
        {"kind": "scaling", "method": "iqr"},
        {"kind": "outliers", "method": "iqr", "params": {"factor": -1}},
        {"kind": "outliers", "method": "iqr", "params": {"window": 3}},
        {"kind": "outliers", "method": "iqr", "params": {"action": "flag"}},
        {"kind": "outliers", "method": "lof", "params": {"contamination": 0.9}},
        {"kind": "outliers", "method": "lof", "params": {"n_neighbors": 1}},
        {"kind": "scaling", "method": "min-max", "params": {"low": 1.0, "high": 0.0}},
        {"kind": "scaling", "method": "robust", "params": {"q_low": 80.0, "q_high": 20.0}},
    ],
)
def test_invalid_steps_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        PipelineStep(**kwargs)


def test_each_step_kind_at_most_once(messy) -> None:
    df, _ = messy
    with pytest.raises(ValueError, match="At most one outliers step"):
        usable(df, PipelineStep("outliers", "iqr"), PipelineStep("outliers", "lof"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "numeric", "role": "bogus"},
        {"kind": "numeric", "missing": "most frequent"},
        {"kind": "categorical", "missing": "median"},
        {"kind": "text"},
        {"kind": "categorical", "encoding": "hash"},
    ],
)
def test_invalid_column_plans_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        ColumnPlan(**kwargs)


def test_invalid_configs_and_inputs_are_rejected(messy) -> None:
    df, _ = messy
    with pytest.raises(ValueError, match="one column"):
        PreprocessingConfig(
            columns={
                "a": ColumnPlan("numeric", role="label"),
                "b": ColumnPlan("numeric", role="label"),
            }
        )
    cfg = usable(df)
    for plan in cfg.columns.values():
        plan.role = "ignore"
    with pytest.raises(ValueError, match="at least one feature"):
        Preprocessor(cfg).fit_transform(df)
    with pytest.raises(ValueError, match="not in the data"):
        Preprocessor(usable(df)).fit_transform(df.drop(columns="x2"))
    cfg = usable(df)
    cfg.columns["x1"].missing = "drop rows"
    with pytest.raises(ValueError, match="left after"):
        Preprocessor(cfg).fit_transform(df.assign(x1=np.nan))


def test_config_round_trips_through_json(messy) -> None:
    df, _ = messy
    cfg = usable(
        df,
        PipelineStep("outliers", "lof", {"n_neighbors": 10}),
        PipelineStep("scaling", "robust"),
    )
    restored = PreprocessingConfig.from_dict(json.loads(cfg.to_json()))
    assert restored == cfg


# -- demo data -------------------------------------------------------------------------------
def test_messy_generator_is_deterministic_and_documented() -> None:
    X, y = generate_dataset("blobs", 100, 3, 3, 1.0, seed=0)
    a, b = make_messy(X, y, seed=5), make_messy(X, y, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["record_id", "x1", "x2", "x3", "segment"]
    assert a["x1"].isna().sum() == 8 and a["segment"].isna().sum() == 4
    np.testing.assert_allclose(a["x3"], X[:, 2])
    np.testing.assert_allclose(a["x2"], X[:, 1] * 1000)
    with pytest.raises(ValueError):
        make_messy(X, y[:-1])
    with pytest.raises(ValueError):
        make_messy(X, y, missing_fraction=2)


def test_read_uploaded_dataframe_keeps_all_columns() -> None:
    from ml2dac.ui.data_generator import read_uploaded_dataframe

    lines = ["num,cat,label"] + [f"{i},{'ab'[i % 2]},{i % 3}" for i in range(12)]
    lines[3] = "inf,a,1"
    df = read_uploaded_dataframe("\n".join(lines).encode())
    assert list(df.columns) == ["num", "cat", "label"]
    assert df["num"].isna().sum() == 1  # inf becomes a missing value, the row stays
    with pytest.raises(ValueError, match="10 rows"):
        read_uploaded_dataframe(b"a\n1\n2\n")
    with pytest.raises(ValueError, match="Too many rows"):
        read_uploaded_dataframe("\n".join(lines).encode(), max_rows=5)
