"""Manual, transparent preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml2dac.preprocessing import (
    ColumnPlan,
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


def _steps(result) -> dict[str, object]:
    return {s.step.split(" (")[0]: s for s in result.steps}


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


def test_default_plan_is_explicit_and_ignores_id_columns(messy) -> None:
    df, _ = messy
    cfg = default_config(df)
    assert cfg.columns["record_id"].role == "ignore"  # too many distinct values
    assert cfg.columns["segment"].role == "feature"
    assert cfg.columns["x1"].missing == "median"
    assert cfg.scaling == "standard" and cfg.outliers == "keep"
    assert cfg.feature_columns == ["x1", "x2", "segment"]


def test_default_pipeline_imputes_encodes_and_scales(messy) -> None:
    df, _ = messy
    result = Preprocessor(default_config(df)).fit_transform(df)
    assert result.X.shape == (len(df), 2 + df["segment"].nunique())
    assert np.all(np.isfinite(result.X))
    assert result.rows_removed == 0 and result.kept_rows.all()
    assert result.feature_names[:2] == ["x1", "x2"]
    assert all(name.startswith("segment_") for name in result.feature_names[2:])
    np.testing.assert_allclose(result.X.mean(axis=0), 0, atol=1e-9)
    steps = _steps(result)
    assert "record_id" in steps["Select columns"].detail
    assert "x1:" in steps["Missing values"].detail and "segment:" in steps["Missing values"].detail
    assert steps["Encode categories"].columns_after == result.X.shape[1]


def test_every_removed_row_is_reported(messy) -> None:
    df, y = messy
    cfg = default_config(df)
    cfg.columns["x1"].missing = "drop rows"
    cfg.outliers = "remove rows"
    result = Preprocessor(cfg).fit_transform(df)
    steps = _steps(result)
    removed_by_steps = sum(s.rows_removed for s in result.steps)
    assert result.rows_removed == removed_by_steps > 0
    assert steps["Missing values"].rows_removed == int(df["x1"].isna().sum())
    assert steps["Outliers"].rows_removed > 0
    assert len(result.X) == int(result.kept_rows.sum())
    # labels can be aligned with the kept rows
    assert len(y[result.kept_rows]) == len(result.X)


def test_clipping_keeps_rows_and_bounds_values(messy) -> None:
    df, _ = messy
    cfg = default_config(df)
    cfg.outliers = "clip"
    cfg.scaling = "none"
    result = Preprocessor(cfg).fit_transform(df)
    assert result.rows_removed == 0
    assert "clipped" in _steps(result)["Outliers"].detail
    assert result.X[:, 0].max() < np.nanmax(df["x1"])


def test_scaling_options(messy) -> None:
    df, _ = messy
    cfg = default_config(df)
    cfg.scaling = "none"
    raw = Preprocessor(cfg).fit_transform(df).X
    assert raw[:, 1].std() > 100  # x2 is in a different unit
    cfg.scaling = "min-max"
    scaled = Preprocessor(cfg).fit_transform(df).X
    assert scaled.min() == pytest.approx(0) and scaled.max() == pytest.approx(1)
    cfg.scaling = "robust"
    robust = Preprocessor(cfg).fit_transform(df).X
    assert np.median(robust[:, 1]) == pytest.approx(0, abs=1e-9)


def test_ordinal_encoding_and_mean_imputation() -> None:
    df = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0] * 5, "c": ["lo", "hi", "mid"] * 5, "y": [0, 1, 2] * 5}
    )
    cfg = default_config(df, label_column="y")
    cfg.columns["a"].missing = "mean"
    cfg.columns["c"].encoding = "ordinal"
    cfg.scaling = "none"
    result = Preprocessor(cfg).fit_transform(df)
    assert result.feature_names == ["a", "c"]
    assert set(result.X[:, 0]) == {1.0, 2.0, 3.0}  # NaN -> mean 2.0
    assert set(result.X[:, 1]) == {0.0, 1.0, 2.0}  # hi, lo, mid
    np.testing.assert_array_equal(result.y, [0, 1, 2] * 5)


def test_label_column_is_excluded_and_unlabelled_rows_are_reported() -> None:
    df = pd.DataFrame({"a": np.arange(20.0), "label": ["x", "y"] * 9 + [None, None]})
    cfg = default_config(df, label_column="label")
    assert cfg.label_column == "label" and cfg.feature_columns == ["a"]
    result = Preprocessor(cfg).fit_transform(df)
    assert result.X.shape == (18, 1) and len(result.y) == 18
    assert "label (label): drop 2" in _steps(result)["Missing values"].detail


def test_config_round_trips_through_json(messy) -> None:
    import json

    df, _ = messy
    cfg = default_config(df)
    cfg.scaling = "robust"
    restored = PreprocessingConfig.from_dict(json.loads(cfg.to_json()))
    assert restored == cfg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "numeric", "role": "bogus"},
        {"kind": "numeric", "missing": "most frequent"},
        {"kind": "categorical", "missing": "median"},
        {"kind": "text"},
        {"kind": "categorical", "missing": "most frequent", "encoding": "hash"},
    ],
)
def test_invalid_column_plans_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        ColumnPlan(**kwargs)


def test_invalid_configs_and_inputs_are_rejected(messy) -> None:
    df, _ = messy
    with pytest.raises(ValueError, match="scaling"):
        PreprocessingConfig(columns={}, scaling="log")
    with pytest.raises(ValueError, match="one column"):
        PreprocessingConfig(
            columns={
                "a": ColumnPlan("numeric", role="label"),
                "b": ColumnPlan("numeric", role="label"),
            }
        )
    cfg = default_config(df)
    for plan in cfg.columns.values():
        plan.role = "ignore"
    with pytest.raises(ValueError, match="at least one feature"):
        Preprocessor(cfg).fit_transform(df)
    with pytest.raises(ValueError, match="not in the data"):
        Preprocessor(default_config(df)).fit_transform(df.drop(columns="x2"))
    cfg = default_config(df)
    cfg.columns["x1"].missing = "drop rows"
    with pytest.raises(ValueError, match="left after preprocessing"):
        Preprocessor(cfg).fit_transform(df.assign(x1=np.nan))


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
