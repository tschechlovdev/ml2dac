"""Manual, transparent preprocessing of tabular data before ML2DAC.

The user decides every step; nothing is applied silently. :class:`Preprocessor` turns a raw
``pandas.DataFrame`` into a numeric feature matrix and records, for every step, what it did and
how many rows and columns it changed (:class:`StepReport`).

Order of the steps:

1. **Select** columns (role ``feature``; ``ignore``/``label`` columns are dropped).
2. **Missing values**: drop rows or impute (mean / median for numeric, most frequent for
   categorical columns).
3. **Outliers** in numeric columns (IQR rule): keep, clip to the fences or remove rows.
4. **Encode** categorical columns (one-hot or ordinal).
5. **Scale** all features (none, standard, min-max or robust).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

Kind = Literal["numeric", "categorical"]
Role = Literal["feature", "ignore", "label"]

ROLES: tuple[str, ...] = ("feature", "ignore", "label")
NUMERIC_MISSING: tuple[str, ...] = ("median", "mean", "drop rows")
CATEGORICAL_MISSING: tuple[str, ...] = ("most frequent", "drop rows")
ENCODINGS: tuple[str, ...] = ("one-hot", "ordinal")
SCALINGS: tuple[str, ...] = ("standard", "min-max", "robust", "none")
OUTLIER_STRATEGIES: tuple[str, ...] = ("keep", "clip", "remove rows")

#: Categorical columns with more distinct values than this default to ``ignore`` (IDs, free text).
MAX_DEFAULT_CATEGORIES = 20
#: IQR multiplier of the outlier fences (Tukey's rule).
IQR_FACTOR = 1.5


@dataclass
class ColumnPlan:
    """What happens with one input column."""

    kind: Kind
    role: Role = "feature"
    missing: str = "median"
    encoding: str = "one-hot"

    def __post_init__(self) -> None:
        if self.kind not in ("numeric", "categorical"):
            raise ValueError(f"Unknown column kind '{self.kind}'")
        if self.role not in ROLES:
            raise ValueError(f"Unknown role '{self.role}'. Choose from {ROLES}.")
        allowed = NUMERIC_MISSING if self.kind == "numeric" else CATEGORICAL_MISSING
        if self.missing not in allowed:
            raise ValueError(f"Missing-value strategy '{self.missing}' not in {allowed}")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"Unknown encoding '{self.encoding}'. Choose from {ENCODINGS}.")


@dataclass
class PreprocessingConfig:
    """The full, explicit preprocessing plan (serialisable to JSON)."""

    columns: dict[str, ColumnPlan]
    scaling: str = "standard"
    outliers: str = "keep"

    def __post_init__(self) -> None:
        if self.scaling not in SCALINGS:
            raise ValueError(f"Unknown scaling '{self.scaling}'. Choose from {SCALINGS}.")
        if self.outliers not in OUTLIER_STRATEGIES:
            raise ValueError(f"Unknown outlier strategy '{self.outliers}'")
        if sum(p.role == "label" for p in self.columns.values()) > 1:
            raise ValueError("At most one column can be the ground-truth label")

    @property
    def feature_columns(self) -> list[str]:
        return [c for c, p in self.columns.items() if p.role == "feature"]

    @property
    def label_column(self) -> str | None:
        return next((c for c, p in self.columns.items() if p.role == "label"), None)

    def to_dict(self) -> dict:
        return {
            "scaling": self.scaling,
            "outliers": self.outliers,
            "columns": {c: asdict(p) for c, p in self.columns.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> PreprocessingConfig:
        columns = {c: ColumnPlan(**p) for c, p in data["columns"].items()}
        return cls(columns=columns, scaling=data["scaling"], outliers=data["outliers"])


@dataclass
class StepReport:
    """What one preprocessing step did."""

    step: str
    detail: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after

    @property
    def changed(self) -> bool:
        return self.detail != NO_CHANGE


NO_CHANGE = "no change"


@dataclass
class PreprocessingResult:
    """Output of :meth:`Preprocessor.fit_transform`."""

    X: np.ndarray
    feature_names: list[str]
    #: Boolean mask over the input rows that survived preprocessing (to align labels).
    kept_rows: np.ndarray
    #: Ground-truth labels of the kept rows if a ``label`` column was chosen.
    y: np.ndarray | None
    steps: list[StepReport] = field(default_factory=list)
    #: Features after missing-value and outlier handling, before encoding/scaling.
    cleaned: pd.DataFrame | None = None

    @property
    def rows_removed(self) -> int:
        return int((~self.kept_rows).sum())


def column_kind(series: pd.Series) -> Kind:
    """``numeric`` for numbers (not booleans), otherwise ``categorical``."""
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    return "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"


def profile_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: kind, missing values, distinct values and an example value."""
    rows = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        rows.append(
            {
                "column": str(col),
                "kind": column_kind(s),
                "missing": int(s.isna().sum()),
                "missing %": round(100 * float(s.isna().mean()), 1) if len(s) else 0.0,
                "distinct": int(non_null.nunique()),
                "example": str(non_null.iloc[0]) if len(non_null) else "",
            }
        )
    return pd.DataFrame(rows)


def default_config(df: pd.DataFrame, label_column: str | None = None) -> PreprocessingConfig:
    """Suggested starting plan; every choice is shown in the UI and can be changed.

    Numeric columns: median imputation. Categorical columns: most frequent value + one-hot,
    except ID-like columns with many distinct values, which start as ``ignore``.
    Scaling: standard (what ML2DAC used internally before preprocessing was explicit).
    """
    columns: dict[str, ColumnPlan] = {}
    for col in df.columns:
        name = str(col)
        kind = column_kind(df[col])
        if name == label_column:
            columns[name] = ColumnPlan(kind, role="label", missing=_default_missing(kind))
        elif kind == "numeric":
            columns[name] = ColumnPlan(kind, missing="median")
        else:
            many = df[col].nunique(dropna=True) > MAX_DEFAULT_CATEGORIES
            columns[name] = ColumnPlan(
                kind, role="ignore" if many else "feature", missing="most frequent"
            )
    return PreprocessingConfig(columns=columns)


def _default_missing(kind: Kind) -> str:
    return "median" if kind == "numeric" else "most frequent"


class Preprocessor:
    """Apply a :class:`PreprocessingConfig` to a DataFrame and report every step."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def fit_transform(self, df: pd.DataFrame) -> PreprocessingResult:
        cfg = self.config
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        missing_cols = [c for c in cfg.columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not in the data: {missing_cols}")
        features = cfg.feature_columns
        if not features:
            raise ValueError("Select at least one feature column")

        steps: list[StepReport] = []
        n_rows = len(df)
        kept = np.ones(n_rows, dtype=bool)
        label = cfg.label_column

        # 1. select
        data = df[features].copy()
        dropped = [c for c in df.columns if c not in features]
        steps.append(
            StepReport(
                "Select columns",
                f"{len(features)} feature(s); dropped {', '.join(dropped)}"
                if dropped
                else f"all {len(features)} column(s) used as features",
                n_rows,
                n_rows,
                df.shape[1],
                len(features),
            )
        )
        y_raw = df[label] if label is not None else None

        # 2. missing values (rows without a label cannot be evaluated and are dropped, too)
        rows_before = int(kept.sum())
        details = []
        if y_raw is not None and int(y_raw.isna().sum()):
            kept &= y_raw.notna().to_numpy()
            details.append(f"{label} (label): drop {int(y_raw.isna().sum())} row(s)")
        for col in features:
            plan = cfg.columns[col]
            n_missing = int(data.loc[kept, col].isna().sum())
            if n_missing == 0:
                continue
            if plan.missing == "drop rows":
                kept &= data[col].notna().to_numpy()
                details.append(f"{col}: drop {n_missing} row(s)")
            elif plan.missing in ("mean", "median"):
                values = pd.to_numeric(data.loc[kept, col], errors="coerce")
                fill = values.mean() if plan.missing == "mean" else values.median()
                if pd.isna(fill):
                    raise ValueError(f"Column '{col}' has no values to compute the {plan.missing}")
                data[col] = data[col].fillna(fill)
                details.append(f"{col}: {n_missing} filled with {plan.missing} ({fill:.4g})")
            else:  # most frequent
                mode = data.loc[kept, col].mode(dropna=True)
                if mode.empty:
                    raise ValueError(f"Column '{col}' has no values to impute from")
                data[col] = data[col].fillna(mode.iloc[0])
                details.append(f"{col}: {n_missing} filled with '{mode.iloc[0]}'")
        steps.append(
            StepReport(
                "Missing values",
                "; ".join(details) or NO_CHANGE,
                rows_before,
                int(kept.sum()),
                len(features),
                len(features),
            )
        )

        # 3. outliers (numeric features, IQR fences computed on the kept rows)
        numeric = [c for c in features if cfg.columns[c].kind == "numeric"]
        rows_before = int(kept.sum())
        details = []
        if cfg.outliers != "keep" and numeric:
            outlier_rows = np.zeros(n_rows, dtype=bool)
            for col in numeric:
                values = data[col].astype(float)
                q1, q3 = np.nanpercentile(values[kept], [25, 75])
                lo, hi = q1 - IQR_FACTOR * (q3 - q1), q3 + IQR_FACTOR * (q3 - q1)
                mask = kept & ((values < lo) | (values > hi)).to_numpy()
                if not mask.any():
                    continue
                if cfg.outliers == "clip":
                    data[col] = values.clip(lo, hi)
                    n_clipped = int(mask.sum())
                    details.append(f"{col}: {n_clipped} value(s) clipped to [{lo:.4g}, {hi:.4g}]")
                else:
                    outlier_rows |= mask
                    details.append(f"{col}: {int(mask.sum())} outlier(s)")
            if cfg.outliers == "remove rows" and outlier_rows.any():
                kept &= ~outlier_rows
                details.append(f"{int(outlier_rows.sum())} row(s) removed")
        steps.append(
            StepReport(
                "Outliers",
                f"{cfg.outliers} (IQR x{IQR_FACTOR}): " + "; ".join(details)
                if details
                else NO_CHANGE,
                rows_before,
                int(kept.sum()),
                len(features),
                len(features),
            )
        )

        data = data.loc[kept].reset_index(drop=True)
        if len(data) < 10:
            raise ValueError(f"Only {len(data)} row(s) left after preprocessing (need >= 10)")
        cleaned = data.copy()

        # 4. encode
        cols_before = data.shape[1]
        details = []
        parts: list[pd.DataFrame] = []
        for col in features:
            plan = cfg.columns[col]
            if plan.kind == "numeric":
                parts.append(data[[col]].astype(float))
            elif plan.encoding == "one-hot":
                categories = sorted(data[col].astype(str).unique())
                dummies = pd.get_dummies(
                    pd.Categorical(data[col].astype(str), categories=categories), prefix=col
                ).astype(float)
                parts.append(dummies)
                details.append(f"{col}: one-hot -> {dummies.shape[1]} column(s)")
            else:
                categories = sorted(data[col].astype(str).unique())
                codes = pd.Categorical(data[col].astype(str), categories=categories).codes
                parts.append(pd.DataFrame({col: codes.astype(float)}))
                details.append(f"{col}: ordinal 0..{len(categories) - 1}")
        encoded = pd.concat(parts, axis=1)
        steps.append(
            StepReport(
                "Encode categories",
                "; ".join(details) or NO_CHANGE,
                len(data),
                len(data),
                cols_before,
                encoded.shape[1],
            )
        )

        # 5. scale
        X = encoded.to_numpy(dtype=float)
        if cfg.scaling != "none":
            scaler = {
                "standard": StandardScaler(),
                "min-max": MinMaxScaler(),
                "robust": RobustScaler(),
            }[cfg.scaling]
            X = scaler.fit_transform(X)
        if not np.all(np.isfinite(X)):
            raise ValueError("Preprocessing produced non-finite values; check the data")
        steps.append(
            StepReport(
                "Scale",
                f"{cfg.scaling} scaling of all {X.shape[1]} feature(s)"
                if cfg.scaling != "none"
                else NO_CHANGE,
                len(data),
                len(data),
                X.shape[1],
                X.shape[1],
            )
        )

        y = None
        if y_raw is not None:
            y = pd.factorize(y_raw[kept].astype(str))[0]
        return PreprocessingResult(
            X=X,
            feature_names=list(encoded.columns),
            kept_rows=kept,
            y=y,
            steps=steps,
            cleaned=cleaned,
        )
