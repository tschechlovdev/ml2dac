"""Manual, transparent preprocessing of tabular data before ML2DAC.

The user decides every step; by default **nothing** is applied. A configuration has two parts:

1. **Column plan** (always first): which columns are features, how missing values are handled
   and how categorical columns are encoded. Result: a numeric feature matrix (stage
   ``Columns``).
2. **Pipeline steps** in a user-defined order, each optional and at most once per kind:
   outlier handling (IQR, z-score, Isolation Forest, LOF) and scaling (standard, min-max,
   robust), each with its own parameters.

:class:`Preprocessor` returns the data after **every stage** (so results can be compared stage
by stage) and a :class:`StepReport` per operation that says how many rows and columns it
changed. Rows are never removed silently.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

Kind = Literal["numeric", "categorical"]
Role = Literal["feature", "ignore", "label"]

ROLES: tuple[str, ...] = ("feature", "ignore", "label")
NUMERIC_MISSING: tuple[str, ...] = ("none", "median", "mean", "drop rows")
CATEGORICAL_MISSING: tuple[str, ...] = ("none", "most frequent", "drop rows")
ENCODINGS: tuple[str, ...] = ("one-hot", "ordinal")

STEP_KINDS: tuple[str, ...] = ("outliers", "scaling")
OUTLIER_METHODS: tuple[str, ...] = ("iqr", "z-score", "isolation forest", "lof")
SCALING_METHODS: tuple[str, ...] = ("standard", "min-max", "robust")
#: Univariate methods can clip values; multivariate methods can only remove rows.
CLIPPING_METHODS: tuple[str, ...] = ("iqr", "z-score")
OUTLIER_ACTIONS: tuple[str, ...] = ("remove rows", "clip")

#: Parameters (with defaults) per method. Every parameter is shown and editable in the UI.
DEFAULT_PARAMS: dict[str, dict[str, object]] = {
    "iqr": {"factor": 1.5, "action": "remove rows"},
    "z-score": {"threshold": 3.0, "action": "remove rows"},
    "isolation forest": {"contamination": 0.05},
    "lof": {"n_neighbors": 20, "contamination": 0.05},
    "standard": {},
    "min-max": {"low": 0.0, "high": 1.0},
    "robust": {"q_low": 25.0, "q_high": 75.0},
}

#: Fewer rows than this after a step make clustering meaningless.
MIN_ROWS = 10
NO_CHANGE = "no change"


@dataclass
class ColumnPlan:
    """What happens with one input column."""

    kind: Kind
    role: Role = "feature"
    missing: str = "none"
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
class PipelineStep:
    """One optional step after the column plan: outlier handling or scaling."""

    kind: str
    method: str
    params: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        methods = {"outliers": OUTLIER_METHODS, "scaling": SCALING_METHODS}
        if self.kind not in methods:
            raise ValueError(f"Unknown step kind '{self.kind}'. Choose from {STEP_KINDS}.")
        if self.method not in methods[self.kind]:
            raise ValueError(f"Unknown {self.kind} method '{self.method}'")
        unknown = set(self.params) - set(DEFAULT_PARAMS[self.method])
        if unknown:
            raise ValueError(f"Unknown parameter(s) for {self.method}: {sorted(unknown)}")
        self.params = {**DEFAULT_PARAMS[self.method], **self.params}
        self._validate()

    def _validate(self) -> None:
        p = self.params
        if "action" in p and p["action"] not in OUTLIER_ACTIONS:
            raise ValueError(f"Unknown outlier action '{p['action']}'")
        checks = {
            "factor": lambda v: v > 0,
            "threshold": lambda v: v > 0,
            "contamination": lambda v: 0 < v <= 0.5,
            "n_neighbors": lambda v: int(v) == v and v >= 2,
        }
        for name, ok in checks.items():
            if name in p and not ok(float(p[name])):
                raise ValueError(f"Invalid value for {name}: {p[name]}")
        if self.method == "min-max" and not float(p["low"]) < float(p["high"]):
            raise ValueError("min-max: low must be smaller than high")
        if self.method == "robust" and not 0 <= float(p["q_low"]) < float(p["q_high"]) <= 100:
            raise ValueError("robust: need 0 <= q_low < q_high <= 100")

    @property
    def label(self) -> str:
        """Short human-readable description, e.g. ``IQR (factor 1.5, remove rows)``."""
        name = {"iqr": "IQR", "lof": "LOF"}.get(self.method, self.method.capitalize())
        args = ", ".join(
            str(v) if k == "action" else f"{k.replace('_', ' ')} {v}"
            for k, v in self.params.items()
        )
        return f"{name} ({args})" if args else name


@dataclass
class PreprocessingConfig:
    """The full, explicit preprocessing plan (serialisable to JSON)."""

    columns: dict[str, ColumnPlan]
    steps: list[PipelineStep] = field(default_factory=list)

    def __post_init__(self) -> None:
        kinds = [s.kind for s in self.steps]
        for kind in STEP_KINDS:
            if kinds.count(kind) > 1:
                raise ValueError(f"At most one {kind} step per pipeline")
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
            "columns": {c: asdict(p) for c, p in self.columns.items()},
            "steps": [asdict(s) for s in self.steps],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> PreprocessingConfig:
        columns = {c: ColumnPlan(**p) for c, p in data["columns"].items()}
        steps = [PipelineStep(**s) for s in data.get("steps", [])]
        return cls(columns=columns, steps=steps)


@dataclass
class StepReport:
    """What one operation did."""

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


@dataclass
class Stage:
    """The data after one stage (column plan or a pipeline step)."""

    name: str
    X: np.ndarray
    feature_names: list[str]
    #: Boolean mask over the input rows that are still present after this stage.
    kept_rows: np.ndarray


@dataclass
class PreprocessingResult:
    """Output of :meth:`Preprocessor.fit_transform`."""

    stages: list[Stage]
    steps: list[StepReport]
    #: Ground-truth label codes for **all** input rows if a label column was chosen.
    labels_all: np.ndarray | None = None
    #: Features after missing-value handling, before encoding (for before/after plots).
    cleaned: pd.DataFrame | None = None

    @property
    def final(self) -> Stage:
        return self.stages[-1]

    @property
    def X(self) -> np.ndarray:
        return self.final.X

    @property
    def feature_names(self) -> list[str]:
        return self.final.feature_names

    @property
    def kept_rows(self) -> np.ndarray:
        return self.final.kept_rows

    @property
    def y(self) -> np.ndarray | None:
        return None if self.labels_all is None else self.labels_all[self.kept_rows]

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
    """The starting plan: **no preprocessing**.

    Numeric columns are features as they are, categorical columns are ignored (they need an
    encoding to be used), missing values are not handled and no pipeline steps are added.
    Every choice is visible in the UI and can be changed.
    """
    columns: dict[str, ColumnPlan] = {}
    for col in df.columns:
        name = str(col)
        kind = column_kind(df[col])
        if name == label_column:
            columns[name] = ColumnPlan(kind, role="label")
        else:
            columns[name] = ColumnPlan(kind, role="feature" if kind == "numeric" else "ignore")
    return PreprocessingConfig(columns=columns)


class Preprocessor:
    """Apply a :class:`PreprocessingConfig` to a DataFrame and report every operation."""

    def __init__(self, config: PreprocessingConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed

    def fit_transform(self, df: pd.DataFrame) -> PreprocessingResult:
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        reports: list[StepReport] = []
        X, names, is_numeric, kept, cleaned, labels_all = self._apply_columns(df, reports)
        stages = [Stage("Columns", X, names, kept.copy())]
        for step in self.config.steps:
            rows_before, cols = len(X), X.shape[1]
            if step.kind == "outliers":
                X, kept, detail = self._outliers(step, X, is_numeric, kept)
            else:
                X, detail = self._scale(step, X)
            _check_rows(len(X), step.label)
            if not np.all(np.isfinite(X)):
                raise ValueError(f"{step.label} produced non-finite values; check the data")
            title = f"{step.kind.capitalize()} · {step.label}"
            reports.append(StepReport(title, detail, rows_before, len(X), cols, X.shape[1]))
            stages.append(Stage(title, X, list(names), kept.copy()))
        return PreprocessingResult(stages, reports, labels_all, cleaned)

    # -- column plan -------------------------------------------------------------------------
    def _apply_columns(self, df: pd.DataFrame, reports: list[StepReport]):
        cfg = self.config
        missing_cols = [c for c in cfg.columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not in the data: {missing_cols}")
        features = cfg.feature_columns
        if not features:
            raise ValueError("Select at least one feature column (role 'feature')")
        n_rows = len(df)
        kept = np.ones(n_rows, dtype=bool)
        label = cfg.label_column

        dropped = [c for c in df.columns if c not in features]
        reports.append(
            StepReport(
                "Select columns",
                f"{len(features)} feature(s); not used: {', '.join(dropped)}"
                if dropped
                else NO_CHANGE,
                n_rows,
                n_rows,
                df.shape[1],
                len(features),
            )
        )

        data = df[features].copy()
        unhandled = [
            f"{c} ({int(data[c].isna().sum())})"
            for c in features
            if cfg.columns[c].missing == "none" and data[c].isna().any()
        ]
        if unhandled:
            raise ValueError(
                "Missing values in feature column(s) "
                + ", ".join(unhandled)
                + ": choose how to handle them in the column plan, or ignore the column "
                "(clustering needs complete data)."
            )
        details = []
        labels_all = None
        if label is not None:
            y_raw = df[label]
            if y_raw.isna().any():
                kept &= y_raw.notna().to_numpy()
                details.append(f"{label} (label): drop {int(y_raw.isna().sum())} row(s)")
            labels_all = np.full(n_rows, -1, dtype=int)
            labels_all[kept] = pd.factorize(y_raw[kept].astype(str))[0]
        for col in features:
            plan = cfg.columns[col]
            n_missing = int(data.loc[kept, col].isna().sum())
            if n_missing == 0 or plan.missing == "none":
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
        reports.append(
            StepReport(
                "Missing values",
                "; ".join(details) or NO_CHANGE,
                n_rows,
                int(kept.sum()),
                len(features),
                len(features),
            )
        )
        data = data.loc[kept].reset_index(drop=True)
        _check_rows(len(data), "the column plan")
        cleaned = data.copy()

        parts: list[pd.DataFrame] = []
        is_numeric: list[bool] = []
        details = []
        for col in features:
            plan = cfg.columns[col]
            if plan.kind == "numeric":
                parts.append(data[[col]].astype(float))
                is_numeric.append(True)
                continue
            categories = sorted(data[col].astype(str).unique())
            values = pd.Categorical(data[col].astype(str), categories=categories)
            if plan.encoding == "one-hot":
                dummies = pd.get_dummies(values, prefix=col).astype(float)
                parts.append(dummies)
                is_numeric.extend([False] * dummies.shape[1])
                details.append(f"{col}: one-hot -> {dummies.shape[1]} column(s)")
            else:
                parts.append(pd.DataFrame({col: values.codes.astype(float)}))
                is_numeric.append(False)
                details.append(f"{col}: ordinal 0..{len(categories) - 1}")
        encoded = pd.concat(parts, axis=1)
        reports.append(
            StepReport(
                "Encode categories",
                "; ".join(details) or NO_CHANGE,
                len(data),
                len(data),
                len(features),
                encoded.shape[1],
            )
        )
        X = encoded.to_numpy(dtype=float)
        if not np.all(np.isfinite(X)):
            raise ValueError("The data contains non-finite values; check the column plan")
        return X, list(encoded.columns), np.array(is_numeric), kept, cleaned, labels_all

    # -- pipeline steps ----------------------------------------------------------------------
    def _outliers(
        self, step: PipelineStep, X: np.ndarray, is_numeric: np.ndarray, kept: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, str]:
        p = step.params
        if step.method in CLIPPING_METHODS:
            # univariate: numeric input columns only (encoded categories are left alone)
            cols = np.flatnonzero(is_numeric)
            if not len(cols):
                return X, kept, NO_CHANGE
            sub = X[:, cols]
            if step.method == "iqr":
                q1, q3 = np.percentile(sub, [25, 75], axis=0)
                lo, hi = q1 - p["factor"] * (q3 - q1), q3 + p["factor"] * (q3 - q1)
            else:
                mean, std = sub.mean(axis=0), sub.std(axis=0)
                lo, hi = mean - p["threshold"] * std, mean + p["threshold"] * std
            outside = (sub < lo) | (sub > hi)
            if p["action"] == "clip":
                X = X.copy()
                X[:, cols] = np.clip(sub, lo, hi)
                n = int(outside.sum())
                return X, kept, f"{n} value(s) clipped" if n else NO_CHANGE
            mask = outside.any(axis=1)
        elif step.method == "isolation forest":
            model = IsolationForest(contamination=p["contamination"], random_state=self.seed)
            mask = model.fit_predict(X) == -1
        else:  # lof
            n_neighbors = min(int(p["n_neighbors"]), len(X) - 1)
            model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=p["contamination"])
            mask = model.fit_predict(X) == -1
        if not mask.any():
            return X, kept, NO_CHANGE
        kept = kept.copy()
        kept[np.flatnonzero(kept)[mask]] = False
        return X[~mask], kept, f"{int(mask.sum())} outlier row(s) removed"

    @staticmethod
    def _scale(step: PipelineStep, X: np.ndarray) -> tuple[np.ndarray, str]:
        p = step.params
        if step.method == "standard":
            scaler = StandardScaler()
        elif step.method == "min-max":
            scaler = MinMaxScaler(feature_range=(float(p["low"]), float(p["high"])))
        else:
            scaler = RobustScaler(quantile_range=(float(p["q_low"]), float(p["q_high"])))
        return scaler.fit_transform(X), f"{X.shape[1]} feature(s) scaled"


def _check_rows(n: int, where: str) -> None:
    if n < MIN_ROWS:
        raise ValueError(f"Only {n} row(s) left after {where} (need >= {MIN_ROWS})")
