"""Stateful ML2DAC service behind the MCP server (no MCP dependency, testable on its own).

An agent works with IDs: ``load_dataset`` returns a ``dataset_id``, ``preprocess`` a
``pipeline_id`` and ``run_ml2dac`` a ``run_id``. Results are small JSON-serialisable summaries;
raw data never leaves the process except for a tiny sample in the profile.

Security: files are only read below an allowed root directory (``ML2DAC_MCP_DATA_DIR`` or the
working directory), only ``.csv`` files, with size and row limits; no network access, no
deserialisation of anything but CSV.
"""

from __future__ import annotations

import os
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import datasets as sk_datasets
from sklearn.metrics import adjusted_rand_score

from ml2dac.experiments import MODES, evaluate_stages, top_configs
from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, explain_meta_learning
from ml2dac.preprocessing import (
    ColumnPlan,
    PipelineStep,
    PreprocessingConfig,
    PreprocessingResult,
    Preprocessor,
    default_config,
    profile_dataframe,
)
from ml2dac.ui.data_generator import (
    GENERATORS,
    MESSY_DESCRIPTION,
    generate_dataset,
    make_messy,
    read_uploaded_dataframe,
)
from ml2dac.utils.datasets import load_zoo

DATA_DIR_ENV = "ML2DAC_MCP_DATA_DIR"
MAX_FILE_BYTES = 50 * 1024 * 1024  # same as the UI upload limit
MAX_ROWS = 100_000
MAX_ITEMS = 20  # per kind (datasets, pipelines, runs); the oldest is evicted
SAMPLE_ROWS = 3
MAX_SUMMARY_FEATURES = 20

#: Small real-world example datasets bundled with scikit-learn or ml2dac (UCI, CC BY 4.0). The class
#: labels are used only as ground truth for ARI, never as a feature.
EXAMPLES: dict[str, tuple[str, Any]] = {
    "iris": ("Iris (UCI, via scikit-learn)", sk_datasets.load_iris),
    "wine": ("Wine (UCI, via scikit-learn)", sk_datasets.load_wine),
    "breast_cancer": (
        "Breast Cancer Wisconsin Diagnostic / WDBC (UCI, via scikit-learn)",
        sk_datasets.load_breast_cancer,
    ),
    "zoo": ("Zoo (UCI, shipped with ml2dac)", load_zoo),
}

GUIDE = """\
# Analysing a dataset with ML2DAC (MCP)

ML2DAC is AutoML for clustering without labels: meta-learning predicts a cluster validity
index (CVI) and warmstart configurations, then an optimizer searches algorithm and
hyperparameters.

## Recommended workflow
1. `load_dataset` (CSV below the allowed directory, a generator, or a built-in example:
   iris, wine, breast_cancer) -> inspect the profile:
   column kinds, missing values, distinct values.
2. `preprocess` with an explicit plan. Default = no preprocessing: numeric columns as they
   are, categorical columns ignored, missing values NOT handled (an error tells you which
   columns need a strategy). Add steps (outliers, scaling) in the order you want.
3. `explain_meta_learning` per stage: predicted CVI, nearest meta-datasets and the
   out-of-distribution flag. If a stage is out of distribution, the CVI prediction and the
   warmstarts are unreliable: try outlier handling or check the columns.
4. `run_ml2dac` on the final stage, then `compare_stages` (mode "apply" = same
   configurations on every stage, "rerun" = new ML2DAC run per stage).
5. `get_cluster_summary` to describe the clusters in the original units.

## Pitfalls
- CVI scores are only comparable within a stage (different feature spaces). Compare stages
  with ARI if ground truth exists, otherwise by inspecting the clusters.
- A higher CVI does not always mean a better clustering (e.g. scaling can raise the
  silhouette while ARI drops). Report both when labels are known.
- Meta-features are computed on a standardised copy, so scaling steps do not change the
  meta-learning; column plan and outlier handling do.
- Configurations found on one stage may be meaningless on another (e.g. DBSCAN's eps depends
  on the scale); prefer "rerun" for a fair comparison.
- Watch the noise fraction of density-based results.
"""


def _jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalars and containers to plain JSON types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if not np.isfinite(value) else round(value, 6)
    return value


@dataclass
class _Dataset:
    df: pd.DataFrame
    description: str
    y: np.ndarray | None = None  # generator ground truth, aligned with df rows
    label_column: str | None = None


@dataclass
class _Pipeline:
    dataset_id: str
    config: PreprocessingConfig
    result: PreprocessingResult


@dataclass
class _Run:
    pipeline_id: str
    result: Any  # ML2DACResult
    settings: dict = field(default_factory=dict)


class _Store(OrderedDict):
    """Bounded insertion-ordered store; evicts the oldest entry."""

    def __init__(self, kind: str, max_items: int) -> None:
        super().__init__()
        self.kind = kind
        self.max_items = max_items

    def add(self, item: Any) -> str:
        key = f"{self.kind}-{uuid.uuid4().hex[:8]}"
        self[key] = item
        while len(self) > self.max_items:
            self.popitem(last=False)
        return key

    def get_item(self, key: str) -> Any:
        if key not in self:
            known = ", ".join(self) or "none"
            raise ValueError(f"Unknown {self.kind} id '{key}' (known: {known})")
        return self[key]


class ML2DACService:
    """All operations the MCP server exposes, with an in-memory session store."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        mkr: MetaKnowledgeRepository | None = None,
        max_items: int = MAX_ITEMS,
    ) -> None:
        root = data_dir if data_dir is not None else os.environ.get(DATA_DIR_ENV) or Path.cwd()
        self.data_dir = Path(root).resolve()
        self._mkr = mkr
        self.datasets = _Store("dataset", max_items)
        self.pipelines = _Store("pipeline", max_items)
        self.runs = _Store("run", max_items)

    @property
    def mkr(self) -> MetaKnowledgeRepository:
        if self._mkr is None:
            self._mkr = MetaKnowledgeRepository.default()
        return self._mkr

    # -- data --------------------------------------------------------------------------------
    def _safe_path(self, path: str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.data_dir / candidate
        resolved = candidate.resolve()  # follows symlinks, so links out of the root fail
        if not resolved.is_relative_to(self.data_dir):
            raise ValueError(f"Access denied: '{path}' is outside the allowed directory")
        if resolved.suffix.lower() != ".csv":
            raise ValueError("Only .csv files can be loaded")
        if not resolved.is_file():
            raise ValueError(f"File not found: '{path}'")
        if resolved.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File too large (limit {MAX_FILE_BYTES // 2**20} MB)")
        return resolved

    def load_dataset(
        self,
        path: str | None = None,
        generator: str | None = None,
        n_samples: int = 300,
        n_features: int = 2,
        n_clusters: int = 3,
        noise: float = 1.0,
        seed: int = 0,
        messy: bool = False,
        label_column: str | None = None,
        example: str | None = None,
    ) -> dict:
        if sum(x is not None for x in (path, generator, example)) != 1:
            raise ValueError("Pass either 'path' (CSV file), 'generator' or 'example'")
        if example is not None:
            if example not in EXAMPLES:
                raise ValueError(f"Unknown example '{example}'. Choose from {list(EXAMPLES)}")
            description, loader = EXAMPLES[example]
            bunch = loader()
            df = pd.DataFrame(bunch.data, columns=[str(c) for c in bunch.feature_names])
            dataset = _Dataset(df, description, y=np.asarray(bunch.target))
        elif path is not None:
            file = self._safe_path(path)
            df = read_uploaded_dataframe(file.read_bytes(), max_rows=MAX_ROWS)
            if label_column is not None and label_column not in df.columns:
                raise ValueError(f"Label column '{label_column}' not in the data")
            dataset = _Dataset(df, file.name, label_column=label_column)
        else:
            if generator not in GENERATORS:
                raise ValueError(f"Unknown generator '{generator}'. Choose from {list(GENERATORS)}")
            X, y = generate_dataset(generator, n_samples, n_features, n_clusters, noise, seed)
            if messy:
                df = make_messy(X, y, seed=seed)
            else:
                df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(X.shape[1])])
            description = f"{GENERATORS[generator].label} (n={len(df)}){' messy' if messy else ''}"
            dataset = _Dataset(df, description, y=np.asarray(y))
        dataset_id = self.datasets.add(dataset)
        result = {"dataset_id": dataset_id, **self.profile_dataset(dataset_id)}
        if messy:
            result["injected_problems"] = MESSY_DESCRIPTION
        return result

    def profile_dataset(self, dataset_id: str) -> dict:
        ds: _Dataset = self.datasets.get_item(dataset_id)
        sample = ds.df.head(SAMPLE_ROWS).astype(str).to_dict(orient="records")
        return _jsonable(
            {
                "description": ds.description,
                "n_rows": len(ds.df),
                "n_columns": ds.df.shape[1],
                "columns": profile_dataframe(ds.df).to_dict(orient="records"),
                "sample_rows": sample,
                "ground_truth": "known labels (generator or example classes)"
                if ds.y is not None
                else (f"column '{ds.label_column}'" if ds.label_column else "none"),
                "default_plan": default_config(ds.df, ds.label_column).to_dict(),
            }
        )

    # -- preprocessing -----------------------------------------------------------------------
    def _config(self, ds: _Dataset, plan: dict | None) -> PreprocessingConfig:
        base = default_config(ds.df, ds.label_column)
        plan = plan or {}
        unknown_keys = set(plan) - {"columns", "steps"}
        if unknown_keys:
            raise ValueError(f"Unknown plan keys {sorted(unknown_keys)}; use 'columns', 'steps'")
        columns = dict(base.columns)
        for name, overrides in (plan.get("columns") or {}).items():
            if name not in columns:
                raise ValueError(f"Column '{name}' not in the data")
            current = columns[name]
            extra = set(overrides) - {"role", "missing", "encoding", "kind"}
            if extra:
                raise ValueError(f"Unknown column settings {sorted(extra)} for '{name}'")
            columns[name] = ColumnPlan(
                kind=current.kind,
                role=overrides.get("role", current.role),
                missing=overrides.get("missing", current.missing),
                encoding=overrides.get("encoding", current.encoding),
            )
        steps = [PipelineStep(**step) for step in plan.get("steps") or []]
        return PreprocessingConfig(columns=columns, steps=steps)

    def preprocess(self, dataset_id: str, plan: dict | None = None) -> dict:
        ds: _Dataset = self.datasets.get_item(dataset_id)
        config = self._config(ds, plan)
        result = Preprocessor(config).fit_transform(ds.df)
        pipeline_id = self.pipelines.add(_Pipeline(dataset_id, config, result))
        return _jsonable(
            {
                "pipeline_id": pipeline_id,
                "plan": config.to_dict(),
                "stages": [
                    {
                        "index": i,
                        "name": s.name,
                        "n_rows": int(len(s.X)),
                        "n_features": int(s.X.shape[1]),
                        "feature_names": s.feature_names[:MAX_SUMMARY_FEATURES],
                    }
                    for i, s in enumerate(result.stages)
                ],
                "steps": [
                    {
                        "step": r.step,
                        "detail": r.detail,
                        "rows_removed": r.rows_removed,
                        "columns_before": r.columns_before,
                        "columns_after": r.columns_after,
                    }
                    for r in result.steps
                ],
                "rows_removed_total": result.rows_removed,
            }
        )

    def _stage(self, pipeline: _Pipeline, stage: int | str | None):
        stages = pipeline.result.stages
        if stage is None:
            return stages[-1]
        if isinstance(stage, int) or (isinstance(stage, str) and stage.lstrip("-").isdigit()):
            index = int(stage)
            if not -len(stages) <= index < len(stages):
                raise ValueError(f"Stage index {index} out of range (0..{len(stages) - 1})")
            return stages[index]
        for s in stages:
            if s.name == stage or s.name.split(" · ")[0].lower() == str(stage).lower():
                return s
        raise ValueError(f"Unknown stage '{stage}'. Stages: {[s.name for s in stages]}")

    def _labels(self, pipeline: _Pipeline, kept_rows: np.ndarray) -> np.ndarray | None:
        ds: _Dataset = self.datasets.get_item(pipeline.dataset_id)
        if ds.y is not None:
            return ds.y[kept_rows]
        if pipeline.result.labels_all is not None:
            return pipeline.result.labels_all[kept_rows]
        return None

    def explain_meta_learning(self, pipeline_id: str, stage: int | str | None = None) -> dict:
        pipeline: _Pipeline = self.pipelines.get_item(pipeline_id)
        s = self._stage(pipeline, stage)
        view = explain_meta_learning(s.X, self.mkr)
        top = sorted(view.cvi_probabilities.items(), key=lambda kv: kv[1], reverse=True)
        return _jsonable(
            {
                "stage": s.name,
                "predicted_cvi": view.cvi,
                "cvi_probabilities": dict(top),
                "nearest_meta_datasets": [{"name": n, "distance": d} for n, d in view.neighbours],
                "reference_distance": view.reference_distance,
                "out_of_distribution": view.out_of_distribution,
                "note": "Out of distribution: CVI prediction and warmstarts are unreliable."
                if view.out_of_distribution
                else "Within the meta-knowledge.",
            }
        )

    # -- AutoML ------------------------------------------------------------------------------
    def run_ml2dac(
        self,
        pipeline_id: str,
        n_trials: int = 30,
        n_warmstarts: int = 5,
        cvi: str = "auto",
        algorithms: list[str] | None = None,
        max_clusters: int = 12,
        seed: int = 0,
        optimizer: str = "optuna",
    ) -> dict:
        if not 1 <= n_trials <= 500:
            raise ValueError("n_trials must be between 1 and 500")
        pipeline: _Pipeline = self.pipelines.get_item(pipeline_id)
        final = pipeline.result.final
        settings = {
            "n_trials": n_trials,
            "n_warmstarts": n_warmstarts,
            "cvi": cvi,
            "algorithms": algorithms,
            "max_clusters": max_clusters,
            "seed": seed,
            "optimizer": optimizer,
        }
        result = ML2DAC(self.mkr, optimizer=optimizer, seed=seed, normalize=False).fit(
            final.X,
            n_trials=n_trials,
            n_warmstarts=n_warmstarts,
            cvi=cvi,
            algorithms=algorithms,
            max_clusters=max_clusters,
        )
        run_id = self.runs.add(_Run(pipeline_id, result, settings))
        labels = result.labels
        y = self._labels(pipeline, final.kept_rows)
        scores = {}
        for t in result.optimization.trials:
            if t.valid:
                key = str(t.config)
                scores[key] = max(scores.get(key, -np.inf), t.score)
        top = [
            {"rank": i, "config": c, "score": scores.get(str(c))}
            for i, c in enumerate(top_configs(result, 3), start=1)
        ]
        return _jsonable(
            {
                "run_id": run_id,
                "stage": final.name,
                "cvi": result.cvi,
                "cvi_predicted": result.cvi_predicted,
                "best_config": result.best_config,
                "best_score": result.best_score,
                "n_clusters": int(len(np.unique(labels[labels != -1]))),
                "noise_fraction": float(np.mean(labels == -1)),
                "ari": None if y is None else float(adjusted_rand_score(y, labels)),
                "top_configs": top,
                "warmstart_sources": result.similar_datasets,
                "runtime_seconds": result.optimization.elapsed,
                "n_trials": len(result.optimization.trials),
            }
        )

    def compare_stages(self, run_id: str, mode: str = "rerun", k: int = 1) -> dict:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")
        run: _Run = self.runs.get_item(run_id)
        pipeline: _Pipeline = self.pipelines.get_item(run.pipeline_id)
        stages = pipeline.result.stages
        s = run.settings
        outcomes = evaluate_stages(
            stages,
            mode,
            run.result,
            k=k,
            y_per_stage=[self._labels(pipeline, st.kept_rows) for st in stages],
            mkr=self.mkr,
            max_clusters=s["max_clusters"],
            algorithms=s["algorithms"],
            optimizer=s["optimizer"],
            seed=s["seed"],
            n_trials=s["n_trials"],
            n_warmstarts=s["n_warmstarts"],
            cvi=s["cvi"],
        )
        return _jsonable(
            {
                "mode": mode,
                "rows": [
                    {
                        "stage": o.stage,
                        "rank": o.rank,
                        "algorithm": o.config["algorithm"],
                        "params": o.config["params"],
                        "cvi": o.cvi,
                        "score": o.score if o.valid else None,
                        "clusters": o.n_clusters,
                        "noise_fraction": float(np.mean(o.labels == -1)),
                        "ari": o.ari,
                    }
                    for o in outcomes
                ],
                "note": "CVI scores are only comparable within a stage; ARI across stages.",
            }
        )

    def get_cluster_summary(self, run_id: str) -> dict:
        run: _Run = self.runs.get_item(run_id)
        pipeline: _Pipeline = self.pipelines.get_item(run.pipeline_id)
        ds: _Dataset = self.datasets.get_item(pipeline.dataset_id)
        kept = pipeline.result.final.kept_rows
        labels = run.result.labels
        features = [
            c
            for c in pipeline.config.feature_columns
            if pipeline.config.columns[c].kind == "numeric"
        ][:MAX_SUMMARY_FEATURES]
        original = ds.df.loc[kept, features].reset_index(drop=True)
        original = original.apply(pd.to_numeric, errors="coerce")
        clusters = []
        for label in sorted(np.unique(labels)):
            mask = labels == label
            means = original[mask].mean(numeric_only=True).to_dict()
            clusters.append(
                {
                    "cluster": "noise" if label == -1 else int(label),
                    "size": int(mask.sum()),
                    "share": float(mask.mean()),
                    "feature_means": means,
                }
            )
        categorical = [
            c
            for c in pipeline.config.feature_columns
            if pipeline.config.columns[c].kind == "categorical"
        ]
        for col in categorical[:MAX_SUMMARY_FEATURES]:
            values = ds.df.loc[kept, col].reset_index(drop=True).astype(str)
            for entry in clusters:
                label = -1 if entry["cluster"] == "noise" else entry["cluster"]
                top = values[labels == label].value_counts(normalize=True).head(3)
                entry.setdefault("top_categories", {})[col] = top.to_dict()
        return _jsonable(
            {
                "run_id": run_id,
                "units": "original (before scaling), numeric feature means per cluster",
                "overall_means": original.mean(numeric_only=True).to_dict(),
                "clusters": clusters,
            }
        )
