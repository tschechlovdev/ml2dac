"""Paper experiments on real-world datasets with known classes.

One grid run per dataset::

    pipelines x guard (on/off) x seeds x internal CVIs

For every combination ML2DAC runs with that CVI fixed; the run with the *predicted* CVI is
the regular ML2DAC result (same warmstarts and seed as ``cvi="auto"``), so no separate auto
run is needed. Per pipeline and seed, k-means with the true number of classes is added as an
oracle reference. Labels are only used for the ARI.

Command line (one dataset, results as JSON lines)::

    python -m ml2dac.experiments.real_world --data real_world_data/wine.csv --out results/
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import ml2dac.clustering_cs.evaluation as evaluation
from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.meta_learning import (
    ML2DAC,
    MetaKnowledgeRepository,
    NoValidClusteringError,
    explain_meta_learning,
)
from ml2dac.preprocessing import PipelineStep, PreprocessingConfig, Preprocessor, default_config

#: Preprocessing pipelines compared in the paper (applied after the column plan).
PIPELINES: dict[str, list[PipelineStep]] = {
    "raw": [],
    "standard": [PipelineStep("scaling", "standard")],
    "robust": [PipelineStep("scaling", "robust")],
    "standard+iforest": [
        PipelineStep("scaling", "standard"),
        PipelineStep("outliers", "isolation forest", {"contamination": 0.05}),
    ],
}
GUARD_ON = evaluation.MAX_CLUSTER_SHARE
GUARD_OFF = 1.0  # a single cluster may hold every point


@dataclass
class Row:
    dataset: str
    pipeline: str
    guard: bool
    seed: int
    cvi: str
    predicted_cvi: str
    is_predicted: bool
    algorithm: str | None
    n_clusters: int
    true_k: int
    noise: float
    ari: float
    n_rows: int
    n_features: int
    out_of_distribution: bool
    nn_distance: float
    seconds: float
    mkr: str = "default"


def load_labelled_csv(
    path: Path, max_rows: int | None = 500, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and labels; the label is the last column (as in ``real_world_data/``).

    Numeric feature columns with missing values are imputed with the median in the column
    plan; categorical columns are ignored (the datasets are numeric).
    """
    df = pd.read_csv(path)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    label = df.columns[-1]
    return df.drop(columns=label), pd.factorize(df[label].astype(str))[0]


def _column_plan(features: pd.DataFrame) -> dict:
    columns = default_config(features).columns
    for name, plan in columns.items():
        if plan.kind == "numeric" and features[name].isna().any():
            plan.missing = "median"
    return columns


def run_dataset(
    name: str,
    features: pd.DataFrame,
    y: np.ndarray,
    mkr: MetaKnowledgeRepository,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    pipelines: Sequence[str] = tuple(PIPELINES),
    cvis: Sequence[str] = tuple(INTERNAL_CVIS),
    guards: Sequence[bool] = (True, False),
    n_trials: int = 30,
    n_warmstarts: int = 5,
    max_clusters: int = 12,
    mkr_name: str = "default",
) -> Iterator[Row]:
    """Yield one :class:`Row` per run (see module docstring)."""
    true_k = int(len(np.unique(y)))
    columns = _column_plan(features)
    max_clusters = max(max_clusters, true_k + 2)
    for pipeline in pipelines:
        config = PreprocessingConfig(columns=columns, steps=list(PIPELINES[pipeline]))
        prep = Preprocessor(config, seed=0).fit_transform(features)
        X, y_kept = prep.X, y[prep.kept_rows]
        view = explain_meta_learning(X, mkr)
        common = {
            "dataset": name,
            "pipeline": pipeline,
            "predicted_cvi": view.cvi,
            "true_k": true_k,
            "n_rows": len(X),
            "n_features": X.shape[1],
            "out_of_distribution": view.out_of_distribution,
            "nn_distance": float(view.neighbours[0][1]),
            "mkr": mkr_name,
        }
        for seed in seeds:
            start = time.perf_counter()
            labels = KMeans(true_k, n_init=10, random_state=seed).fit_predict(X)
            yield Row(
                **common, guard=True, seed=seed, cvi="oracle_kmeans", is_predicted=False,
                algorithm="kmeans", n_clusters=true_k, noise=0.0,
                ari=float(adjusted_rand_score(y_kept, labels)),
                seconds=time.perf_counter() - start,
            )  # fmt: skip
        for guard in guards:
            evaluation.MAX_CLUSTER_SHARE = GUARD_ON if guard else GUARD_OFF
            try:
                for seed in seeds:
                    for cvi in cvis:
                        start = time.perf_counter()
                        model = ML2DAC(mkr, seed=seed, normalize=False)
                        try:
                            result = model.fit(
                                X, cvi=cvi, n_trials=n_trials, n_warmstarts=n_warmstarts,
                                max_clusters=max_clusters,
                            )  # fmt: skip
                            labels = result.labels
                            algorithm = result.best_config["algorithm"]
                        except NoValidClusteringError:
                            labels, algorithm = np.full(len(X), -1), None
                        yield Row(
                            **common, guard=guard, seed=seed, cvi=cvi,
                            is_predicted=cvi == view.cvi, algorithm=algorithm,
                            n_clusters=int(len(np.unique(labels[labels != -1]))),
                            noise=float(np.mean(labels == -1)),
                            ari=float(adjusted_rand_score(y_kept, labels)),
                            seconds=time.perf_counter() - start,
                        )  # fmt: skip
            finally:
                evaluation.MAX_CLUSTER_SHARE = GUARD_ON


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Run the paper grid on one labelled CSV.")
    parser.add_argument("--data", type=Path, required=True, help="CSV, label = last column")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--max-rows", type=int, default=500)
    parser.add_argument("--pipelines", default=",".join(PIPELINES))
    parser.add_argument("--mkr", type=Path, help="MKR file (default: the shipped default MKR)")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
    except ImportError:  # pragma: no cover - optuna is a core dependency
        pass
    features, y = load_labelled_csv(args.data, args.max_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.data.stem}.jsonl"
    mkr = MetaKnowledgeRepository.load(args.mkr) if args.mkr else MetaKnowledgeRepository.default()
    with out.open("w") as fh:
        for row in run_dataset(
            args.data.stem, features, y, mkr,
            seeds=[int(s) for s in args.seeds.split(",")],
            pipelines=args.pipelines.split(","), n_trials=args.n_trials,
            mkr_name=args.mkr.name.split(".")[0] if args.mkr else "default",
        ):  # fmt: skip
            fh.write(json.dumps(asdict(row)) + "\n")
            fh.flush()
    print(f"results: {out}")
    return out


if __name__ == "__main__":
    main()
