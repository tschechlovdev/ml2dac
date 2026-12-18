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
    max_clusters: int | None = 12,
    mkr_name: str = "default",
    n_similar: int = 3,
    limit_algorithms: bool = False,
    time_limit: float | None = None,
    normalize: bool = False,
) -> Iterator[Row]:
    """Yield one :class:`Row` per run (see module docstring).

    ``cvis`` may contain ``"auto"``: the CVI predicted by the MKR (recorded under its name).
    ``max_clusters=None`` uses ``min(200, n // 2)``, the paper's wide cluster-count range.
    ``normalize=True`` clusters a standardised copy while meta-features see the stage as given.
    """
    true_k = int(len(np.unique(y)))
    columns = _column_plan(features)
    for pipeline in pipelines:
        config = PreprocessingConfig(columns=columns, steps=list(PIPELINES[pipeline]))
        prep = Preprocessor(config, seed=0).fit_transform(features)
        X, y_kept = prep.X, y[prep.kept_rows]
        view = explain_meta_learning(X, mkr)
        k_max = min(200, len(X) // 2) if max_clusters is None else max_clusters
        k_max = max(k_max, true_k + 2)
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
                        model = ML2DAC(mkr, seed=seed, normalize=normalize)
                        try:
                            result = model.fit(
                                X, cvi=cvi, n_trials=n_trials, n_warmstarts=n_warmstarts,
                                max_clusters=k_max, n_similar=n_similar,
                                limit_algorithms=limit_algorithms, time_limit=time_limit,
                            )  # fmt: skip
                            labels = result.labels
                            algorithm = result.best_config["algorithm"]
                        except NoValidClusteringError:
                            labels, algorithm = np.full(len(X), -1), None
                        used = view.cvi if cvi == "auto" else cvi
                        yield Row(
                            **common, guard=guard, seed=seed, cvi=used,
                            is_predicted=used == view.cvi, algorithm=algorithm,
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
    parser.add_argument("--max-rows", type=int, default=500, help="0 = all rows")
    parser.add_argument("--pipelines", default=",".join(PIPELINES))
    parser.add_argument("--mkr", type=Path, help="MKR file (default: the shipped default MKR)")
    parser.add_argument("--n-warmstarts", type=int, default=5)
    parser.add_argument("--n-similar", type=int, default=3)
    parser.add_argument("--limit-algorithms", action="store_true")
    parser.add_argument(
        "--cvis", default="all", help="'all' internal CVIs, 'auto' (predicted only) or a list"
    )
    parser.add_argument("--guards", default="on,off", help="cluster-size guard: on, off or both")
    parser.add_argument("--time-limit", type=float, help="seconds per ML2DAC run")
    parser.add_argument(
        "--normalize", action="store_true",
        help="cluster a standardised copy of each stage (as the paper's optimizer did); the "
        "meta-features still see the stage as given",
    )  # fmt: skip
    parser.add_argument(
        "--preset", choices=("demo", "paper"), default="demo",
        help="paper: SIGMOD '23 application settings (100 trials, 50 warmstarts from the most "
        "similar dataset, search space limited to their algorithms, all rows, predicted CVI, "
        "k up to 200)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.preset == "paper":
        args.n_trials, args.n_warmstarts, args.n_similar = 100, 50, 1
        args.limit_algorithms, args.cvis, args.max_rows = True, "auto", 0
        # the paper allowed 2 h per run; 15 min keeps the largest dataset (letter, 20,000
        # rows, 20 runs) within one 6 h GitHub Actions job
        args.time_limit = args.time_limit or 900
        args.normalize = True  # the paper's SMAC optimizer always standardised the data
        if args.pipelines == ",".join(PIPELINES):
            args.pipelines = "raw,standard"
    if args.cvis == "all":
        cvis = list(INTERNAL_CVIS)
    elif args.cvis == "auto":
        cvis = ["auto"]
    else:
        cvis = args.cvis.split(",")
    guards = [{"on": True, "off": False}[g] for g in args.guards.split(",")]

    warnings.filterwarnings("ignore")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
    except ImportError:  # pragma: no cover - optuna is a core dependency
        pass
    features, y = load_labelled_csv(args.data, args.max_rows or None)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.data.stem}.jsonl"
    mkr = MetaKnowledgeRepository.load(args.mkr) if args.mkr else MetaKnowledgeRepository.default()
    with out.open("w") as fh:
        for row in run_dataset(
            args.data.stem, features, y, mkr,
            seeds=[int(s) for s in args.seeds.split(",")],
            pipelines=args.pipelines.split(","), cvis=cvis, guards=guards,
            n_trials=args.n_trials, n_warmstarts=args.n_warmstarts,
            max_clusters=None if args.preset == "paper" else 12,
            mkr_name=args.mkr.name.split(".")[0] if args.mkr else "default",
            n_similar=args.n_similar, limit_algorithms=args.limit_algorithms,
            time_limit=args.time_limit, normalize=args.normalize,
        ):  # fmt: skip
            fh.write(json.dumps(asdict(row)) + "\n")
            fh.flush()
    print(f"results: {out}")
    return out


if __name__ == "__main__":
    main()
