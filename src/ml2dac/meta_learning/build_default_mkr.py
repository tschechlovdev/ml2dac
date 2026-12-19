"""Build a Meta-Knowledge Repository (the default one shipped with ml2dac, or the paper's).

Usage::

    ml2dac-build-mkr [--n-datasets 150] [--out PATH]                 # default MKR
    ml2dac-build-mkr --source paper --max-clusters 200 --out paper.json.gz
    ml2dac-build-mkr --source paper --list                            # names (JSON)
    ml2dac-build-mkr --source paper --names a,b --out shard.json.gz   # one shard
    ml2dac-build-mkr --merge shard1.json.gz shard2.json.gz --out paper.json.gz

Shards use the same per-dataset seeds as a full build, so merging shards gives the same MKR.
"""

from __future__ import annotations

import argparse
import json
from importlib import resources
from pathlib import Path

import numpy as np

from ml2dac.meta_learning.learning_phase import (
    STRATEGIES,
    WARMSTARTS_BY,
    LearningPhase,
    MetaDataset,
)
from ml2dac.meta_learning.meta_feature_extractor import (
    PAPER_EXTRACTOR_PARAMS,
    PAPER_RAW_EXTRACTOR_PARAMS,
    MetaFeatureExtractor,
)
from ml2dac.meta_learning.mkr import DEFAULT_MKR_FILE, MetaKnowledgeRepository
from ml2dac.meta_learning.paper_datasets import paper_dataset_names, paper_meta_datasets
from ml2dac.ui.data_generator import GENERATORS, generate_dataset


def synthetic_meta_datasets(n_datasets: int = 60, seed: int = 0) -> list[MetaDataset]:
    """Diverse synthetic meta-datasets cycling through all generators."""
    rng = np.random.default_rng(seed)
    kinds = list(GENERATORS)
    datasets: list[MetaDataset] = []
    for i in range(n_datasets):
        kind = kinds[i % len(kinds)]
        info = GENERATORS[kind]
        n_samples = int(rng.choice([150, 250, 400]))
        n_features = int(rng.choice([2, 3, 5, 8])) if info.uses_n_features else 2
        n_clusters = int(rng.integers(2, 9)) if info.uses_n_clusters else 2
        noise = float(rng.uniform(0.5, 2.0)) if info.uses_noise else 1.0
        if kind == "classification":  # needs 2**n_informative >= n_clusters
            n_features = max(n_features, int(np.ceil(np.log2(n_clusters))))
        X, y = generate_dataset(kind, n_samples, n_features, n_clusters, noise, seed=seed + i)
        datasets.append((f"{kind}_{i:03d}", X, y))
    return datasets


def build_default_mkr(
    n_datasets: int = 60, n_configs: int = 40, seed: int = 0, n_jobs: int = 1
) -> MetaKnowledgeRepository:
    phase = LearningPhase(n_configs=n_configs, seed=seed, n_jobs=n_jobs)
    return phase.build(synthetic_meta_datasets(n_datasets, seed))


def default_mkr_path() -> Path:
    return Path(str(resources.files("ml2dac").joinpath("data", DEFAULT_MKR_FILE)))


def dataset_names(source: str, n_datasets: int = 60, seed: int = 0) -> list[str]:
    if source == "paper":
        return paper_dataset_names()
    return [name for name, _, _ in synthetic_meta_datasets(n_datasets, seed)]


META_FEATURE_SETS = ("native", "native-raw", "paper", "paper-raw")


def make_extractor(meta_features: str = "native") -> MetaFeatureExtractor:
    """``native``: the library's 22 meta-features on standardised data; ``paper``: pymfe
    statistical + general on min-max scaled data; ``*-raw``: the same on the data as given (as
    in the SIGMOD '23 paper, where meta-features saw the scale of the data)."""
    if meta_features == "native":
        return MetaFeatureExtractor()
    if meta_features == "native-raw":
        return MetaFeatureExtractor(standardize=False)
    if meta_features == "paper":
        return MetaFeatureExtractor(**PAPER_EXTRACTOR_PARAMS)
    if meta_features == "paper-raw":
        return MetaFeatureExtractor(**PAPER_RAW_EXTRACTOR_PARAMS)
    raise ValueError(f"meta_features must be one of {META_FEATURE_SETS}")


def build_mkr(
    source: str = "synthetic",
    names: list[str] | None = None,
    n_datasets: int = 60,
    n_configs: int = 40,
    seed: int = 0,
    n_jobs: int = 1,
    max_clusters: int = 20,
    cvi_max_samples: int | None = None,
    strategy: str = "random",
    optimizer: str = "optuna",
    warmstarts_by: str = "cvi",
    top_k: int = 3,
    meta_features: str = "native",
) -> MetaKnowledgeRepository:
    """Build an MKR from ``source`` (``synthetic`` or ``paper``), optionally only ``names``."""
    if source not in ("synthetic", "paper"):
        raise ValueError(f"Unknown source {source!r}")
    all_names = dataset_names(source, n_datasets, seed)
    names = all_names if names is None else names
    if unknown := set(names) - set(all_names):
        raise ValueError(f"Unknown meta-datasets: {sorted(unknown)}")
    if source == "paper":
        datasets = paper_meta_datasets(names)
    else:
        datasets = [d for d in synthetic_meta_datasets(n_datasets, seed) if d[0] in set(names)]
    position = {name: i for i, name in enumerate(all_names)}
    phase = LearningPhase(
        n_configs=n_configs, seed=seed, n_jobs=n_jobs, max_clusters=max_clusters,
        cvi_max_samples=cvi_max_samples, strategy=strategy, optimizer=optimizer,
        warmstarts_by=warmstarts_by, top_k=top_k, extractor=make_extractor(meta_features),
    )  # fmt: skip
    return phase.build(datasets, indices=[position[d[0]] for d in datasets])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build an ML2DAC meta-knowledge repository")
    parser.add_argument("--source", choices=("synthetic", "paper"), default="synthetic")
    parser.add_argument("--n-datasets", type=int, default=60, help="synthetic source only")
    parser.add_argument("--n-configs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-clusters", type=int, default=20)
    parser.add_argument(
        "--cvi-max-samples", type=int, default=0,
        help="subsample size for Dunn/COP/DBCV (0 = all points, as in the paper)",
    )  # fmt: skip
    parser.add_argument(
        "--strategy", choices=STRATEGIES, default="random",
        help="random configurations, or an optimizer maximising ARI (paper: optimize)",
    )  # fmt: skip
    parser.add_argument("--optimizer", default="optuna", help="for --strategy optimize")
    parser.add_argument(
        "--warmstarts-by", choices=WARMSTARTS_BY, default="cvi",
        help="top configurations per CVI, or by ARI (paper: ari)",
    )  # fmt: skip
    parser.add_argument("--top-k", type=int, default=3, help="warmstarts per meta-dataset")
    parser.add_argument(
        "--meta-features", choices=META_FEATURE_SETS, default="native",
        help="native (22 features) or paper (pymfe statistical + general); -raw: on unscaled data",
    )  # fmt: skip
    parser.add_argument(
        "--paper-settings", action="store_true",
        help="shortcut for --strategy optimize --warmstarts-by ari --n-configs 100 --top-k 50",
    )  # fmt: skip
    parser.add_argument("--names", help="comma-separated subset of meta-datasets (a shard)")
    parser.add_argument("--list", action="store_true", help="print dataset names as JSON")
    parser.add_argument("--merge", nargs="+", type=Path, help="MKR shards to combine")
    parser.add_argument(
        "--reuse-learning", type=Path,
        help="keep best CVIs and warmstarts of this MKR, only extract --meta-features anew",
    )  # fmt: skip
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.list:
        print(json.dumps(dataset_names(args.source, args.n_datasets, args.seed)))
        return
    out = args.out or (
        default_mkr_path()
        if args.source == "synthetic" and not (args.merge or args.reuse_learning)
        else None
    )
    if out is None:
        parser.error("--out is required for --source paper and --merge")
    if args.reuse_learning:
        base = MetaKnowledgeRepository.load(args.reuse_learning)
        names = [r.name for r in base.records]
        if args.source == "paper":
            data = {n: X for n, X, _ in paper_meta_datasets(names)}
        else:
            data = {n: X for n, X, _ in synthetic_meta_datasets(args.n_datasets, args.seed)}
        mkr = base.with_meta_features(make_extractor(args.meta_features), data)
    elif args.merge:
        mkr = MetaKnowledgeRepository.merge(
            [MetaKnowledgeRepository.load(p) for p in sorted(args.merge)]
        )
    else:
        names = args.names.split(",") if args.names else None
        if args.paper_settings:
            args.strategy, args.warmstarts_by, args.n_configs = "optimize", "ari", 100
            args.top_k = 50
        mkr = build_mkr(
            args.source, names, n_datasets=args.n_datasets, n_configs=args.n_configs,
            seed=args.seed, n_jobs=args.n_jobs, max_clusters=args.max_clusters,
            cvi_max_samples=args.cvi_max_samples or None, strategy=args.strategy,
            optimizer=args.optimizer, warmstarts_by=args.warmstarts_by, top_k=args.top_k,
            meta_features=args.meta_features,
        )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    mkr.save(out)
    print(f"Saved MKR with {len(mkr.records)} meta-datasets to {out}")


if __name__ == "__main__":
    main()
