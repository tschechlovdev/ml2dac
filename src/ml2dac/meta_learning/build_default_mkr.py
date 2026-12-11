"""Build the default Meta-Knowledge Repository shipped with ml2dac.

Usage: ``python -m ml2dac.meta_learning.build_default_mkr [--n-datasets 60] [--out PATH]``
"""

from __future__ import annotations

import argparse
from importlib import resources
from pathlib import Path

import numpy as np

from ml2dac.meta_learning.learning_phase import LearningPhase, MetaDataset
from ml2dac.meta_learning.mkr import DEFAULT_MKR_FILE, MetaKnowledgeRepository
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the default ML2DAC meta-knowledge repository"
    )
    parser.add_argument("--n-datasets", type=int, default=60)
    parser.add_argument("--n-configs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=default_mkr_path())
    args = parser.parse_args(argv)
    mkr = build_default_mkr(args.n_datasets, args.n_configs, args.seed, args.n_jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mkr.save(args.out)
    print(f"Saved MKR with {len(mkr.records)} meta-datasets to {args.out}")


if __name__ == "__main__":
    main()
