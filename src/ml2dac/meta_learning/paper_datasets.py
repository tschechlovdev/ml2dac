"""Synthetic meta-datasets of the SIGMOD '23 paper (branch ``paper``).

Re-implements ``src/Experiments/DataGeneration.py`` of the ``paper`` branch with the same
generators, parameters, seed (1234) and dataset names, so that the meta-knowledge repository
of the paper can be rebuilt with the modernized library:

- ``gaussian`` and ``varied`` (blobs with growing standard deviations): k in {10, 30, 50},
  d in {10, 30, 50}, no noise;
- ``circles`` and ``moons``: k = 2, d = 2, noise in {0, 0.01, 0.05, 0.1};
- each with n in {1000, 5000, 10000}: 78 datasets in total.

The paper split these datasets 80/20 for its synthetic experiments; its real-world
experiments used meta-knowledge from synthetic data. Here all 78 datasets are returned.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from sklearn.datasets import make_blobs, make_circles, make_moons

from ml2dac.meta_learning.learning_phase import MetaDataset

PAPER_SEED = 1234
DATASET_TYPES = ("gaussian", "circles", "moons", "varied")
N_VALUES = (1000, 5000, 10000)
K_VALUES = (10, 30, 50)
D_VALUES = (10, 30, 50)
NOISE_VALUES = (0.0, 0.01, 0.05, 0.1)


def _specs() -> Iterator[tuple[str, str, int, int, int, float]]:
    """(name, type, n, k, d, noise) in the order of the paper's generator."""
    for n in N_VALUES:
        for kind in DATASET_TYPES:
            if kind in ("gaussian", "varied"):
                for k in K_VALUES:
                    for d in D_VALUES:
                        yield f"type={kind}-k={k}-n={n}-d={d}-noise=0", kind, n, k, d, 0
            else:
                for noise in NOISE_VALUES:
                    yield f"type={kind}-k=2-n={n}-d=2-noise={noise}", kind, n, 2, 2, noise


def paper_dataset_names() -> list[str]:
    """Names of all 78 meta-datasets, in generation order."""
    return [spec[0] for spec in _specs()]


def paper_meta_datasets(names: Sequence[str] | None = None) -> list[MetaDataset]:
    """Generate the paper's meta-datasets (all, or only ``names``) as ``(name, X, y)``."""
    wanted = None if names is None else set(names)
    if wanted is not None and (unknown := wanted - set(paper_dataset_names())):
        raise ValueError(f"Unknown paper meta-datasets: {sorted(unknown)}")
    datasets: list[MetaDataset] = []
    for name, kind, n, k, d, noise in _specs():
        if wanted is not None and name not in wanted:
            continue
        if kind == "gaussian":
            X, y = make_blobs(n_samples=n, n_features=d, centers=k, random_state=PAPER_SEED)
        elif kind == "varied":
            X, y = make_blobs(
                n_samples=n,
                n_features=d,
                centers=k,
                cluster_std=[0.5 + i / k for i in range(1, k + 1)],
                random_state=PAPER_SEED,
            )
        elif kind == "circles":
            X, y = make_circles(n_samples=n, factor=0.5, noise=noise, random_state=PAPER_SEED)
        else:
            X, y = make_moons(n_samples=n, noise=noise, random_state=PAPER_SEED)
        datasets.append((name, X, y))
    return datasets
