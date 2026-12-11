"""Synthetic dataset generators (used by the UI, the tests and the default MKR builder)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_circles, make_classification, make_moons


@dataclass(frozen=True)
class GeneratorInfo:
    label: str
    uses_n_features: bool
    uses_n_clusters: bool
    uses_noise: bool


GENERATORS: dict[str, GeneratorInfo] = {
    "blobs": GeneratorInfo("Gaussian blobs", True, True, True),
    "anisotropic": GeneratorInfo("Anisotropic blobs", True, True, True),
    "varied_variance": GeneratorInfo("Blobs with varied variance", True, True, True),
    "moons": GeneratorInfo("Two moons", False, False, True),
    "circles": GeneratorInfo("Concentric circles", False, False, True),
    "classification": GeneratorInfo("Classification clusters", True, True, False),
}


def generate_dataset(
    kind: str,
    n_samples: int = 300,
    n_features: int = 2,
    n_clusters: int = 3,
    noise: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``(X, y)`` where ``y`` are the ground-truth cluster labels.

    ``noise`` is the cluster standard deviation for blob-like generators and the Gaussian
    noise (scaled by ``0.1``) for moons/circles. Parameters not used by a generator are ignored.
    """
    if kind not in GENERATORS:
        raise ValueError(f"Unknown generator '{kind}'. Choose from {list(GENERATORS)}.")
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")
    if n_features < 2:
        raise ValueError("n_features must be at least 2")
    if n_clusters < 2 or n_clusters > n_samples // 2:
        raise ValueError("n_clusters must be between 2 and n_samples // 2")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    if kind == "blobs":
        return make_blobs(
            n_samples,
            n_features=n_features,
            centers=n_clusters,
            cluster_std=max(noise, 1e-3),
            random_state=seed,
        )
    if kind == "anisotropic":
        X, y = make_blobs(
            n_samples,
            n_features=n_features,
            centers=n_clusters,
            cluster_std=max(noise, 1e-3),
            random_state=seed,
        )
        transform = np.random.default_rng(seed).normal(size=(n_features, n_features))
        return X @ transform, y
    if kind == "varied_variance":
        stds = np.linspace(0.5, 2.5, n_clusters) * max(noise, 1e-3)
        return make_blobs(
            n_samples,
            n_features=n_features,
            centers=n_clusters,
            cluster_std=stds,
            random_state=seed,
        )
    if kind == "moons":
        return make_moons(n_samples, noise=0.1 * noise, random_state=seed)
    if kind == "circles":
        return make_circles(n_samples, noise=0.05 * noise, factor=0.5, random_state=seed)
    n_informative = max(2, min(n_features, 8))
    n_informative = max(n_informative, int(np.ceil(np.log2(n_clusters))))
    n_informative = min(n_informative, n_features)
    if 2**n_informative < n_clusters:
        raise ValueError("n_features too small for the requested number of clusters")
    return make_classification(
        n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        n_classes=n_clusters,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=seed,
    )


def parse_uploaded_table(
    content: bytes, label_column: str | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Parse CSV bytes into ``(X, y)``; only numeric columns are used as features.

    If ``label_column`` is given it is removed from the features and returned as integer
    ground-truth labels.
    """
    df = pd.read_csv(io.BytesIO(content))
    y = None
    if label_column:
        if label_column not in df.columns:
            raise ValueError(f"Label column '{label_column}' not found")
        y = pd.factorize(df.pop(label_column))[0]
    numeric = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.shape[1] < 1 or numeric.shape[0] < 10:
        raise ValueError("Need at least 10 rows and 1 numeric column")
    if y is not None:
        y = y[numeric.index]
    return numeric.to_numpy(dtype=float), y
