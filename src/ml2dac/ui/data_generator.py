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


#: Data-quality problems injected by :func:`make_messy` (shown in the UI).
MESSY_DESCRIPTION = (
    "missing values in `x1` and `segment`, `x2` in a different unit (x1000), a few extreme "
    "outliers, a categorical column `segment` that mostly follows the clusters, and an ID "
    "column `record_id`"
)


def make_messy(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    missing_fraction: float = 0.08,
    outlier_fraction: float = 0.03,
    category_agreement: float = 0.8,
) -> pd.DataFrame:
    """Turn a clean numeric dataset into a realistic, messy table for the preprocessing demo.

    Columns ``x1..xd`` hold ``X`` (``x2`` multiplied by 1000), ``segment`` is a categorical
    column that agrees with ``y`` for ``category_agreement`` of the rows, ``record_id`` is a
    unique ID. ``missing_fraction`` of ``x1`` and half that of ``segment`` are missing, and
    ``outlier_fraction`` of the rows get an extreme value in ``x1``. Row order matches ``y``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] < 2 or len(X) != len(y):
        raise ValueError("X must be 2D with at least 2 columns and one label per row")
    for name, value in (
        ("missing_fraction", missing_fraction),
        ("outlier_fraction", outlier_fraction),
        ("category_agreement", category_agreement),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    rng = np.random.default_rng(seed)
    n = len(X)
    df = pd.DataFrame(X.copy(), columns=[f"x{i + 1}" for i in range(X.shape[1])])
    df["x2"] = df["x2"] * 1000.0

    names = np.array([chr(ord("A") + int(v) % 26) for v in np.unique(y, return_inverse=True)[1]])
    random_names = rng.choice(np.unique(names), size=n)
    agree = rng.random(n) < category_agreement
    df["segment"] = np.where(agree, names, random_names).astype(object)

    n_out = int(round(outlier_fraction * n))
    if n_out:
        rows = rng.choice(n, n_out, replace=False)
        spread = float(np.ptp(X[:, 0])) or 1.0
        sign = rng.choice([-1.0, 1.0], size=n_out)
        df.loc[rows, "x1"] = X[rows, 0] + sign * spread * rng.uniform(4, 8, size=n_out)

    n_missing = int(round(missing_fraction * n))
    if n_missing:
        df.loc[rng.choice(n, n_missing, replace=False), "x1"] = np.nan
        df.loc[rng.choice(n, max(1, n_missing // 2), replace=False), "segment"] = np.nan
    df.insert(0, "record_id", [f"R{i:05d}" for i in range(n)])
    return df


def read_uploaded_dataframe(content: bytes, max_rows: int = 100_000) -> pd.DataFrame:
    """Parse CSV bytes into a DataFrame with **all** columns (nothing is dropped here).

    Infinite values become missing values; which columns and rows are used is decided
    explicitly in the preprocessing step.
    """
    df = pd.read_csv(io.BytesIO(content))
    if df.shape[0] < 10 or df.shape[1] < 1:
        raise ValueError("Need at least 10 rows and 1 column")
    if df.shape[0] > max_rows:
        raise ValueError(f"Too many rows ({df.shape[0]}); the demo supports up to {max_rows}")
    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique")
    return df.replace([np.inf, -np.inf], np.nan)


@dataclass(frozen=True)
class ExampleInfo:
    label: str
    loader: str
    description: str


#: Small real-world datasets bundled with scikit-learn (no download, no network). Labels are the
#: known classes and are only used for evaluation (ARI), never by ML2DAC.
EXAMPLES: dict[str, ExampleInfo] = {
    "wine": ExampleInfo(
        "Wine (UCI)",
        "load_wine",
        "178 wines, 13 chemical measurements in very different units, 3 cultivars.",
    ),
    "breast_cancer": ExampleInfo(
        "Breast cancer Wisconsin, diagnostic (UCI)",
        "load_breast_cancer",
        "569 tumours, 30 cell-nucleus features, benign vs. malignant.",
    ),
    "iris": ExampleInfo(
        "Iris (UCI)",
        "load_iris",
        "150 flowers, 4 measurements in cm, 3 species.",
    ),
    "zoo": ExampleInfo(
        "Zoo (UCI)",
        "load_zoo",
        "101 animals, 15 yes/no attributes and the number of legs, 7 animal types.",
    ),
}
EXAMPLE_SOURCE = (
    "UCI Machine Learning Repository (CC BY 4.0), as shipped with scikit-learn "
    "(sklearn.datasets) or with ml2dac (Zoo)."
)


def load_example(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Features as a DataFrame and the known classes of an example dataset."""
    from sklearn import datasets

    if name not in EXAMPLES:
        raise ValueError(f"Unknown example '{name}'. Choose from {list(EXAMPLES)}.")
    from ml2dac.utils import datasets as own

    loader = getattr(datasets, EXAMPLES[name].loader, None) or getattr(own, EXAMPLES[name].loader)
    bunch = loader(as_frame=True)
    return bunch.data.reset_index(drop=True), bunch.target.to_numpy()
