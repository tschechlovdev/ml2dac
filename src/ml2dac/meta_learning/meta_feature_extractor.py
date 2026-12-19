"""Meta-feature extraction for unlabeled datasets (incl. the Hopkins statistic).

By default, a fixed set of 22 inexpensive, label-free meta-features is computed natively with
NumPy/SciPy/scikit-learn. Optionally (``use_pymfe=True``) five statistical meta-features from
`pymfe` are appended; extraction problems in `pymfe` never abort the run (missing values
become ``nan``).

By default the input is standardised first (z-score per feature), so meta-features do not
depend on the units of the data and scaling steps are invisible to them. With
``standardize=False`` they are computed on the data as given, like in the SIGMOD '23 paper,
where scale information reached the CVI classifier.

``pymfe_groups`` adds *all* label-free meta-features of whole pymfe groups with pymfe's default
summaries, as in the SIGMOD '23 paper (which used e.g. ``statistical`` + ``general``); missing
values become 0 like in the paper. :data:`PAPER_EXTRACTOR_PARAMS` reproduces that setting:
pymfe groups only, computed on min-max scaled data.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree

from ml2dac.utils import normalize

NATIVE_FEATURE_NAMES: tuple[str, ...] = (
    "n_instances_log",
    "n_features_log",
    "instances_per_feature_log",
    "skewness_mean",
    "skewness_sd",
    "kurtosis_mean",
    "kurtosis_sd",
    "abs_correlation_mean",
    "abs_correlation_max",
    "abs_correlation_sd",
    "outlier_fraction",
    "feature_entropy_mean",
    "feature_entropy_sd",
    "coef_variation_mean",
    "pca_first_component_ratio",
    "pca_components_95_ratio",
    "nn_distance_mean",
    "nn_distance_sd",
    "nn_distance_cv",
    "hopkins",
    "sparsity_mean",
    "range_ratio_sd",
)

_PYMFE_FEATURES = ["kurtosis", "skewness", "sparsity", "nr_norm", "cor"]
_PYMFE_SUMMARY = ["mean", "sd"]

#: pymfe ``statistical`` + ``general`` (the paper's real-world experiment) on min-max scaled
#: data, i.e. independent of the units of the data.
PAPER_EXTRACTOR_PARAMS: dict = {
    "native": False,
    "pymfe_groups": ["statistical", "general"],
    "minmax": True,
}
#: As in the paper: pymfe ``statistical`` + ``general`` on all rows of the data as given (not
#: scaled, not subsampled). Values match the paper's stored meta-features.
PAPER_RAW_EXTRACTOR_PARAMS: dict = {
    "native": False,
    "pymfe_groups": ["statistical", "general"],
    "standardize": False,
    "max_instances": None,
}


def _run_pymfe(X: np.ndarray, groups: tuple[str, ...], seed: int) -> tuple[list[str], list]:
    from pymfe.mfe import MFE

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfe = MFE(groups=list(groups), random_state=seed)
        mfe.fit(X)
        names, values = mfe.extract()
    return list(names), list(values)


@lru_cache(maxsize=8)
def pymfe_group_names(groups: tuple[str, ...]) -> tuple[str, ...]:
    """Names of the label-free meta-features of ``groups`` (independent of the data)."""
    X = np.random.default_rng(0).normal(size=(50, 3))
    names, _ = _run_pymfe(X, groups, 0)
    return tuple(f"pymfe.{name}" for name in names)


def hopkins_statistic(
    X: np.ndarray, sample_fraction: float = 0.1, max_samples: int = 200, seed: int = 0
) -> float:
    """Hopkins statistic of clustering tendency in ``[0, 1]``.

    Values near 0.5 indicate uniformly random data, values near 1 strongly clustered data.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n < 3:
        return float("nan")
    rng = np.random.default_rng(seed)
    m = int(min(max(2, round(sample_fraction * n)), max_samples, n - 1))
    tree = KDTree(X)
    idx = rng.choice(n, size=m, replace=False)
    # distance of real samples to their nearest *other* data point
    w = tree.query(X[idx], k=2)[0][:, 1]
    lo, hi = X.min(axis=0), X.max(axis=0)
    uniform = rng.uniform(lo, hi, size=(m, X.shape[1]))
    u = tree.query(uniform, k=1)[0][:, 0]
    denominator = u.sum() + w.sum()
    if denominator == 0:
        return float("nan")
    return float(u.sum() / denominator)


def _feature_entropy(X: np.ndarray, bins: int = 10) -> np.ndarray:
    entropies = []
    for col in X.T:
        counts, _ = np.histogram(col, bins=bins)
        p = counts[counts > 0] / counts.sum()
        entropies.append(float(-(p * np.log2(p)).sum() / np.log2(bins)))
    return np.asarray(entropies)


class MetaFeatureExtractor:
    """Compute a fixed-length meta-feature vector for a dataset."""

    def __init__(
        self,
        use_pymfe: bool = False,
        max_instances: int | None = 2000,
        seed: int = 0,
        native: bool = True,
        pymfe_groups: list[str] | tuple[str, ...] | None = None,
        minmax: bool = False,
        standardize: bool = True,
    ) -> None:
        self.use_pymfe = use_pymfe
        self.max_instances = max_instances
        self.seed = seed
        self.native = native
        self.pymfe_groups = tuple(pymfe_groups) if pymfe_groups else None
        self.minmax = minmax
        self.standardize = standardize
        if not (native or use_pymfe or self.pymfe_groups):
            raise ValueError("No meta-features selected")

    @property
    def feature_names(self) -> list[str]:
        names = list(NATIVE_FEATURE_NAMES) if self.native else []
        if self.use_pymfe:
            names += [f"pymfe.{f}.{s}" for f in _PYMFE_FEATURES for s in _PYMFE_SUMMARY]
        if self.pymfe_groups:
            names += [n for n in pymfe_group_names(self.pymfe_groups) if n not in names]
        return names

    def get_params(self) -> dict:
        params = {
            "use_pymfe": self.use_pymfe,
            "max_instances": self.max_instances,
            "seed": self.seed,
        }
        if not self.native or self.pymfe_groups or self.minmax:  # keep old MKR files unchanged
            params.update(
                native=self.native,
                pymfe_groups=list(self.pymfe_groups) if self.pymfe_groups else None,
                minmax=self.minmax,
            )
        if not self.standardize:
            params["standardize"] = False
        return params

    def extract(self, X: np.ndarray) -> dict[str, float]:
        """Return ``{name: value}`` for dataset ``X`` (rows are instances, as given by the
        user: standardisation, if enabled, happens here)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
            raise ValueError("X must be a 2D array with at least 3 rows and 1 column")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        n, d = X.shape
        if self.standardize:
            X = normalize(X)
            if not np.all(np.isfinite(X)):
                raise ValueError("X cannot be standardised (values too large)")
        if self.max_instances is not None and n > self.max_instances:
            rng = np.random.default_rng(self.seed)
            X = X[rng.choice(n, self.max_instances, replace=False)]
        if self.minmax:
            span = X.max(axis=0) - X.min(axis=0)
            X = (X - X.min(axis=0)) / np.where(span > 0, span, 1.0)
        values = self._native(X, n, d) if self.native else {}
        if self.use_pymfe:
            values.update(self._pymfe(X))
        if self.pymfe_groups:
            values.update(self._pymfe_groups(X))
        return values

    def extract_vector(self, X: np.ndarray) -> np.ndarray:
        values = self.extract(X)
        return np.array([values[name] for name in self.feature_names], dtype=float)

    # -- native -----------------------------------------------------------------------------
    def _native(self, X: np.ndarray, n_original: int, d: int) -> dict[str, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            std = X.std(axis=0)
            safe_std = np.where(std > 0, std, 1.0)
            Z = (X - X.mean(axis=0)) / safe_std

            skew = np.nan_to_num(stats.skew(X, axis=0))
            kurt = np.nan_to_num(stats.kurtosis(X, axis=0))

            if d > 1:
                corr = np.nan_to_num(np.corrcoef(X, rowvar=False))
                upper = np.abs(corr[np.triu_indices(d, k=1)])
            else:
                upper = np.zeros(1)

            mean_abs = np.abs(X.mean(axis=0))
            cv = np.where(mean_abs > 1e-12, std / np.where(mean_abs > 1e-12, mean_abs, 1.0), 0.0)

            pca = PCA(random_state=self.seed).fit(Z)
            ratio = pca.explained_variance_ratio_
            ratio = np.nan_to_num(ratio)
            n_95 = int(np.searchsorted(np.cumsum(ratio), 0.95) + 1)

            k = 2 if X.shape[0] > 2 else 1
            nn = KDTree(X).query(X, k=k)[0][:, -1]
            nn_mean = float(nn.mean())

            ranges = X.max(axis=0) - X.min(axis=0)
            range_ratio = ranges / ranges.max() if ranges.max() > 0 else np.zeros(d)
            entropy = _feature_entropy(X)

            return {
                "n_instances_log": float(np.log10(n_original)),
                "n_features_log": float(np.log10(d)),
                "instances_per_feature_log": float(np.log10(n_original / d)),
                "skewness_mean": float(skew.mean()),
                "skewness_sd": float(skew.std()),
                "kurtosis_mean": float(kurt.mean()),
                "kurtosis_sd": float(kurt.std()),
                "abs_correlation_mean": float(upper.mean()),
                "abs_correlation_max": float(upper.max()),
                "abs_correlation_sd": float(upper.std()),
                "outlier_fraction": float(np.mean(np.abs(Z) > 3.0)),
                "feature_entropy_mean": float(entropy.mean()),
                "feature_entropy_sd": float(entropy.std()),
                "coef_variation_mean": float(np.mean(cv)),
                "pca_first_component_ratio": float(ratio[0]),
                "pca_components_95_ratio": float(n_95 / d),
                "nn_distance_mean": nn_mean,
                "nn_distance_sd": float(nn.std()),
                "nn_distance_cv": float(nn.std() / nn_mean) if nn_mean > 0 else 0.0,
                "hopkins": hopkins_statistic(X, seed=self.seed),
                "sparsity_mean": float(np.mean(X == 0)),
                "range_ratio_sd": float(range_ratio.std()),
            }

    # -- pymfe ------------------------------------------------------------------------------
    def _pymfe_groups(self, X: np.ndarray) -> dict[str, float]:
        """All meta-features of ``pymfe_groups``; failures and missing values become 0."""
        out = dict.fromkeys(pymfe_group_names(self.pymfe_groups), 0.0)
        try:
            names, values = _run_pymfe(X, self.pymfe_groups, self.seed)
        except Exception:  # noqa: BLE001 - pymfe raises many exception types on edge cases
            return out
        for name, value in zip(names, values, strict=True):
            key = f"pymfe.{name}"
            if key in out:
                value = float(value) if value is not None else float("nan")
                out[key] = value if np.isfinite(value) else 0.0
        return out

    def _pymfe(self, X: np.ndarray) -> dict[str, float]:
        out = {f"pymfe.{f}.{s}": float("nan") for f in _PYMFE_FEATURES for s in _PYMFE_SUMMARY}
        try:
            from pymfe.mfe import MFE

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mfe = MFE(
                    groups=["statistical"],
                    features=_PYMFE_FEATURES,
                    summary=_PYMFE_SUMMARY,
                    random_state=self.seed,
                )
                mfe.fit(X)
                names, vals = mfe.extract()
        except Exception:  # noqa: BLE001 - pymfe raises many exception types on edge cases
            return out
        for name, val in zip(names, vals, strict=True):
            key = f"pymfe.{name}"
            if key not in out:
                key = f"{key}.mean"  # scalar features carry no summary suffix
            if key in out:
                out[key] = float(val) if np.isfinite(val) else float("nan")
        return out
