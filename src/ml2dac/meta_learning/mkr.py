"""Meta-Knowledge Repository (MKR): the knowledge base learned offline from meta-datasets.

For every meta-dataset the MKR stores its meta-feature vector, the CVI that best agrees with
ground truth, and the best configurations found per CVI (used as warmstarts). From this it
derives (deterministically, at load time) a scaler, a KDTree for similar-dataset retrieval
and a random-forest classifier that predicts the best CVI for an unseen dataset.

The MKR is persisted as gzip-compressed JSON (no pickles, so it is safe to load and
independent of the installed scikit-learn version).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KDTree
from sklearn.preprocessing import StandardScaler

from ml2dac.clustering_cs.config_space import Config

DEFAULT_MKR_FILE = "default_mkr.json.gz"
_FORMAT_VERSION = 1


@dataclass
class MetaDatasetRecord:
    """Knowledge about one meta-dataset."""

    name: str
    meta_features: list[float]
    best_cvi: str
    #: CVI name -> configurations ranked best-first according to that CVI
    warmstarts: dict[str, list[Config]]
    cvi_ari_correlation: dict[str, float] = field(default_factory=dict)


class MetaKnowledgeRepository:
    """Collection of meta-dataset records with CVI prediction and similarity retrieval."""

    def __init__(
        self,
        feature_names: list[str],
        records: list[MetaDatasetRecord],
        extractor_params: dict | None = None,
        seed: int = 0,
    ) -> None:
        if not records:
            raise ValueError("An MKR needs at least one meta-dataset record")
        self.feature_names = list(feature_names)
        self.records = list(records)
        self.extractor_params = dict(extractor_params or {})
        self.seed = seed
        self._fit()

    # -- derived models ---------------------------------------------------------------------
    def _fit(self) -> None:
        raw = np.array([r.meta_features for r in self.records], dtype=float)
        if raw.shape[1] != len(self.feature_names):
            raise ValueError("meta-feature vectors do not match feature_names")
        self._medians = np.nanmedian(np.where(np.isfinite(raw), raw, np.nan), axis=0)
        self._medians = np.nan_to_num(self._medians, nan=0.0)
        self._scaler = StandardScaler().fit(self._impute(raw))
        scaled = self._scaler.transform(self._impute(raw))
        self._tree = KDTree(scaled)
        self._classifier = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=1, random_state=self.seed, n_jobs=1
        ).fit(scaled, [r.best_cvi for r in self.records])

    def _impute(self, matrix: np.ndarray) -> np.ndarray:
        matrix = np.atleast_2d(np.asarray(matrix, dtype=float)).copy()
        bad = ~np.isfinite(matrix)
        matrix[bad] = np.broadcast_to(self._medians, matrix.shape)[bad]
        return matrix

    def _transform(self, meta_features: np.ndarray) -> np.ndarray:
        return self._scaler.transform(self._impute(meta_features))

    # -- queries ----------------------------------------------------------------------------
    def typical_neighbour_distance(self, quantile: float = 0.95) -> float:
        """``quantile`` of the distances from every meta-dataset to its nearest other one.

        A new dataset whose nearest meta-dataset is farther away than this lies outside the
        meta-knowledge; CVI prediction and warmstarts are then unreliable.
        """
        if len(self.records) < 2:
            return float("inf")
        dist, _ = self._tree.query(self._tree.data, k=2)
        return float(np.quantile(dist[:, 1], quantile))

    def scale(self, meta_features: np.ndarray) -> np.ndarray:
        """Meta-features in the MKR's standardised space (units: standard deviations over the
        meta-datasets). Similarity search and CVI prediction work in this space."""
        return self._transform(meta_features)[0]

    @property
    def cvi_names(self) -> list[str]:
        return sorted(
            {r.best_cvi for r in self.records} | {c for r in self.records for c in r.warmstarts}
        )

    def predict_cvi(self, meta_features: np.ndarray) -> tuple[str, dict[str, float]]:
        """Predict the most suitable CVI; returns ``(name, {cvi: probability})``."""
        scaled = self._transform(meta_features)
        probs = self._classifier.predict_proba(scaled)[0]
        by_name = {str(c): float(p) for c, p in zip(self._classifier.classes_, probs, strict=True)}
        best = max(by_name, key=by_name.get)
        return best, by_name

    def nearest(
        self, meta_features: np.ndarray, k: int = 3
    ) -> list[tuple[MetaDatasetRecord, float]]:
        """The ``k`` most similar meta-datasets (nearest first) with their distances."""
        k = max(1, min(k, len(self.records)))
        dist, idx = self._tree.query(self._transform(meta_features), k=k)
        return [(self.records[int(i)], float(d)) for i, d in zip(idx[0], dist[0], strict=True)]

    def select_warmstarts(
        self, meta_features: np.ndarray, cvi: str, n_warmstarts: int, n_similar: int = 3
    ) -> tuple[list[Config], list[str]]:
        """Pick warmstart configurations for ``cvi`` from the most similar datasets.

        Configurations are interleaved by rank (every neighbour's best config first, then the
        second best, ...). Returns the configurations and the names of datasets used.
        """
        if n_warmstarts <= 0:
            return [], []
        neighbours = self.nearest(meta_features, n_similar)
        picked: list[Config] = []
        used: list[str] = []
        depth = max((len(r.warmstarts.get(cvi, [])) for r, _ in neighbours), default=0)
        for rank in range(depth):
            for record, _ in neighbours:
                configs = record.warmstarts.get(cvi, [])
                if rank < len(configs) and configs[rank] not in picked:
                    picked.append(configs[rank])
                    if record.name not in used:
                        used.append(record.name)
                    if len(picked) >= n_warmstarts:
                        return picked, used
        return picked, used

    # -- persistence ------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format_version": _FORMAT_VERSION,
            "feature_names": self.feature_names,
            "extractor_params": self.extractor_params,
            "seed": self.seed,
            "records": [
                {
                    "name": r.name,
                    "meta_features": [
                        None if not np.isfinite(v) else float(v) for v in r.meta_features
                    ],
                    "best_cvi": r.best_cvi,
                    "warmstarts": r.warmstarts,
                    "cvi_ari_correlation": r.cvi_ari_correlation,
                }
                for r in self.records
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> MetaKnowledgeRepository:
        if data.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported MKR format version {data.get('format_version')!r}")
        records = [
            MetaDatasetRecord(
                name=r["name"],
                meta_features=[float("nan") if v is None else float(v) for v in r["meta_features"]],
                best_cvi=r["best_cvi"],
                warmstarts=r["warmstarts"],
                cvi_ari_correlation=r.get("cvi_ari_correlation", {}),
            )
            for r in data["records"]
        ]
        return cls(
            data["feature_names"], records, data.get("extractor_params"), data.get("seed", 0)
        )

    def with_meta_features(
        self, extractor, datasets: dict[str, np.ndarray]
    ) -> MetaKnowledgeRepository:
        """Same learned knowledge (best CVI, correlations, warmstarts), new meta-features.

        The learning results do not depend on the meta-features, so swapping the extractor
        only needs the meta-datasets (``name -> X``), not a new learning phase. ``X`` is
        standardised first, as in the learning phase.
        """
        from ml2dac.utils import normalize

        missing = {r.name for r in self.records} - set(datasets)
        if missing:
            raise ValueError(f"Missing meta-datasets: {sorted(missing)[:5]}")
        records = [
            MetaDatasetRecord(
                r.name,
                [float(v) for v in extractor.extract_vector(normalize(datasets[r.name]))],
                r.best_cvi,
                r.warmstarts,
                dict(r.cvi_ari_correlation),
            )
            for r in self.records
        ]
        return type(self)(extractor.feature_names, records, extractor.get_params(), self.seed)

    @classmethod
    def merge(cls, parts: list[MetaKnowledgeRepository]) -> MetaKnowledgeRepository:
        """Combine MKRs built in shards (same meta-features and extractor settings)."""
        if not parts:
            raise ValueError("Nothing to merge")
        first = parts[0]
        names: set[str] = set()
        records: list[MetaDatasetRecord] = []
        for part in parts:
            if part.feature_names != first.feature_names:
                raise ValueError("Cannot merge MKRs with different meta-features")
            if part.extractor_params != first.extractor_params:
                raise ValueError("Cannot merge MKRs with different extractor settings")
            for record in part.records:
                if record.name in names:
                    raise ValueError(f"Duplicate meta-dataset {record.name!r}")
                names.add(record.name)
                records.append(record)
        return cls(first.feature_names, records, first.extractor_params, first.seed)

    def save(self, path: str | Path) -> None:
        with gzip.open(Path(path), "wt", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path: str | Path) -> MetaKnowledgeRepository:
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    @classmethod
    def default(cls) -> MetaKnowledgeRepository:
        """The pre-built MKR shipped with the package."""
        resource = resources.files("ml2dac").joinpath("data", DEFAULT_MKR_FILE)
        with resources.as_file(resource) as path:
            if not Path(path).exists():
                raise FileNotFoundError(
                    "Default MKR missing. Build it with `ml2dac-build-mkr` "
                    "(python -m ml2dac.meta_learning.build_default_mkr)."
                )
            return cls.load(path)
