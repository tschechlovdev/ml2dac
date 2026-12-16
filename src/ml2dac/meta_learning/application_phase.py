"""Online application phase: meta-learned AutoML for clustering.

1. extract meta-features of the new dataset,
2. predict a suitable internal CVI with the MKR (or use a user-chosen CVI),
3. retrieve warmstart configurations from similar meta-datasets,
4. run the optimizer on the CASH problem, starting from the warmstarts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml2dac.clustering_cs.config_space import Config, SearchSpace
from ml2dac.clustering_cs.evaluation import ClusteringEvaluator
from ml2dac.cvis import INTERNAL_CVIS, CVIHandler
from ml2dac.meta_learning.learning_phase import default_max_clusters
from ml2dac.meta_learning.meta_feature_extractor import MetaFeatureExtractor
from ml2dac.meta_learning.mkr import MetaKnowledgeRepository
from ml2dac.optimizers import OptimizationResult, TrialRecord, make_optimizer
from ml2dac.utils import normalize


class NoValidClusteringError(RuntimeError):
    """No evaluated configuration produced a valid clustering (e.g. constant data)."""


@dataclass
class ML2DACResult:
    """Outcome of :meth:`ML2DAC.fit`."""

    best_config: Config
    best_score: float
    labels: np.ndarray
    cvi: str
    cvi_predicted: bool
    cvi_probabilities: dict[str, float]
    warmstarts: list[Config]
    similar_datasets: list[str]
    meta_features: dict[str, float]
    optimization: OptimizationResult
    X_normalized: np.ndarray = field(repr=False)

    @property
    def history(self) -> pd.DataFrame:
        return self.optimization.to_dataframe()

    def evaluate(self, labels_true: np.ndarray | None = None) -> dict[str, float]:
        """Internal CVIs (direction-normalised) and, given ground truth, external CVIs."""
        handler = CVIHandler()
        scores = handler.all_scores(self.X_normalized, self.labels)
        if labels_true is not None:
            scores.update(handler.all_external(labels_true, self.labels))
        return scores


class ML2DAC:
    """Meta-learning based AutoML for clustering.

    Parameters
    ----------
    mkr:
        Meta-Knowledge Repository. ``None`` loads the default MKR shipped with the package.
    optimizer:
        ``"optuna"`` (TPE), ``"random"`` or ``"smac"``.
    normalize:
        Standardise features before clustering. ``False`` clusters ``X`` exactly as given
        (e.g. after explicit preprocessing). Meta-features are always extracted from a
        standardised copy, because the MKR was built from standardised datasets.
    """

    def __init__(
        self,
        mkr: MetaKnowledgeRepository | None = None,
        optimizer: str = "optuna",
        seed: int = 0,
        normalize: bool = True,
    ) -> None:
        self.mkr = mkr
        self.optimizer_name = optimizer
        self.seed = seed
        self.normalize = normalize
        self.result_: ML2DACResult | None = None

    def _get_mkr(self) -> MetaKnowledgeRepository:
        if self.mkr is None:
            self.mkr = MetaKnowledgeRepository.default()
        return self.mkr

    def fit(
        self,
        X: np.ndarray,
        n_trials: int = 50,
        n_warmstarts: int = 5,
        cvi: str = "auto",
        algorithms: list[str] | None = None,
        max_clusters: int | None = None,
        n_similar: int = 3,
        time_limit: float | None = None,
        callback: Callable[[TrialRecord], None] | None = None,
        limit_algorithms: bool = False,
    ) -> ML2DACResult:
        """Search for the best clustering of ``X``.

        ``n_warmstarts=0`` gives a cold start (plain optimization without meta-learning of
        configurations). ``cvi="auto"`` predicts the CVI with the MKR. ``callback`` receives every
        finished trial (for progress reporting). ``limit_algorithms=True`` restricts the search
        space to the algorithms of the warmstart configurations (``limit_cs`` in the paper).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 10:
            raise ValueError("X must be a 2D array with at least 10 rows")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        if cvi != "auto" and cvi not in INTERNAL_CVIS:
            raise ValueError(f"Unknown CVI '{cvi}'. Use 'auto' or one of {list(INTERNAL_CVIS)}.")
        if n_warmstarts < 0:
            raise ValueError("n_warmstarts must be non-negative")

        Xn = normalize(X) if self.normalize else X
        if not np.all(np.isfinite(Xn)):
            raise ValueError("X cannot be scaled safely (values too large); rescale the data")
        mkr = self._get_mkr()
        extractor = MetaFeatureExtractor(**mkr.extractor_params)
        # the MKR stores meta-features of standardised datasets, so match that here
        mf_values = extractor.extract(Xn if self.normalize else normalize(X))
        mf_vector = np.array([mf_values[n] for n in mkr.feature_names], dtype=float)

        probabilities: dict[str, float] = {}
        predicted = cvi == "auto"
        if predicted:
            cvi, probabilities = mkr.predict_cvi(mf_vector)

        space = SearchSpace(max_clusters or default_max_clusters(len(Xn)), algorithms)
        warmstarts, similar = mkr.select_warmstarts(mf_vector, cvi, n_warmstarts, n_similar)
        if limit_algorithms and warmstarts:
            used = {w["algorithm"] for w in warmstarts}
            space = SearchSpace(space.max_clusters, [a for a in space.algorithms if a in used])

        evaluator = ClusteringEvaluator(Xn, space, cvi=cvi, seed=self.seed)
        optimizer = make_optimizer(self.optimizer_name, space, self.seed)
        optimization = optimizer.optimize(evaluator, n_trials, warmstarts, time_limit, callback)

        best = optimization.best_evaluation
        if best is None or not best.valid:
            raise NoValidClusteringError(
                f"None of the {len(optimization.trials)} evaluated configurations produced a "
                f"valid clustering with CVI '{cvi}'. Check the data (e.g. constant features), "
                "allow more algorithms or increase the number of trials."
            )
        self.result_ = ML2DACResult(
            best_config=best.config,
            best_score=best.score,
            labels=best.labels,
            cvi=cvi,
            cvi_predicted=predicted,
            cvi_probabilities=probabilities,
            warmstarts=warmstarts,
            similar_datasets=similar,
            meta_features=mf_values,
            optimization=optimization,
            X_normalized=Xn,
        )
        return self.result_

    def fit_predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        return self.fit(X, **kwargs).labels
