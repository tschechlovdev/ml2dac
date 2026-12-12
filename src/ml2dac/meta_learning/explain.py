"""Make the meta-learning step visible: what ML2DAC concludes about a dataset before searching.

:func:`explain_meta_learning` returns the meta-features, the predicted CVI with probabilities,
the most similar meta-datasets and the warmstart configurations, exactly as
:meth:`ML2DAC.fit <ml2dac.meta_learning.application_phase.ML2DAC.fit>` uses them, but without
running the search (milliseconds). :func:`meta_feature_shift` compares several datasets, e.g. the
stages of a preprocessing pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml2dac.clustering_cs.config_space import Config
from ml2dac.meta_learning.meta_feature_extractor import MetaFeatureExtractor
from ml2dac.meta_learning.mkr import MetaKnowledgeRepository
from ml2dac.utils import normalize


@dataclass
class MetaLearningView:
    """What meta-learning concludes for one dataset."""

    meta_features: dict[str, float]
    #: Meta-features in the MKR's standardised space (one value per feature name).
    scaled: np.ndarray = field(repr=False)
    cvi: str
    cvi_probabilities: dict[str, float]
    #: Most similar meta-datasets, nearest first: ``(name, distance in the scaled space)``.
    neighbours: list[tuple[str, float]]
    warmstarts: list[Config]
    warmstart_sources: list[str]
    #: Nearest-neighbour distance that 95 % of the meta-datasets stay below (see
    #: :meth:`MetaKnowledgeRepository.typical_neighbour_distance`).
    reference_distance: float = float("inf")

    @property
    def out_of_distribution(self) -> bool:
        """``True`` if even the nearest meta-dataset is unusually far away."""
        return bool(self.neighbours) and self.neighbours[0][1] > self.reference_distance


def explain_meta_learning(
    X: np.ndarray,
    mkr: MetaKnowledgeRepository,
    n_similar: int = 3,
    n_warmstarts: int = 5,
    cvi: str | None = None,
) -> MetaLearningView:
    """Meta-learning for ``X`` as in ``ML2DAC.fit``: meta-features are extracted from a
    standardised copy (like the MKR's datasets). ``cvi`` overrides the predicted CVI for the
    warmstart selection (the prediction is still reported)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2 or not np.all(np.isfinite(X)):
        raise ValueError("X must be a finite 2D array with at least 2 rows")
    values = MetaFeatureExtractor(**mkr.extractor_params).extract(normalize(X))
    vector = np.array([values[n] for n in mkr.feature_names], dtype=float)
    predicted, probabilities = mkr.predict_cvi(vector)
    neighbours = [(r.name, d) for r, d in mkr.nearest(vector, n_similar)]
    warmstarts, sources = mkr.select_warmstarts(vector, cvi or predicted, n_warmstarts, n_similar)
    return MetaLearningView(
        meta_features=values,
        scaled=mkr.scale(vector),
        cvi=predicted,
        cvi_probabilities=probabilities,
        neighbours=neighbours,
        warmstarts=warmstarts,
        warmstart_sources=sources,
        reference_distance=mkr.typical_neighbour_distance(),
    )


def meta_feature_shift(
    views: Sequence[MetaLearningView], names: Sequence[str], feature_names: Sequence[str]
) -> pd.DataFrame:
    """Change of every meta-feature relative to the first view, in MKR standard deviations.

    Rows: ``names`` (e.g. preprocessing stages), columns: meta-features. The first row is 0.
    A value of 1 means the stage moved that meta-feature by one standard deviation of the
    meta-datasets, i.e. a large change for similarity search and CVI prediction.
    """
    if len(views) != len(names):
        raise ValueError("Need one name per view")
    if not views:
        return pd.DataFrame(columns=list(feature_names))
    base = views[0].scaled
    return pd.DataFrame(
        [v.scaled - base for v in views], index=list(names), columns=list(feature_names)
    )
