"""Meta-learning: meta-features, meta-knowledge repository, learning and application phase."""

from ml2dac.meta_learning.alternatives import (
    AlternativesReport,
    CVIRanking,
    rank_cvis,
    run_alternatives,
)
from ml2dac.meta_learning.application_phase import ML2DAC, ML2DACResult, NoValidClusteringError
from ml2dac.meta_learning.explain import MetaLearningView, explain_meta_learning, meta_feature_shift
from ml2dac.meta_learning.learning_phase import LearningPhase
from ml2dac.meta_learning.meta_feature_extractor import MetaFeatureExtractor, hopkins_statistic
from ml2dac.meta_learning.mkr import MetaDatasetRecord, MetaKnowledgeRepository

__all__ = [
    "AlternativesReport",
    "CVIRanking",
    "rank_cvis",
    "run_alternatives",
    "ML2DAC",
    "ML2DACResult",
    "NoValidClusteringError",
    "LearningPhase",
    "MetaFeatureExtractor",
    "MetaKnowledgeRepository",
    "MetaDatasetRecord",
    "MetaLearningView",
    "explain_meta_learning",
    "hopkins_statistic",
    "meta_feature_shift",
]
