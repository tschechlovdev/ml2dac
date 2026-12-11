"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from ml2dac.meta_learning import MetaKnowledgeRepository


@pytest.fixture(scope="session")
def blobs() -> tuple[np.ndarray, np.ndarray]:
    """Three well separated Gaussian blobs."""
    return make_blobs(n_samples=180, centers=3, cluster_std=0.5, random_state=3)


@pytest.fixture(scope="session")
def default_mkr() -> MetaKnowledgeRepository:
    return MetaKnowledgeRepository.default()
