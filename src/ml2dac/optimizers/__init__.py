"""Optimization backends."""

from __future__ import annotations

from ml2dac.clustering_cs.config_space import SearchSpace
from ml2dac.optimizers.base import OptimizationResult, Optimizer, TrialRecord
from ml2dac.optimizers.optuna_optimizer import OptunaOptimizer, RandomOptimizer

OPTIMIZER_NAMES = ("optuna", "random", "smac")


def make_optimizer(name: str, space: SearchSpace, seed: int = 0) -> Optimizer:
    """Instantiate an optimizer backend by name (``optuna``, ``random`` or ``smac``)."""
    if name == "optuna":
        return OptunaOptimizer(space, seed)
    if name == "random":
        return RandomOptimizer(space, seed)
    if name == "smac":
        from ml2dac.optimizers.smac_optimizer import SMACOptimizer

        return SMACOptimizer(space, seed)
    raise ValueError(f"Unknown optimizer '{name}'. Choose from {OPTIMIZER_NAMES}.")


__all__ = [
    "Optimizer",
    "OptimizationResult",
    "TrialRecord",
    "OptunaOptimizer",
    "RandomOptimizer",
    "OPTIMIZER_NAMES",
    "make_optimizer",
]
