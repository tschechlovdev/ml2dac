"""Compare clustering results across preprocessing stages.

Two modes, chosen by the user:

* ``"apply"``: take the top-k configurations of one ML2DAC run and apply them unchanged to the
  data of every stage. Cheap, but hyperparameters such as DBSCAN's ``eps`` depend on the scale
  of the data, so a configuration found on one stage can be meaningless on another.
* ``"rerun"``: run ML2DAC again on every stage (meta-learning, CVI prediction, search) and take
  that run's top-k configurations.

CVI scores are only comparable *within* a stage (different feature spaces); ARI against
ground truth, when available, is comparable across stages.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ml2dac.clustering_cs import ClusteringEvaluator, SearchSpace, config_key
from ml2dac.clustering_cs.config_space import Config
from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, ML2DACResult
from ml2dac.preprocessing import Stage

Mode = Literal["apply", "rerun"]
MODES: tuple[str, ...] = ("apply", "rerun")


@dataclass
class StageOutcome:
    """One configuration evaluated on one stage."""

    stage: str
    rank: int
    config: Config
    cvi: str
    score: float
    valid: bool
    n_clusters: int
    labels: np.ndarray = field(repr=False)
    X: np.ndarray = field(repr=False)
    ari: float | None = None


def top_configs(result: ML2DACResult, k: int = 3) -> list[Config]:
    """The ``k`` best distinct valid configurations of a run, best first.

    Configurations that only differ in hyperparameters but yield the same clustering (same
    score and number of clusters, e.g. MeanShift with a slightly different bandwidth) count
    once, so the top-k shows different results.
    """
    trials = sorted(
        (t for t in result.optimization.trials if t.valid),
        key=lambda t: t.score,
        reverse=True,
    )
    configs: list[Config] = []
    seen: set[str] = set()
    for trial in trials:
        keys = {config_key(trial.config), f"{trial.score:.9f}|{trial.n_clusters}"}
        if not keys & seen:
            seen |= keys
            configs.append(trial.config)
        if len(configs) == k:
            break
    return configs


def evaluate_stages(
    stages: Sequence[Stage],
    mode: Mode,
    base: ML2DACResult,
    k: int = 3,
    y_per_stage: Sequence[np.ndarray | None] | None = None,
    mkr: MetaKnowledgeRepository | None = None,
    max_clusters: int = 12,
    algorithms: list[str] | None = None,
    optimizer: str = "optuna",
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
    **fit_kwargs,
) -> list[StageOutcome]:
    """Evaluate the top-``k`` configurations on every stage (see module docstring)."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10")
    y_per_stage = list(y_per_stage) if y_per_stage is not None else [None] * len(stages)
    if len(y_per_stage) != len(stages):
        raise ValueError("Need one label array (or None) per stage")

    outcomes: list[StageOutcome] = []
    base_configs = top_configs(base, k)
    for i, (stage, y) in enumerate(zip(stages, y_per_stage, strict=True)):
        if mode == "apply":
            cvi, configs = base.cvi, base_configs
        else:
            run = ML2DAC(mkr, optimizer=optimizer, seed=seed, normalize=False).fit(
                stage.X, max_clusters=max_clusters, algorithms=algorithms, **fit_kwargs
            )
            cvi, configs = run.cvi, top_configs(run, k)
        evaluator = ClusteringEvaluator(stage.X, SearchSpace(max_clusters), cvi=cvi, seed=seed)
        for rank, config in enumerate(configs, start=1):
            ev = evaluator(config)
            ari = None
            if y is not None and len(y) == len(stage.X):
                ari = float(adjusted_rand_score(y, ev.labels))
            outcomes.append(
                StageOutcome(
                    stage=stage.name,
                    rank=rank,
                    config=config,
                    cvi=cvi,
                    score=float(ev.score),
                    valid=ev.valid,
                    n_clusters=ev.n_clusters,
                    labels=ev.labels,
                    X=stage.X,
                    ari=ari,
                )
            )
        if progress is not None:
            progress(i + 1, len(stages))
    return outcomes
