"""Optuna-based Bayesian optimizer (TPE) with warmstart support."""

from __future__ import annotations

import warnings

import numpy as np
import optuna

from ml2dac.clustering_cs.config_space import Config
from ml2dac.optimizers.base import Optimizer, TimeLimitReached, _Tracker


class OptunaOptimizer(Optimizer):
    """Tree-structured Parzen Estimator over the conditional CASH space.

    Warmstart configurations are enqueued as the first trials.
    """

    name = "optuna"

    def __init__(self, space, seed: int = 0, sampler: str = "tpe") -> None:
        super().__init__(space, seed)
        if sampler not in {"tpe", "random"}:
            raise ValueError("sampler must be 'tpe' or 'random'")
        self.sampler = sampler

    def _make_sampler(self, n_warm: int) -> optuna.samplers.BaseSampler:
        if self.sampler == "random":
            return optuna.samplers.RandomSampler(seed=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return optuna.samplers.TPESampler(
                seed=self.seed,
                multivariate=True,
                group=True,
                n_startup_trials=max(5, n_warm),
            )

    def _run(self, tracker: _Tracker, n_trials: int, warmstarts: list[Config]) -> None:
        previous = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                study = optuna.create_study(
                    direction="maximize", sampler=self._make_sampler(len(warmstarts))
                )
                for config in warmstarts:
                    study.enqueue_trial(self.space.to_flat(config))

                def objective(trial: optuna.Trial) -> float:
                    try:
                        return tracker(self.space.suggest(trial))
                    except TimeLimitReached:
                        # stop gracefully: no failed trial, no traceback in the logs
                        study.stop()
                        raise optuna.TrialPruned from None

                study.optimize(objective, n_trials=n_trials, catch=())
        finally:
            optuna.logging.set_verbosity(previous)


class RandomOptimizer(Optimizer):
    """Uniform random search (sanity-check baseline)."""

    name = "random"

    def _run(self, tracker: _Tracker, n_trials: int, warmstarts: list[Config]) -> None:
        rng = np.random.default_rng(self.seed)
        try:
            for i in range(n_trials):
                config = warmstarts[i] if i < len(warmstarts) else self.space.sample(rng)
                tracker(config)
        except TimeLimitReached:
            pass
