"""SMAC3 optimizer backend (optional dependency: ``pip install ml2dac[smac]``)."""

from __future__ import annotations

import tempfile
import warnings

from ml2dac.clustering_cs.config_space import Config
from ml2dac.optimizers.base import Optimizer, TimeLimitReached, _Tracker


class SMACOptimizer(Optimizer):
    """Random-forest based Bayesian optimization with SMAC3."""

    name = "smac"

    def _run(self, tracker: _Tracker, n_trials: int, warmstarts: list[Config]) -> None:
        try:
            from ConfigSpace import Configuration
            from smac import HyperparameterOptimizationFacade as HPO
            from smac import Scenario
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("SMAC backend requires `pip install ml2dac[smac]`") from exc

        cs = self.space.to_configspace()

        def target(config, seed: int = 0) -> float:  # noqa: ARG001
            flat = dict(config)
            try:
                return -tracker(self.space.from_flat(flat))
            except TimeLimitReached:
                return 1e6  # SMAC stops via walltime_limit; keep the run well-formed

        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scenario = Scenario(
                cs,
                deterministic=True,
                n_trials=n_trials,
                walltime_limit=tracker.time_limit or float("inf"),
                seed=self.seed,
                output_directory=tmp,
            )
            extra = [Configuration(cs, values=self.space.to_flat(w)) for w in warmstarts]
            initial = HPO.get_initial_design(
                scenario, n_configs=max(1, min(5, n_trials // 3)), additional_configs=extra
            )
            smac = HPO(
                scenario,
                target,
                initial_design=initial,
                overwrite=True,
                logging_level=40,
            )
            try:
                smac.optimize()
            except TimeLimitReached:
                pass
