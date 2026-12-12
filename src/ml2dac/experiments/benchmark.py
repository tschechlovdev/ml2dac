"""Warmstart vs. coldstart benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, ML2DACResult


@dataclass
class WarmColdComparison:
    """Results of an identical search with and without meta-learned warmstarts."""

    warm: ML2DACResult
    cold: ML2DACResult

    def convergence(self) -> pd.DataFrame:
        """Best-so-far score per trial for both runs (columns ``warmstart``/``coldstart``)."""
        n = max(len(self.warm.history), len(self.cold.history))

        def padded(result: ML2DACResult) -> np.ndarray:
            values = result.history["best_so_far"].to_numpy(dtype=float)
            return np.pad(values, (0, n - len(values)), mode="edge")

        return pd.DataFrame(
            {"trial": np.arange(n), "warmstart": padded(self.warm), "coldstart": padded(self.cold)}
        )

    def summary(self, labels_true: np.ndarray | None = None) -> pd.DataFrame:
        """One row per strategy: CVI, best score, trials until the best score, optional ARI."""
        rows = []
        for name, result in (("warmstart", self.warm), ("coldstart", self.cold)):
            history = result.history
            first_best = int(history.index[history["best_so_far"] >= result.best_score][0])
            row = {
                "strategy": name,
                "cvi": result.cvi,
                "best_score": result.best_score,
                "trials_to_best": first_best + 1,
                "algorithm": result.best_config["algorithm"],
            }
            if labels_true is not None:
                row["ari"] = result.evaluate(labels_true)["ari"]
            rows.append(row)
        return pd.DataFrame(rows)


def compare_warm_cold(
    X: np.ndarray,
    mkr: MetaKnowledgeRepository | None = None,
    n_trials: int = 30,
    n_warmstarts: int = 5,
    cvi: str = "auto",
    optimizer: str = "optuna",
    seed: int = 0,
    normalize: bool = True,
    **fit_kwargs,
) -> WarmColdComparison:
    """Run ML2DAC twice on ``X``: with ``n_warmstarts`` warmstarts and without any.

    Both runs use the same CVI (predicted once if ``cvi="auto"``), optimizer and seed.
    ``normalize=False`` keeps ``X`` as it is (e.g. after explicit preprocessing).
    """
    mkr = mkr or MetaKnowledgeRepository.default()
    warm = ML2DAC(mkr, optimizer=optimizer, seed=seed, normalize=normalize).fit(
        X, n_trials=n_trials, n_warmstarts=n_warmstarts, cvi=cvi, **fit_kwargs
    )
    cold = ML2DAC(mkr, optimizer=optimizer, seed=seed, normalize=normalize).fit(
        X, n_trials=n_trials, n_warmstarts=0, cvi=warm.cvi, **fit_kwargs
    )
    return WarmColdComparison(warm=warm, cold=cold)
