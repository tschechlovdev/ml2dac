"""Basic and advanced programmatic use of ML2DAC.

Run with ``python examples/demo_clustering.py [--trials 30]``.
"""

from __future__ import annotations

import argparse

from sklearn.datasets import make_moons

from ml2dac import ML2DAC, MetaKnowledgeRepository
from ml2dac.experiments import compare_warm_cold
from ml2dac.ui.data_generator import generate_dataset


def basic(n_trials: int) -> None:
    """Fully automatic: predict the CVI, warmstart from the default MKR, optimize."""
    X, y = generate_dataset("blobs", n_samples=300, n_features=2, n_clusters=4, noise=0.5, seed=1)
    result = ML2DAC().fit(X, n_trials=n_trials)

    print("== Basic ==")
    print(f"CVI (predicted):   {result.cvi}")
    print(f"Best configuration: {result.best_config}")
    print(f"Best {result.cvi} score: {result.best_score:.3f}")
    print(f"Similar meta-datasets: {result.similar_datasets}")
    print(f"ARI vs. ground truth: {result.evaluate(y)['ari']:.3f}")


def advanced(n_trials: int) -> None:
    """Manual CVI, restricted search space, own random-search optimizer, warm vs. cold start."""
    X, y = make_moons(n_samples=300, noise=0.06, random_state=0)
    mkr = MetaKnowledgeRepository.default()

    model = ML2DAC(mkr, optimizer="random", seed=3)
    result = model.fit(
        X,
        n_trials=n_trials,
        n_warmstarts=0,
        cvi="silhouette",
        algorithms=["kmeans", "agglomerative", "dbscan", "spectral"],
        max_clusters=6,
    )
    print("\n== Advanced: restricted search space ==")
    print(f"Best configuration: {result.best_config}")
    print(result.history.sort_values("score", ascending=False).head(3)[["algorithm", "score"]])

    comparison = compare_warm_cold(X, mkr, n_trials=n_trials, n_warmstarts=5, seed=0)
    print("\n== Advanced: warmstart vs. coldstart ==")
    print(comparison.summary(y).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30, help="optimizer iterations per run")
    args = parser.parse_args(argv)
    basic(args.trials)
    advanced(args.trials)


if __name__ == "__main__":
    main()
