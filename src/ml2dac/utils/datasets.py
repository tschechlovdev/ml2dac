"""Small real-world example datasets that ship with ml2dac (no download, no network)."""

from __future__ import annotations

from importlib import resources

import pandas as pd
from sklearn.utils import Bunch

ZOO_SOURCE = (
    "Zoo dataset, UCI Machine Learning Repository (R. Forsyth, 1990), "
    "https://doi.org/10.24432/C5R59V, CC BY 4.0"
)


def load_zoo(as_frame: bool = True) -> Bunch:
    """101 animals with 16 attributes; ``target`` is the animal type (7 classes).

    Same interface as the scikit-learn loaders (``data``, ``target``, ``feature_names``).
    """
    path = resources.files("ml2dac") / "data" / "examples" / "zoo.csv"
    with path.open() as fh:
        df = pd.read_csv(fh)
    data = df.drop(columns="class")
    target = df["class"].rename("target")
    return Bunch(
        data=data if as_frame else data.to_numpy(),
        target=target if as_frame else target.to_numpy(),
        feature_names=list(data.columns),
        DESCR=ZOO_SOURCE,
    )
