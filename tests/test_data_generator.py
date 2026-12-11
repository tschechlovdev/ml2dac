"""Synthetic data generation and CSV parsing used by the UI."""

from __future__ import annotations

import numpy as np
import pytest

from ml2dac.ui.data_generator import GENERATORS, generate_dataset, parse_uploaded_table


@pytest.mark.parametrize("kind", list(GENERATORS))
def test_generators_shapes_and_labels(kind) -> None:
    X, y = generate_dataset(kind, n_samples=120, n_features=4, n_clusters=3, noise=1.0, seed=1)
    assert X.shape[0] == y.shape[0] == 120
    assert np.all(np.isfinite(X))
    assert X.shape[1] == (4 if GENERATORS[kind].uses_n_features else 2)
    assert len(np.unique(y)) == (3 if GENERATORS[kind].uses_n_clusters else 2)


@pytest.mark.parametrize("kind", list(GENERATORS))
def test_generators_are_seeded(kind) -> None:
    a = generate_dataset(kind, 80, 3, 3, 1.0, seed=3)[0]
    b = generate_dataset(kind, 80, 3, 3, 1.0, seed=3)[0]
    c = generate_dataset(kind, 80, 3, 3, 1.0, seed=4)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_noise_increases_spread() -> None:
    low = generate_dataset("moons", 300, noise=0.1, seed=0)[0]
    high = generate_dataset("moons", 300, noise=5.0, seed=0)[0]
    assert high.std() > low.std()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "bogus"},
        {"kind": "blobs", "n_samples": 5},
        {"kind": "blobs", "n_features": 1},
        {"kind": "blobs", "n_clusters": 1},
        {"kind": "blobs", "n_samples": 20, "n_clusters": 11},
        {"kind": "blobs", "noise": -1.0},
    ],
)
def test_generator_validation(kwargs) -> None:
    with pytest.raises(ValueError):
        generate_dataset(**kwargs)


def test_parse_uploaded_table_with_labels() -> None:
    rows = "\n".join(f"{i},{i * 2},{'a' if i % 2 else 'b'},x{i}" for i in range(20))
    content = f"f1,f2,label,name\n{rows}\n".encode()
    X, y = parse_uploaded_table(content, label_column="label")
    assert X.shape == (20, 2)
    assert set(y) == {0, 1}


def test_parse_uploaded_table_without_labels_and_missing_values() -> None:
    lines = ["a,b"] + [f"{i},{i}" for i in range(15)] + [",1"]
    X, y = parse_uploaded_table("\n".join(lines).encode())
    assert X.shape == (15, 2) and y is None


def test_parse_uploaded_table_errors() -> None:
    with pytest.raises(ValueError, match="not found"):
        parse_uploaded_table(b"a,b\n1,2\n", label_column="zzz")
    with pytest.raises(ValueError, match="at least 10 rows"):
        parse_uploaded_table(b"a,b\n1,2\n3,4\n")


def test_parse_uploaded_table_drops_infinite_values() -> None:
    lines = ["a,b"] + [f"{i},{i}" for i in range(12)] + ["inf,1", "1,-inf"]
    X, _ = parse_uploaded_table("\n".join(lines).encode())
    assert X.shape == (12, 2) and np.all(np.isfinite(X))
