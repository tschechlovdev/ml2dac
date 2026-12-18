"""The Zoo example dataset shipped with ml2dac."""

from importlib import resources

import numpy as np

from ml2dac.ui.data_generator import EXAMPLES, load_example
from ml2dac.utils.datasets import load_zoo


def test_zoo_file_is_a_real_csv_not_an_lfs_pointer():
    text = (resources.files("ml2dac") / "data" / "examples" / "zoo.csv").read_text()
    assert text.startswith("hair,feathers,eggs,milk")
    assert "git-lfs" not in text


def test_load_zoo():
    bunch = load_zoo()
    assert bunch.data.shape == (101, 16)
    assert not bunch.data.isna().any().any()
    assert sorted(np.unique(bunch.target)) == [1, 2, 3, 4, 5, 6, 7]
    assert "class" not in bunch.data.columns
    assert "CC BY 4.0" in bunch.DESCR


def test_zoo_in_ui_examples():
    assert "zoo" in EXAMPLES
    df, y = load_example("zoo")
    assert df.shape == (101, 16) and len(y) == 101
