"""The example script must keep working."""

from __future__ import annotations

import runpy
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_clustering.py"


def test_demo_runs(capsys) -> None:
    namespace = runpy.run_path(str(DEMO), run_name="demo")
    namespace["main"](["--trials", "6"])
    out = capsys.readouterr().out
    assert "== Basic ==" in out
    assert "Best configuration" in out
    assert "warmstart" in out and "coldstart" in out
