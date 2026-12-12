"""Streamlit app (via ``streamlit.testing``) and the ``ml2dac-ui`` launcher."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ml2dac.ui.cli import APP_PATH, build_command, main  # noqa: E402

TIMEOUT = 120


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()


def test_initial_render_shows_generated_data(at: AppTest) -> None:
    assert not at.exception
    assert at.title[0].value.startswith("ML2DAC")
    assert at.sidebar.selectbox(key="generator").value == "blobs"
    assert [t.label for t in at.tabs] == ["Data", "Preprocessing", "Results", "Benchmark"]
    assert not at.sidebar.button(key="run_button").value  # not clicked yet


def test_generator_controls_follow_selected_generator(at: AppTest) -> None:
    keys = {s.key for s in at.sidebar.slider}
    assert {"n_samples", "n_features", "n_clusters", "noise"} <= keys
    at.sidebar.selectbox(key="generator").select("moons").run()
    assert not at.exception
    keys = {s.key for s in at.sidebar.slider}
    assert "n_features" not in keys and "n_clusters" not in keys and "noise" in keys


def test_manual_cvi_shows_cvi_selector(at: AppTest) -> None:
    assert "cvi" not in {s.key for s in at.sidebar.selectbox}
    at.sidebar.radio(key="cvi_mode").set_value("Manual selection").run()
    assert at.sidebar.selectbox(key="cvi").value == "silhouette"


def test_run_displays_results(at: AppTest) -> None:
    at.sidebar.slider(key="n_trials").set_value(8)
    at.sidebar.slider(key="n_samples").set_value(150)
    at.sidebar.checkbox(key="compare").check()
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error
    result = at.session_state["ml2dac_run"]["result"]
    assert len(result.history) == 8
    assert {m.label for m in at.tabs[2].metric} == {
        "Best algorithm",
        f"Best {result.cvi}",
        "Clusters found",
    }
    assert at.session_state["ml2dac_run"]["comparison"] is not None
    assert any("Warmstart vs. coldstart" in m.value for m in at.markdown)


def test_run_with_manual_cvi_cold_start(at: AppTest) -> None:
    at.sidebar.radio(key="cvi_mode").set_value("Manual selection").run()
    at.sidebar.selectbox(key="cvi").select("calinski_harabasz")
    at.sidebar.slider(key="n_trials").set_value(5)
    at.sidebar.slider(key="n_warmstarts").set_value(0)
    at.sidebar.slider(key="n_samples").set_value(100)
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception
    result = at.session_state["ml2dac_run"]["result"]
    assert result.cvi == "calinski_harabasz" and not result.cvi_predicted
    assert result.warmstarts == []


def test_empty_algorithm_selection_is_reported(at: AppTest) -> None:
    at.sidebar.multiselect(key="algorithms").set_value([]).run()
    assert not at.exception
    assert any("at least one algorithm" in e.value for e in at.sidebar.error)


def test_upload_source_without_file_prompts(at: AppTest) -> None:
    at.sidebar.radio(key="data_source").set_value("Upload CSV").run()
    assert not at.exception
    assert any("Choose or generate" in i.value for i in at.info)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError("bad input"), "bad input"),
        (RuntimeError("secret internals"), "failed unexpectedly"),
    ],
)
def test_run_failures_are_reported_without_crashing(at: AppTest, monkeypatch, error, expected):
    from ml2dac.meta_learning import ML2DAC

    def boom(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(ML2DAC, "fit", boom)
    at.sidebar.slider(key="n_samples").set_value(100)
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception
    assert any(expected in e.value for e in at.error)
    assert all("secret internals" not in e.value for e in at.error)
    assert "ml2dac_run" not in at.session_state


# -- launcher ----------------------------------------------------------------------------------
def test_app_path_exists() -> None:
    assert Path(APP_PATH).is_file()


def test_build_command_binds_to_localhost_by_default() -> None:
    cmd = build_command("127.0.0.1", 8600, ["--theme.base", "dark"])
    assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--server.port") + 1] == "8600"
    assert cmd[-2:] == ["--theme.base", "dark"]


def test_main_invokes_streamlit(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("ml2dac.ui.cli.subprocess.call", lambda cmd: calls.append(cmd) or 0)
    assert main(["--port", "9000", "--server.headless", "true"]) == 0
    cmd = calls[0]
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--server.port") + 1] == "9000"
    assert "--server.headless" in cmd


def test_preprocessing_tab_shows_plan_and_pipeline(at: AppTest) -> None:
    prep = at.tabs[1]
    assert not at.exception
    assert len(prep.dataframe) >= 1  # editable plan (st.data_editor)
    assert any(str(k).startswith("plan_numeric|") for k in at.session_state.keys())
    assert at.selectbox(key="scaling").value == "standard"
    assert at.selectbox(key="outliers").value == "keep"
    assert any("Pipeline" in m.value for m in prep.markdown)
    assert {m.label for m in prep.metric} == {"Rows", "Input columns", "Features for clustering"}


def test_messy_data_runs_end_to_end_with_explicit_preprocessing(at: AppTest) -> None:
    at.sidebar.checkbox(key="messy").check().run()
    assert not at.exception
    assert any("Injected data-quality problems" in i.value for i in at.tabs[0].info)
    at.selectbox(key="outliers").select("remove rows").run()
    assert any("rows removed" in w.value for w in at.tabs[1].warning)
    at.selectbox(key="scaling").select("min-max")
    at.sidebar.slider(key="n_trials").set_value(6)
    at.sidebar.slider(key="n_samples").set_value(150)
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error
    run = at.session_state["ml2dac_run"]
    X = run["X"]
    assert np.all(np.isfinite(X)) and X.min() == pytest.approx(0) and X.max() == pytest.approx(1)
    assert len(run["y"]) == len(X) < 150  # outlier rows removed, labels aligned
    assert X.shape[1] == 2 + 3  # x1, x2 + one-hot segment (record_id ignored)
    assert run["preprocessing"]["scaling"] == "min-max"
    assert run["result"].X_normalized is not None
    np.testing.assert_allclose(run["result"].X_normalized, X)  # no second scaling in ML2DAC


def test_changed_plan_marks_results_as_stale(at: AppTest) -> None:
    at.sidebar.slider(key="n_trials").set_value(5)
    at.sidebar.slider(key="n_samples").set_value(100)
    at.sidebar.button(key="run_button").click().run()
    assert not any("plan changed" in i.value for i in at.tabs[2].info)
    at.selectbox(key="scaling").select("robust").run()
    assert any("plan changed" in i.value for i in at.tabs[2].info)
