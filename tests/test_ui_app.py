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
        "ARI vs. ground truth",  # generated data has ground truth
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


def _widget(elements, prefix: str):
    """The widget whose key starts with ``prefix`` (keys include the current dataset)."""
    return next(e for e in elements if str(e.key or "").startswith(prefix))


def _steps(at: AppTest) -> list[dict]:
    return at.session_state["pipeline_steps"]


def _add_step(at: AppTest, kind: str) -> None:
    _widget(at.selectbox, "add_kind|").select(kind).run()
    _widget(at.button, "add|").click().run()


def _small_run(at: AppTest) -> None:
    at.sidebar.slider(key="n_trials").set_value(5)
    at.sidebar.slider(key="n_samples").set_value(100)
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_default_is_no_preprocessing(at: AppTest) -> None:
    prep = at.tabs[1]
    assert not at.exception and not prep.error
    assert any("No steps" in c.value for c in prep.caption)
    assert len(prep.dataframe) >= 1  # editable column plan (st.data_editor)
    _small_run(at)
    run = at.session_state["ml2dac_run"]
    from ml2dac.ui.data_generator import generate_dataset

    X, _ = generate_dataset("blobs", 100, 2, 3, 1.0, 0)
    np.testing.assert_allclose(run["X"], X)  # raw data, no scaling anywhere
    np.testing.assert_allclose(run["result"].X_normalized, X)
    assert run["preprocessing"]["steps"] == []


def test_messy_data_requires_explicit_missing_value_handling(at: AppTest) -> None:
    at.sidebar.checkbox(key="messy").check().run()
    assert not at.exception
    assert any("Injected data-quality problems" in i.value for i in at.tabs[0].info)
    assert any("Missing values in feature column(s) x1" in e.value for e in at.tabs[1].error)
    at.sidebar.button(key="run_button").click().run()
    assert any("Fix the preprocessing plan" in e.value for e in at.sidebar.error)
    assert "ml2dac_run" not in at.session_state


def test_steps_can_be_added_configured_reordered_and_removed(at: AppTest) -> None:
    _add_step(at, "scaling")
    _add_step(at, "outliers")
    assert [s["kind"] for s in _steps(at)] == ["scaling", "outliers"]
    assert not any(str(b.key).startswith("add|") for b in at.button)  # both kinds used
    _widget(at.selectbox, "method|").select("min-max").run()  # first step: scaling
    _widget(at.number_input, "low|min-max|").set_value(-1.0).run()
    up = [b for b in at.button if str(b.key).startswith("up|")][1]
    up.click().run()
    assert [s["kind"] for s in _steps(at)] == ["outliers", "scaling"]
    _small_run(at)
    run = at.session_state["ml2dac_run"]
    assert [s["kind"] for s in run["preprocessing"]["steps"]] == ["outliers", "scaling"]
    assert run["preprocessing"]["steps"][1]["params"] == {"low": -1.0, "high": 1.0}
    assert run["X"].min() == pytest.approx(-1.0) and run["X"].max() == pytest.approx(1.0)
    _widget(at.button, "remove|").click().run()
    assert [s["kind"] for s in _steps(at)] == ["scaling"]


def test_changed_plan_marks_results_as_stale(at: AppTest) -> None:
    _small_run(at)
    assert not any("plan changed" in i.value for i in at.tabs[2].info)
    _add_step(at, "scaling")
    assert any("plan changed" in i.value for i in at.tabs[2].info)


@pytest.mark.parametrize(("mode", "k"), [("apply", 2), ("rerun", 1)])
def test_stage_comparison(at: AppTest, mode: str, k: int) -> None:
    _add_step(at, "scaling")
    _add_step(at, "outliers")
    # clean blobs have no IQR outliers; Isolation Forest always removes its contamination share
    [w for w in at.selectbox if str(w.key).startswith("method|")][1].select("isolation forest")
    _small_run(at)
    at.radio(key="stage_mode").set_value(mode)
    at.slider(key="stage_k").set_value(k)
    at.button(key="stage_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    outcomes = at.session_state["stage_comparison"]["outcomes"]
    assert len(outcomes) == 3 * k  # Columns, Scaling, Outliers
    assert [o.stage.split(" · ")[0] for o in outcomes[::k]] == ["Columns", "Scaling", "Outliers"]
    assert "Isolation forest" in outcomes[-1].stage
    assert all(o.ari is not None for o in outcomes)  # generator ground truth per stage
    assert len(outcomes[-1].labels) < len(outcomes[0].labels)  # outlier rows removed


def test_stage_comparison_needs_pipeline_steps(at: AppTest) -> None:
    _small_run(at)
    assert any("Add pipeline steps" in i.value for i in at.tabs[2].info)


def test_meta_learning_per_stage_is_shown_live(at: AppTest) -> None:
    prep = at.tabs[1]
    assert any("Meta-learning per stage" in m.value for m in prep.markdown)
    assert any("Add pipeline steps to see" in c.value for c in prep.caption)
    assert not any("outside the meta-knowledge" in w.value for w in prep.warning)
    _add_step(at, "outliers")
    prep = at.tabs[1]
    assert not at.exception
    assert not any("Add pipeline steps to see" in c.value for c in prep.caption)
    assert len(prep.get("plotly_chart")) >= 3  # before/after, CVI per stage, meta-feature shift


def test_example_dataset_with_ground_truth_and_cvi_comparison(at: AppTest) -> None:
    at.sidebar.radio(key="data_source").set_value("Example dataset (real data)").run()
    at.sidebar.selectbox(key="example").select("iris").run()
    assert not at.exception
    assert any("150 flowers" in c.value for c in at.sidebar.caption)
    at.sidebar.slider(key="n_trials").set_value(5).run()
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    run = at.session_state["ml2dac_run"]
    assert len(run["y"]) == len(run["X"]) == 150
    assert "ARI vs. ground truth" in {m.label for m in at.tabs[2].metric}
    at.button(key="cvi_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    outcomes = at.session_state["cvi_comparison"]["outcomes"]
    assert len(outcomes) == 7 and sum(o.predicted for o in outcomes) == 1
    tables = [df.value for df in at.tabs[2].dataframe if "ARI" in df.value.columns]
    assert any("(predicted)" in str(v) for v in tables[0]["CVI"])


def test_cvi_ranking_and_alternatives(at: AppTest) -> None:
    at.sidebar.radio(key="data_source").set_value("Example dataset (real data)").run()
    at.sidebar.selectbox(key="example").select("iris").run()
    at.sidebar.slider(key="n_trials").set_value(5).run()
    at.sidebar.button(key="run_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    used = at.session_state["ml2dac_run"]["result"].cvi
    ranking = next(df.value for df in at.tabs[2].dataframe if "probability" in df.value.columns)
    assert len(ranking) == 7 and any(f"{used} (used)" == v for v in ranking["CVI"])
    chosen = at.multiselect(key="alt_cvis").value
    assert 1 <= len(chosen) <= 3 and used not in chosen
    at.multiselect(key="alt_cvis").set_value(chosen[:1]).run()
    at.button(key="alt_button").click().run()
    assert not at.exception, [e.value for e in at.exception]
    report = at.session_state["cvi_alternatives"]["report"]
    assert [a.cvi for a in report.alternatives] == [used, chosen[0]]
    assert report.ari_truth is not None
    at.button(key=f"alt_use_{chosen[0]}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["ml2dac_run"]["result"].cvi == chosen[0]
    assert at.session_state["cvi_alternatives"]["used"] == chosen[0]
