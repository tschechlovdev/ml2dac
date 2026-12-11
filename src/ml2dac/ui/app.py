"""Streamlit application: generate/upload data, run ML2DAC and inspect the results.

Start with ``ml2dac-ui`` or ``streamlit run src/ml2dac/ui/app.py``.
"""

from __future__ import annotations

import logging
from importlib.util import find_spec

import numpy as np
import streamlit as st

from ml2dac.clustering_cs import ALGORITHM_NAMES
from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.experiments import compare_warm_cold
from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, NoValidClusteringError
from ml2dac.optimizers import TrialRecord
from ml2dac.ui.data_generator import GENERATORS, generate_dataset, parse_uploaded_table
from ml2dac.ui.visualizations import benchmark_table, convergence_figure, scatter_figure

LOGGER = logging.getLogger(__name__)

AUTO_CVI = "Auto-predict (meta-learning)"
MANUAL_CVI = "Manual selection"
GENERATE = "Generate synthetic data"
UPLOAD = "Upload CSV"


@st.cache_resource(show_spinner="Loading meta-knowledge repository ...")
def load_mkr() -> MetaKnowledgeRepository:
    return MetaKnowledgeRepository.default()


def optimizer_choices() -> list[str]:
    choices = ["optuna", "random"]
    if find_spec("smac") is not None:
        choices.append("smac")
    return choices


# -- sidebar: data -----------------------------------------------------------------------------
def dataset_sidebar() -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Render the dataset controls; returns ``(X, y, description)`` (``X`` is None on error)."""
    st.sidebar.header("1 · Dataset")
    source = st.sidebar.radio("Source", [GENERATE, UPLOAD], key="data_source")

    if source == UPLOAD:
        upload = st.sidebar.file_uploader("CSV file (numeric columns are used)", type=["csv"])
        if upload is None:
            st.sidebar.info("Upload a CSV file with at least 10 rows.")
            return None, None, ""
        label = st.sidebar.text_input("Ground-truth label column (optional)", value="").strip()
        try:
            X, y = parse_uploaded_table(upload.getvalue(), label or None)
        except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
            st.sidebar.error(f"Could not read the file: {exc}")
            return None, None, ""
        return X, y, upload.name

    kind = st.sidebar.selectbox(
        "Generator", list(GENERATORS), format_func=lambda k: GENERATORS[k].label, key="generator"
    )
    info = GENERATORS[kind]
    n_samples = st.sidebar.slider("Samples", 50, 2000, 300, step=50, key="n_samples")
    n_features = (
        st.sidebar.slider("Features", 2, 10, 2, key="n_features") if info.uses_n_features else 2
    )
    n_clusters = (
        st.sidebar.slider("True clusters", 2, 10, 3, key="n_clusters")
        if info.uses_n_clusters
        else 2
    )
    noise = (
        st.sidebar.slider("Noise / spread", 0.0, 3.0, 1.0, step=0.1, key="noise")
        if info.uses_noise
        else 1.0
    )
    seed = int(st.sidebar.number_input("Data seed", 0, 10_000, 0, key="data_seed"))
    try:
        X, y = generate_dataset(kind, n_samples, n_features, n_clusters, noise, seed)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return None, None, ""
    return X, y, f"{info.label} (n={n_samples}, d={X.shape[1]})"


# -- sidebar: AutoML ---------------------------------------------------------------------------
def automl_sidebar() -> dict:
    """Render the AutoML controls; returns keyword arguments for the run."""
    st.sidebar.header("2 · AutoML configuration")
    cvi_mode = st.sidebar.radio("CVI strategy", [AUTO_CVI, MANUAL_CVI], key="cvi_mode")
    cvi = "auto"
    if cvi_mode == MANUAL_CVI:
        cvi = st.sidebar.selectbox("Internal CVI", list(INTERNAL_CVIS), key="cvi")
    optimizer = st.sidebar.selectbox("Optimizer", optimizer_choices(), key="optimizer")
    n_trials = st.sidebar.slider("Optimizer iterations", 5, 200, 30, key="n_trials")
    n_warmstarts = st.sidebar.slider("Warmstart configurations", 0, 10, 5, key="n_warmstarts")
    algorithms = st.sidebar.multiselect(
        "Algorithms (search-space pruning)", list(ALGORITHM_NAMES),
        default=list(ALGORITHM_NAMES), key="algorithms",
    )  # fmt: skip
    max_clusters = st.sidebar.slider("Maximum number of clusters", 2, 30, 12, key="max_clusters")
    seed = int(st.sidebar.number_input("Optimizer seed", 0, 10_000, 0, key="opt_seed"))
    compare = st.sidebar.checkbox("Also run a cold start for comparison", key="compare")
    return {
        "cvi": cvi,
        "optimizer": optimizer,
        "n_trials": n_trials,
        "n_warmstarts": n_warmstarts,
        "algorithms": algorithms,
        "max_clusters": max_clusters,
        "seed": seed,
        "compare": compare,
    }


# -- running -----------------------------------------------------------------------------------
def run_automl(X: np.ndarray, y: np.ndarray | None, settings: dict) -> dict:
    """Execute ML2DAC (with a progress bar) and return everything the result tabs need."""
    n_trials = settings["n_trials"]
    progress = st.progress(0.0, text="Starting optimization ...")

    def on_trial(record: TrialRecord) -> None:
        progress.progress(
            min((record.number + 1) / n_trials, 1.0),
            text=f"Trial {record.number + 1}/{n_trials} · best so far {record.best_so_far:.4f}",
        )

    mkr = load_mkr()
    common = {
        "n_trials": n_trials,
        "algorithms": settings["algorithms"],
        "max_clusters": settings["max_clusters"],
    }
    model = ML2DAC(mkr, optimizer=settings["optimizer"], seed=settings["seed"])
    result = model.fit(
        X, n_warmstarts=settings["n_warmstarts"], cvi=settings["cvi"], callback=on_trial, **common
    )
    comparison = None
    if settings["compare"] and settings["n_warmstarts"] > 0:
        comparison = compare_warm_cold(
            X, mkr, n_warmstarts=settings["n_warmstarts"], cvi=result.cvi,
            optimizer=settings["optimizer"], seed=settings["seed"],
            algorithms=settings["algorithms"], max_clusters=settings["max_clusters"],
            n_trials=n_trials,
        )  # fmt: skip
    progress.empty()
    return {"X": X, "y": y, "result": result, "comparison": comparison}


# -- result views ------------------------------------------------------------------------------
def render_data_tab(X: np.ndarray, y: np.ndarray | None, description: str, dims: int) -> None:
    st.subheader(description)
    cols = st.columns(2 if y is not None else 1)
    cols[0].plotly_chart(scatter_figure(X, None, "Raw data", dims), width="stretch")
    if y is not None:
        cols[1].plotly_chart(scatter_figure(X, y, "Ground-truth labels", dims), width="stretch")
    else:
        st.caption("No ground-truth labels available - external CVIs (ARI/AMI) are skipped.")


def render_results_tab(run: dict, dims: int) -> None:
    result, X = run["result"], run["X"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best algorithm", result.best_config["algorithm"])
    c2.metric(f"Best {result.cvi}", f"{result.best_score:.4f}")
    c3.metric("Clusters found", int(len(np.unique(result.labels[result.labels != -1]))))
    st.caption(
        f"CVI {'predicted by meta-learning' if result.cvi_predicted else 'selected manually'}"
        f" · {len(result.warmstarts)} warmstart configuration(s)"
        f" from {', '.join(result.similar_datasets) or 'no meta-datasets'}"
        f" · {result.optimization.elapsed:.1f}s"
    )
    st.json(result.best_config, expanded=False)

    left, right = st.columns(2)
    left.plotly_chart(scatter_figure(X, result.labels, "Predicted clusters", dims), width="stretch")
    right.plotly_chart(convergence_figure(result.history, result.cvi), width="stretch")
    if result.cvi_probabilities:
        st.markdown("**CVI prediction probabilities**")
        st.bar_chart(result.cvi_probabilities)
    with st.expander("Optimization history"):
        history = result.history.copy()
        history["params"] = history["params"].astype(str)
        st.dataframe(history, width="stretch")


def render_benchmark_tab(run: dict) -> None:
    result, y = run["result"], run["y"]
    st.markdown("**Best clustering (normalised data)**")
    st.dataframe(
        benchmark_table(result.X_normalized, result.labels, y), hide_index=True,
        width="stretch",
    )  # fmt: skip
    st.caption("Davies-Bouldin: lower is better. Other CVIs: higher is better.")
    comparison = run["comparison"]
    if comparison is None:
        st.info("Enable 'Also run a cold start for comparison' to compare warm vs. cold start.")
        return
    st.markdown("**Warmstart vs. coldstart**")
    st.dataframe(comparison.summary(y), hide_index=True, width="stretch")
    st.line_chart(comparison.convergence().set_index("trial"))


def main() -> None:
    st.set_page_config(page_title="ML2DAC", page_icon="🧩", layout="wide")
    st.title("ML2DAC · AutoML for clustering")
    st.caption(
        "Meta-learning selects a suitable cluster validity index and warmstart configurations; "
        "an optimizer then searches algorithm and hyperparameters."
    )

    X, y, description = dataset_sidebar()
    settings = automl_sidebar()
    st.sidebar.header("3 · Display")
    dims = 3 if st.sidebar.radio("Plot dimensions", ["2D", "3D"], key="dims") == "3D" else 2

    if X is None:
        st.info("Choose or generate a dataset in the sidebar.")
        return
    if not settings["algorithms"]:
        st.sidebar.error("Select at least one algorithm.")
        return

    if st.sidebar.button("Run ML2DAC", type="primary", key="run_button"):
        with st.spinner("Running ML2DAC ..."):
            try:
                st.session_state["ml2dac_run"] = run_automl(X, y, settings)
            except (ValueError, NoValidClusteringError) as exc:
                st.session_state.pop("ml2dac_run", None)
                st.error(str(exc))
            except Exception:  # noqa: BLE001 - keep the app alive, details go to the log
                LOGGER.exception("ML2DAC run failed")
                st.session_state.pop("ml2dac_run", None)
                st.error("The run failed unexpectedly. Try other settings or a smaller dataset.")

    data_tab, result_tab, benchmark_tab = st.tabs(["Data", "Results", "Benchmark"])
    with data_tab:
        render_data_tab(X, y, description, dims)
    run = st.session_state.get("ml2dac_run")
    with result_tab:
        if run is None:
            st.info("Configure the search in the sidebar and press **Run ML2DAC**.")
        else:
            render_results_tab(run, dims)
    with benchmark_tab:
        if run is None:
            st.info("No results yet.")
        else:
            render_benchmark_tab(run)


main()
