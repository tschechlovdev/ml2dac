"""Streamlit application: load data, preprocess it explicitly, run ML2DAC and inspect results.

Start with ``ml2dac-ui`` or ``streamlit run src/ml2dac/ui/app.py``.
"""

from __future__ import annotations

import logging
from importlib.util import find_spec

import numpy as np
import pandas as pd
import streamlit as st

from ml2dac.clustering_cs import ALGORITHM_NAMES
from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.experiments import compare_warm_cold
from ml2dac.meta_learning import ML2DAC, MetaKnowledgeRepository, NoValidClusteringError
from ml2dac.optimizers import TrialRecord
from ml2dac.preprocessing import (
    CATEGORICAL_MISSING,
    ENCODINGS,
    NUMERIC_MISSING,
    OUTLIER_STRATEGIES,
    ROLES,
    SCALINGS,
    ColumnPlan,
    PreprocessingConfig,
    PreprocessingResult,
    Preprocessor,
    default_config,
    profile_dataframe,
)
from ml2dac.ui.data_generator import (
    GENERATORS,
    MESSY_DESCRIPTION,
    generate_dataset,
    make_messy,
    read_uploaded_dataframe,
)
from ml2dac.ui.visualizations import (
    benchmark_table,
    convergence_figure,
    feature_comparison_figure,
    md_escape,
    scatter_figure,
)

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
def dataset_sidebar() -> dict | None:
    """Render the dataset controls.

    Returns ``{"df", "y", "X_clean", "description"}`` or ``None`` on error. ``df`` is the raw
    table that goes into preprocessing, ``y`` generator ground truth (``None`` for uploads),
    ``X_clean`` the generated data before any data-quality problems were injected.
    """
    st.sidebar.header("1 · Dataset")
    source = st.sidebar.radio("Source", [GENERATE, UPLOAD], key="data_source")

    if source == UPLOAD:
        upload = st.sidebar.file_uploader("CSV file", type=["csv"])
        if upload is None:
            st.sidebar.info("Upload a CSV file with at least 10 rows.")
            return None
        try:
            df = read_uploaded_dataframe(upload.getvalue())
        except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
            st.sidebar.error(f"Could not read the file: {exc}")
            return None
        st.sidebar.caption("Choose features and an optional label column under Preprocessing.")
        return {"df": df, "y": None, "X_clean": None, "description": upload.name}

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
    messy = st.sidebar.checkbox(
        "Make the data messy (preprocessing demo)",
        key="messy",
        help="Injects " + MESSY_DESCRIPTION + ".",
    )
    try:
        X, y = generate_dataset(kind, n_samples, n_features, n_clusters, noise, seed)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return None
    if messy:
        df = make_messy(X, y, seed=seed)
    else:
        df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(X.shape[1])])
    description = f"{info.label} (n={n_samples}, d={X.shape[1]}){' · messy' if messy else ''}"
    return {"df": df, "y": y, "X_clean": X, "description": description}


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


# -- preprocessing -----------------------------------------------------------------------------
def _data_key(df: pd.DataFrame, description: str) -> str:
    """Identifies the current dataset; the preprocessing plan resets when it changes."""
    digest = pd.util.hash_pandas_object(df, index=True).sum()
    return f"{description}|{df.shape}|{int(digest) % 10**12}"


def preprocessing_controls(df: pd.DataFrame, data_key: str) -> PreprocessingConfig:
    """Profile + editable plan per column + global options; returns the chosen config."""
    defaults = default_config(df)
    profile = profile_dataframe(df).set_index("column")
    st.markdown("**Columns** · every choice below is applied explicitly and can be changed")
    st.caption(
        "Defaults: numeric columns are imputed with the median, categorical columns with the "
        "most frequent value and one-hot encoded; ID-like columns (> 20 distinct values) "
        "start as *ignore*."
    )
    numeric = [c for c, p in defaults.columns.items() if p.kind == "numeric"]
    categorical = [c for c, p in defaults.columns.items() if p.kind == "categorical"]
    columns: dict[str, ColumnPlan] = {}

    if numeric:
        table = pd.DataFrame(
            {
                "column": numeric,
                "missing %": [profile.loc[c, "missing %"] for c in numeric],
                "role": [defaults.columns[c].role for c in numeric],
                "missing values": [defaults.columns[c].missing for c in numeric],
            }
        )
        edited = st.data_editor(
            table,
            key=f"plan_numeric|{data_key}",
            hide_index=True,
            width="stretch",
            disabled=["column", "missing %"],
            column_config={
                "role": st.column_config.SelectboxColumn(options=ROLES, required=True),
                "missing values": st.column_config.SelectboxColumn(
                    options=NUMERIC_MISSING, required=True
                ),
            },
        )
        for row in edited.itertuples(index=False):
            columns[row.column] = ColumnPlan("numeric", row.role, row[3])
    if categorical:
        table = pd.DataFrame(
            {
                "column": categorical,
                "distinct": [profile.loc[c, "distinct"] for c in categorical],
                "missing %": [profile.loc[c, "missing %"] for c in categorical],
                "role": [defaults.columns[c].role for c in categorical],
                "missing values": [defaults.columns[c].missing for c in categorical],
                "encoding": [defaults.columns[c].encoding for c in categorical],
            }
        )
        edited = st.data_editor(
            table,
            key=f"plan_categorical|{data_key}",
            hide_index=True,
            width="stretch",
            disabled=["column", "distinct", "missing %"],
            column_config={
                "role": st.column_config.SelectboxColumn(options=ROLES, required=True),
                "missing values": st.column_config.SelectboxColumn(
                    options=CATEGORICAL_MISSING, required=True
                ),
                "encoding": st.column_config.SelectboxColumn(options=ENCODINGS, required=True),
            },
        )
        for row in edited.itertuples(index=False):
            columns[row.column] = ColumnPlan("categorical", row.role, row[4], row.encoding)

    left, right = st.columns(2)
    outliers = left.selectbox(
        "Outliers in numeric features (IQR rule)", OUTLIER_STRATEGIES, key="outliers",
        help="Values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]: keep, clip to the bounds or "
        "remove the rows.",
    )  # fmt: skip
    scaling = right.selectbox(
        "Scaling of all features", SCALINGS, key="scaling",
        help="Applied last. 'standard' matches what ML2DAC did internally before.",
    )  # fmt: skip
    return PreprocessingConfig(columns=columns, scaling=scaling, outliers=outliers)


def render_pipeline(result: PreprocessingResult, n_rows: int, n_columns: int) -> None:
    """The applied steps as a chain of cards plus a summary of removed rows/columns."""
    st.markdown("**Pipeline**")
    cards = st.columns(len(result.steps))
    for i, (card, step) in enumerate(zip(cards, result.steps, strict=True), start=1):
        box = card.container(border=True)
        box.markdown(f"**{i} · {md_escape(step.step)}**")
        changes = []
        if step.rows_removed:
            changes.append(f"−{step.rows_removed} rows")
        if step.columns_after != step.columns_before:
            changes.append(f"{step.columns_before} → {step.columns_after} columns")
        if changes:
            box.markdown(":orange-badge[" + " · ".join(changes) + "]")
        elif not step.changed:
            box.markdown(":gray-badge[no change]")
        if step.changed:
            box.caption(md_escape(step.detail))

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(result.X)}", delta=-result.rows_removed or None)
    c2.metric("Input columns", n_columns)
    c3.metric("Features for clustering", result.X.shape[1])
    if result.rows_removed:
        reasons = "; ".join(f"{s.step}: {s.rows_removed}" for s in result.steps if s.rows_removed)
        st.warning(
            f"{result.rows_removed} of {n_rows} rows removed ({md_escape(reasons)}). "
            "Ground-truth labels are aligned to the remaining rows."
        )


def render_preprocessing_tab(data: dict) -> tuple[PreprocessingResult | None, dict | None]:
    """Render the preprocessing step; returns the result and the config as a dict."""
    df = data["df"]
    key = _data_key(df, data["description"])
    st.subheader("Preprocessing")
    with st.expander("Data profile", expanded=False):
        st.dataframe(profile_dataframe(df), hide_index=True, width="stretch")
    try:
        config = preprocessing_controls(df, key)
        result = Preprocessor(config).fit_transform(df)
    except ValueError as exc:
        st.error(str(exc))
        return None, None

    render_pipeline(result, len(df), df.shape[1])

    st.markdown("**Before / after**")
    numeric_features = [c for c in config.feature_columns if config.columns[c].kind == "numeric"]
    left, right = st.columns(2)
    if numeric_features:
        feature = left.selectbox("Feature", numeric_features, key=f"compare_feature|{key}")
        after = result.X[:, result.feature_names.index(feature)]
        left.plotly_chart(
            feature_comparison_figure(df[feature], after, feature, config.scaling),
            width="stretch",
        )
    y = _labels_for(data, result)
    right.plotly_chart(
        scatter_figure(result.X, y, "Preprocessed data (as ML2DAC sees it)"), width="stretch"
    )
    st.download_button(
        "Download preprocessing plan (JSON)",
        config.to_json(),
        file_name="ml2dac_preprocessing.json",
        mime="application/json",
    )
    return result, config.to_dict()


def _labels_for(data: dict, result: PreprocessingResult) -> np.ndarray | None:
    """Ground truth for the kept rows: generator labels or the chosen label column."""
    if data["y"] is not None:
        return np.asarray(data["y"])[result.kept_rows]
    return result.y


# -- running -----------------------------------------------------------------------------------
def run_automl(X: np.ndarray, y: np.ndarray | None, settings: dict, preprocessing: dict) -> dict:
    """Execute ML2DAC on the preprocessed data (with a progress bar)."""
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
    # scaling is part of the explicit preprocessing, so ML2DAC must not scale again
    model = ML2DAC(mkr, optimizer=settings["optimizer"], seed=settings["seed"], normalize=False)
    result = model.fit(
        X, n_warmstarts=settings["n_warmstarts"], cvi=settings["cvi"], callback=on_trial, **common
    )
    comparison = None
    if settings["compare"] and settings["n_warmstarts"] > 0:
        comparison = compare_warm_cold(
            X, mkr, n_warmstarts=settings["n_warmstarts"], cvi=result.cvi,
            optimizer=settings["optimizer"], seed=settings["seed"], normalize=False, **common,
        )  # fmt: skip
    progress.empty()
    return {
        "X": X,
        "y": y,
        "result": result,
        "comparison": comparison,
        "preprocessing": preprocessing,
    }


# -- result views ------------------------------------------------------------------------------
def render_data_tab(data: dict, dims: int) -> None:
    st.subheader(data["description"])
    df = data["df"]
    st.dataframe(df.head(200), width="stretch", height=240)
    st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns (first 200 rows shown)")
    if "segment" in df.columns and "record_id" in df.columns and data["X_clean"] is not None:
        st.info("Injected data-quality problems: " + MESSY_DESCRIPTION + ".")
    if data["X_clean"] is None:
        return
    X, y = data["X_clean"], data["y"]
    cols = st.columns(2)
    cols[0].plotly_chart(
        scatter_figure(X, None, "Generated data (before any defects)", dims), width="stretch"
    )
    cols[1].plotly_chart(scatter_figure(X, y, "Ground-truth labels", dims), width="stretch")


def _plan_summary(preprocessing: dict) -> str:
    features = [c for c, p in preprocessing["columns"].items() if p["role"] == "feature"]
    return (
        f"{len(features)} input feature(s) · outliers: {preprocessing['outliers']} · "
        f"scaling: {preprocessing['scaling']}"
    )


def render_results_tab(run: dict, dims: int, current_plan: dict | None) -> None:
    result, X = run["result"], run["X"]
    if current_plan is not None and current_plan != run["preprocessing"]:
        st.info("The preprocessing plan changed since this run. Press **Run ML2DAC** again.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Best algorithm", result.best_config["algorithm"])
    c2.metric(f"Best {result.cvi}", f"{result.best_score:.4f}")
    c3.metric("Clusters found", int(len(np.unique(result.labels[result.labels != -1]))))
    st.caption(
        f"Preprocessing: {md_escape(_plan_summary(run['preprocessing']))}"
        f" · CVI {'predicted by meta-learning' if result.cvi_predicted else 'selected manually'}"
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
    st.markdown("**Best clustering (preprocessed data)**")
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


def execute_run(
    data: dict, prep: PreprocessingResult | None, plan: dict | None, settings: dict
) -> None:
    """Run ML2DAC on the preprocessed data and store the result in the session."""
    if prep is None:
        st.sidebar.error("Fix the preprocessing plan first (see the Preprocessing tab).")
        return
    with st.spinner("Running ML2DAC ..."):
        try:
            st.session_state["ml2dac_run"] = run_automl(
                prep.X, _labels_for(data, prep), settings, plan
            )
        except (ValueError, NoValidClusteringError) as exc:
            st.session_state.pop("ml2dac_run", None)
            st.error(str(exc))
        except Exception:  # noqa: BLE001 - keep the app alive, details go to the log
            LOGGER.exception("ML2DAC run failed")
            st.session_state.pop("ml2dac_run", None)
            st.error("The run failed unexpectedly. Try other settings or a smaller dataset.")


def main() -> None:
    st.set_page_config(page_title="ML2DAC", page_icon="🧩", layout="wide")
    st.title("ML2DAC · AutoML for clustering")
    st.caption(
        "Prepare the data step by step, then meta-learning selects a suitable cluster validity "
        "index and warmstart configurations; an optimizer searches algorithm and "
        "hyperparameters."
    )

    data = dataset_sidebar()
    settings = automl_sidebar()
    st.sidebar.header("3 · Display")
    dims = 3 if st.sidebar.radio("Plot dimensions", ["2D", "3D"], key="dims") == "3D" else 2

    if data is None:
        st.info("Choose or generate a dataset in the sidebar.")
        return
    if not settings["algorithms"]:
        st.sidebar.error("Select at least one algorithm.")
        return
    run_clicked = st.sidebar.button("Run ML2DAC", type="primary", key="run_button")

    data_tab, prep_tab, result_tab, benchmark_tab = st.tabs(
        ["Data", "Preprocessing", "Results", "Benchmark"]
    )
    with data_tab:
        render_data_tab(data, dims)
    with prep_tab:
        prep, plan = render_preprocessing_tab(data)

    if run_clicked:
        execute_run(data, prep, plan, settings)

    run = st.session_state.get("ml2dac_run")
    with result_tab:
        if run is None:
            st.info(
                "Check the **Preprocessing** tab, configure the search in the sidebar and "
                "press **Run ML2DAC**."
            )
        else:
            render_results_tab(run, dims, plan)
    with benchmark_tab:
        if run is None:
            st.info("No results yet.")
        else:
            render_benchmark_tab(run)


main()
