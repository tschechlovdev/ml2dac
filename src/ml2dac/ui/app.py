"""Streamlit application: load data, preprocess it explicitly, run ML2DAC and inspect results.

Start with ``ml2dac-ui`` or ``streamlit run src/ml2dac/ui/app.py``.
"""

from __future__ import annotations

import logging
from importlib.util import find_spec

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

from ml2dac.clustering_cs import ALGORITHM_NAMES
from ml2dac.cvis import INTERNAL_CVIS
from ml2dac.experiments import MODES, compare_cvis, compare_warm_cold, evaluate_stages
from ml2dac.meta_learning import (
    ML2DAC,
    MetaKnowledgeRepository,
    NoValidClusteringError,
    explain_meta_learning,
    meta_feature_shift,
    rank_cvis,
    run_alternatives,
)
from ml2dac.optimizers import TrialRecord
from ml2dac.preprocessing import (
    CATEGORICAL_MISSING,
    DEFAULT_PARAMS,
    ENCODINGS,
    NUMERIC_MISSING,
    OUTLIER_ACTIONS,
    OUTLIER_METHODS,
    ROLES,
    SCALING_METHODS,
    STEP_KINDS,
    ColumnPlan,
    PipelineStep,
    PreprocessingConfig,
    PreprocessingResult,
    Preprocessor,
    column_kind,
    default_config,
    profile_dataframe,
)
from ml2dac.ui.data_generator import (
    EXAMPLE_SOURCE,
    EXAMPLES,
    GENERATORS,
    MESSY_DESCRIPTION,
    generate_dataset,
    load_example,
    make_messy,
    read_uploaded_dataframe,
)
from ml2dac.ui.visualizations import (
    agreement_figure,
    benchmark_table,
    convergence_figure,
    cvi_ari_figure,
    cvi_probability_figure,
    feature_comparison_figure,
    md_escape,
    meta_shift_figure,
    scatter_figure,
)

LOGGER = logging.getLogger(__name__)

AUTO_CVI = "Auto-predict (meta-learning)"
MANUAL_CVI = "Manual selection"
GENERATE = "Generate synthetic data"
EXAMPLE = "Example dataset (real data)"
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
    source = st.sidebar.radio("Source", [GENERATE, EXAMPLE, UPLOAD], key="data_source")

    if source == EXAMPLE:
        name = st.sidebar.selectbox(
            "Dataset", list(EXAMPLES), format_func=lambda k: EXAMPLES[k].label, key="example"
        )
        st.sidebar.caption(f"{EXAMPLES[name].description} Source: {EXAMPLE_SOURCE}")
        df, y = load_example(name)
        return {"df": df, "y": y, "X_clean": None, "description": EXAMPLES[name].label}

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
def _schema_key(df: pd.DataFrame) -> str:
    """Identifies the column structure; the column plan resets only when it changes."""
    return "|".join(f"{c}:{column_kind(df[c])}" for c in df.columns)


def preprocessing_controls(df: pd.DataFrame, data_key: str) -> PreprocessingConfig:
    """Editable column plan + ordered pipeline steps; returns the chosen config."""
    defaults = default_config(df)
    profile = profile_dataframe(df).set_index("column")
    st.markdown("**Column plan** · applied first")
    st.caption(
        "Default: no preprocessing. Numeric columns are used as they are; categorical columns "
        "are ignored until you set their role to *feature* (they are then encoded). Missing "
        "values must be handled explicitly."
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

    steps = pipeline_builder()
    return PreprocessingConfig(columns=columns, steps=steps)


STEP_TITLES = {"outliers": "Outlier handling", "scaling": "Scaling"}
PARAM_INPUTS: dict[str, dict] = {
    "factor": {"label": "IQR factor", "min_value": 0.1, "max_value": 10.0, "step": 0.1},
    "threshold": {"label": "z threshold", "min_value": 0.5, "max_value": 10.0, "step": 0.1},
    "contamination": {
        "label": "Contamination (expected outlier share)",
        "min_value": 0.01,
        "max_value": 0.5,
        "step": 0.01,
    },
    "n_neighbors": {"label": "Neighbours", "min_value": 2, "max_value": 200, "step": 1},
    "low": {"label": "Range min", "step": 0.5},
    "high": {"label": "Range max", "step": 0.5},
    "q_low": {"label": "Lower quantile (%)", "min_value": 0.0, "max_value": 100.0, "step": 5.0},
    "q_high": {"label": "Upper quantile (%)", "min_value": 0.0, "max_value": 100.0, "step": 5.0},
}
METHOD_HELP = {
    "iqr": "Univariate: per numeric input column, values outside [Q1 - f*IQR, Q3 + f*IQR].",
    "z-score": "Univariate: per numeric input column, values more than t standard deviations "
    "from the mean.",
    "isolation forest": "Multivariate: uses all features together, so the result depends on "
    "the scaling before it.",
    "lof": "Multivariate (Local Outlier Factor): distance-based on all features, so the result "
    "depends on the scaling before it.",
    "standard": "Zero mean, unit variance per feature.",
    "min-max": "Linear mapping of every feature to [min, max].",
    "robust": "Subtract the median, divide by the inter-quantile range (robust to outliers).",
}


def _add_step(state_key: str, kind_key: str) -> None:
    steps = st.session_state[state_key]
    next_id = max((s["id"] for s in steps), default=-1) + 1
    steps.append({"id": next_id, "kind": st.session_state[kind_key]})


def _move_step(state_key: str, index: int, delta: int) -> None:
    steps = st.session_state[state_key]
    steps[index], steps[index + delta] = steps[index + delta], steps[index]


def _remove_step(state_key: str, index: int) -> None:
    st.session_state[state_key].pop(index)


def pipeline_builder() -> list[PipelineStep]:
    """Optional steps after the column plan, in a user-defined order, each with parameters.

    The steps do not depend on the columns, so they are kept when the dataset changes.
    """
    state_key = "pipeline_steps"
    steps = st.session_state.setdefault(state_key, [])
    st.markdown("**Pipeline steps** · optional, applied in this order after the column plan")
    if not steps:
        st.caption("No steps: no outlier handling and no scaling.")
    result: list[PipelineStep] = []
    for i, step in enumerate(steps):
        kind, wkey = step["kind"], f"{state_key}|{step['id']}"
        box = st.container(border=True)
        head = box.columns([8, 1, 1, 1], vertical_alignment="center")
        head[0].markdown(f"**{i + 1} · {STEP_TITLES[kind]}**")
        head[1].button(
            "↑", key=f"up|{wkey}", help="Move up", disabled=i == 0,
            on_click=_move_step, args=(state_key, i, -1),
        )  # fmt: skip
        head[2].button(
            "↓", key=f"down|{wkey}", help="Move down", disabled=i == len(steps) - 1,
            on_click=_move_step, args=(state_key, i, 1),
        )  # fmt: skip
        head[3].button(
            "✕", key=f"remove|{wkey}", help="Remove step", on_click=_remove_step,
            args=(state_key, i),
        )  # fmt: skip
        methods = OUTLIER_METHODS if kind == "outliers" else SCALING_METHODS
        cols = box.columns(3)
        method = cols[0].selectbox("Method", methods, key=f"method|{wkey}")
        params: dict[str, object] = {}
        slots = iter(cols[1:])  # every method has at most two parameters
        for name, default in DEFAULT_PARAMS[method].items():
            col, key = next(slots), f"{name}|{method}|{wkey}"
            if name == "action":
                params[name] = col.selectbox("Action", OUTLIER_ACTIONS, key=key)
            elif isinstance(default, int):
                params[name] = int(col.number_input(value=default, key=key, **PARAM_INPUTS[name]))
            else:
                params[name] = float(
                    col.number_input(value=float(default), key=key, **PARAM_INPUTS[name])
                )
        box.caption(METHOD_HELP[method])
        result.append(PipelineStep(kind, method, params))

    available = [k for k in STEP_KINDS if k not in {s["kind"] for s in steps}]
    if available:
        kind_key = f"add_kind|{state_key}"
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        left.selectbox("Add a step", available, format_func=STEP_TITLES.get, key=kind_key)
        right.button(
            "Add step", key=f"add|{state_key}", on_click=_add_step, args=(state_key, kind_key),
            width="stretch",
        )  # fmt: skip
    return result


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
    key = _schema_key(df)
    st.subheader("Preprocessing")
    with st.expander("Data profile", expanded=False):
        st.dataframe(profile_dataframe(df), hide_index=True, width="stretch")
    try:
        config = preprocessing_controls(df, key)
        result = Preprocessor(config, seed=0).fit_transform(df)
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
            feature_comparison_figure(
                df[feature],
                after,
                feature,
                f"after {len(config.steps)} step(s)" if config.steps else "after column plan",
            ),  # fmt: skip
            width="stretch",
        )
    y = _labels_for(data, result)
    right.plotly_chart(
        scatter_figure(result.X, y, "Preprocessed data (as ML2DAC sees it)"), width="stretch"
    )
    render_meta_learning(result)
    st.download_button(
        "Download preprocessing plan (JSON)",
        config.to_json(),
        file_name="ml2dac_preprocessing.json",
        mime="application/json",
    )
    return result, config.to_dict()


def render_meta_learning(result: PreprocessingResult) -> None:
    """What meta-learning concludes after every stage (live, no search needed)."""
    st.markdown("**Meta-learning per stage**")
    mkr = load_mkr()
    names = [stage.name for stage in result.stages]
    views = [explain_meta_learning(stage.X, mkr) for stage in result.stages]
    reference = views[0].reference_distance
    table = pd.DataFrame(
        {
            "stage": names,
            "predicted CVI": [v.cvi for v in views],
            "probability": [round(v.cvi_probabilities[v.cvi], 2) for v in views],
            "nearest meta-datasets (distance)": [
                ", ".join(f"{n} ({d:.1f})" for n, d in v.neighbours) for v in views
            ],
            "within meta-knowledge": ["no ⚠" if v.out_of_distribution else "yes" for v in views],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    outside = [n for n, v in zip(names, views, strict=True) if v.out_of_distribution]
    if outside:
        st.warning(
            f"{md_escape(', '.join(outside))}: even the nearest meta-dataset is farther away "
            f"than {reference:.1f} (95 % of the meta-datasets have a neighbour closer than "
            "that). CVI prediction and warmstarts are unreliable for this data."
        )
    st.caption(
        "Meta-features are computed on a standardised copy (like the datasets in the MKR), so "
        "scaling steps do not change them; column selection, imputation, encoding and outlier "
        "handling do."
    )
    left, right = st.columns(2)
    left.plotly_chart(
        cvi_probability_figure({n: v.cvi_probabilities for n, v in zip(names, views, strict=True)}),
        width="stretch",
    )
    if len(views) > 1:
        shift = meta_feature_shift(views, names, mkr.feature_names)
        right.plotly_chart(meta_shift_figure(shift), width="stretch")
    else:
        right.caption("Add pipeline steps to see how they change the meta-features.")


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
    steps = [PipelineStep(**step).label for step in preprocessing["steps"]]
    return f"{len(features)} input feature(s) · steps: {' → '.join(steps) or 'none'}"


def _stage_labels(data: dict, prep: PreprocessingResult) -> list[np.ndarray | None]:
    if data["y"] is not None:
        return [np.asarray(data["y"])[stage.kept_rows] for stage in prep.stages]
    if prep.labels_all is not None:
        return [prep.labels_all[stage.kept_rows] for stage in prep.stages]
    return [None] * len(prep.stages)


def render_cvi_alternatives(run: dict, settings: dict, dims: int) -> None:
    """Ranking of the CVIs by meta-learning and side-by-side runs with other CVIs (no labels
    needed)."""
    st.divider()
    st.subheader("CVI ranking & alternatives")
    st.caption(
        "Meta-learning ranks the CVIs by the probability of its classifier. Run ML2DAC with "
        "other CVIs (in parallel, same settings) to see whether the choice matters: the "
        "agreement between the clusterings needs no labels."
    )
    result, X = run["result"], run["X"]
    ranking = rank_cvis(X, load_mkr())
    table = pd.DataFrame(
        {
            "rank": range(1, len(ranking.entries) + 1),
            "CVI": [f"{c} (used)" if c == result.cvi else c for c, _ in ranking.entries],
            "probability": [round(p, 2) for _, p in ranking.entries],
        }
    )
    left, right = st.columns([2, 3])
    left.dataframe(table, hide_index=True, width="stretch")
    notes = []
    if ranking.near_tie:
        (a, pa), (b, pb) = ranking.entries[:2]
        notes.append(f"{a} and {b} are almost tied ({pa:.2f} vs. {pb:.2f}).")
    if ranking.entries[0][1] < 0.5:
        notes.append(f"Even the top CVI has a probability below 0.5 ({ranking.entries[0][1]:.2f}).")
    if ranking.out_of_distribution:
        notes.append("The data lies outside the meta-knowledge.")
    if notes:
        right.warning("The CVI choice is uncertain: " + " ".join(md_escape(n) for n in notes))
    options = [c for c in INTERNAL_CVIS if c != result.cvi]
    chosen = right.multiselect(
        "Compare with", options, default=ranking.next_after(result.cvi, 2),
        max_selections=3, key="alt_cvis",
    )  # fmt: skip
    if right.button("Run alternatives", key="alt_button", disabled=not chosen):
        with st.spinner(f"Running ML2DAC with {len(chosen)} other CVI(s) in parallel ..."):
            report = run_alternatives(
                X, load_mkr(), chosen, seed=settings["seed"], optimizer=settings["optimizer"],
                existing={result.cvi: result}, y=run["y"], n_trials=settings["n_trials"],
                n_warmstarts=settings["n_warmstarts"], algorithms=settings["algorithms"],
                max_clusters=settings["max_clusters"],
            )  # fmt: skip
        st.session_state["cvi_alternatives"] = {
            "plan": run["preprocessing"],
            "used": result.cvi,
            "report": report,
        }
    stored = st.session_state.get("cvi_alternatives")
    if stored is None or stored["plan"] != run["preprocessing"] or stored["used"] != result.cvi:
        return
    report = stored["report"]
    columns = st.columns(len(report.alternatives))
    for col, alt in zip(columns, report.alternatives, strict=True):
        title = f"{alt.cvi} (used)" if alt.cvi == result.cvi else alt.cvi
        col.markdown(f"**{md_escape(title)}**")
        if alt.result is None:
            col.info("No valid clustering.")
            continue
        col.caption(f"{md_escape(alt.algorithm)} · {alt.n_clusters} clusters")
        if report.ari_truth is not None:
            col.metric("ARI vs. ground truth", f"{report.ari_truth[alt.cvi]:.2f}")
        col.plotly_chart(
            scatter_figure(X, alt.labels, alt.cvi, dims), width="stretch",
            key=f"alt_scatter_{alt.cvi}",
        )  # fmt: skip
        if alt.cvi != result.cvi and col.button("Use this result", key=f"alt_use_{alt.cvi}"):
            st.session_state["ml2dac_run"] = {**run, "result": alt.result, "comparison": None}
            st.session_state["cvi_alternatives"] = {**stored, "used": alt.cvi}
            st.rerun()
    left, right = st.columns(2)
    left.plotly_chart(agreement_figure(report.agreement), width="stretch", key="alt_agreement")
    right.markdown("**Rank of each clustering by every CVI** (1 = best by that CVI)")
    ranks = report.cross_ranks.map(lambda v: "–" if pd.isna(v) else str(int(v)))
    right.dataframe(ranks, width="stretch")
    right.caption(
        "Rows: clustering found with that CVI. Columns: the CVI that judges. "
        "– means the CVI is undefined for that clustering (e.g. a singleton cluster)."
    )
    off_diagonal = report.agreement.where(~np.eye(len(report.agreement), dtype=bool))
    if off_diagonal.notna().any().any() and off_diagonal.min().min() < 0.5:
        st.info(
            "The CVIs lead to clearly different clusterings: the choice of CVI matters for this "
            "data. Without labels, the ranks show which clustering each CVI prefers."
        )


def render_cvi_comparison(run: dict, settings: dict, dims: int) -> None:
    """Run ML2DAC once per CVI on the same data and compare against ground truth."""
    st.divider()
    st.subheader("Which CVI would have been best?")
    if run["y"] is None:
        st.info("Needs ground truth (generated or example data, or a label column).")
        return
    st.caption(
        "Runs ML2DAC once per CVI with the same settings and compares the results with the "
        "known labels (ARI). CVI scores themselves are not comparable across CVIs."
    )
    if st.button("Compare CVIs", key="cvi_button"):
        progress = st.progress(0.0, text="Running ML2DAC per CVI ...")
        outcomes = compare_cvis(
            run["X"], run["y"], load_mkr(), seed=settings["seed"],
            optimizer=settings["optimizer"], n_trials=settings["n_trials"],
            n_warmstarts=settings["n_warmstarts"], algorithms=settings["algorithms"],
            max_clusters=settings["max_clusters"],
            progress=lambda done, total: progress.progress(done / total),
        )  # fmt: skip
        progress.empty()
        st.session_state["cvi_comparison"] = {"plan": run["preprocessing"], "outcomes": outcomes}
    comparison = st.session_state.get("cvi_comparison")
    if comparison is None or comparison["plan"] != run["preprocessing"]:
        return
    outcomes = comparison["outcomes"]
    table = pd.DataFrame(
        {
            "CVI": [f"{o.cvi} (predicted)" if o.predicted else o.cvi for o in outcomes],
            "algorithm": [o.algorithm or "no valid clustering" for o in outcomes],
            "clusters": [o.n_clusters for o in outcomes],
            "ARI": [None if o.ari is None else round(o.ari, 3) for o in outcomes],
        }
    )
    left, right = st.columns([2, 3])
    left.dataframe(table, hide_index=True, width="stretch")
    right.plotly_chart(cvi_ari_figure(outcomes), width="stretch", key="cvi_ari_chart")
    best = outcomes[0]
    chosen = next(o for o in outcomes if o.predicted)
    if best.ari is not None and chosen.ari is not None and best.ari - chosen.ari > 0.1:
        st.warning(
            f"The predicted CVI ({chosen.cvi}) reaches ARI {chosen.ari:.2f}; "
            f"{best.cvi} would reach {best.ari:.2f} on the same data. Meta-learning did not "
            "pick the best CVI here (see *Meta-learning per stage*: meta-features are computed "
            "on standardised data and do not see scaling)."
        )


MODE_LABELS = {
    "apply": "Apply the best configurations of this run to every stage",
    "rerun": "Run ML2DAC again on every stage",
}


def render_stage_comparison(
    run: dict, prep: PreprocessingResult | None, data: dict, settings: dict, dims: int
) -> None:
    """Top-k clusterings after every preprocessing stage, side by side."""
    st.divider()
    st.subheader("Compare preprocessing stages")
    if prep is None or len(prep.stages) < 2:
        st.info("Add pipeline steps in the **Preprocessing** tab to compare the stages.")
        return
    left, right = st.columns([3, 1])
    mode = left.radio("Mode", MODES, format_func=MODE_LABELS.get, key="stage_mode")
    k = right.slider("Configurations per stage", 1, 3, 1, key="stage_k")
    if mode == "apply":
        st.caption(
            "Fast, but hyperparameters such as DBSCAN's eps depend on the scale of the data: a "
            "configuration found on the final stage can be meaningless on an earlier one."
        )
    else:
        st.caption(
            "Meta-learning, CVI prediction and search run once per stage with the sidebar "
            f"settings ({len(prep.stages)} runs)."
        )
    if st.button("Compare stages", key="stage_button"):
        progress = st.progress(0.0, text="Evaluating stages ...")
        try:
            outcomes = evaluate_stages(
                prep.stages, mode, run["result"], k=k, y_per_stage=_stage_labels(data, prep),
                mkr=load_mkr(), max_clusters=settings["max_clusters"],
                algorithms=settings["algorithms"], optimizer=settings["optimizer"],
                seed=settings["seed"], n_trials=settings["n_trials"],
                n_warmstarts=settings["n_warmstarts"], cvi=settings["cvi"],
                progress=lambda done, total: progress.progress(done / total),
            )  # fmt: skip
        except (ValueError, NoValidClusteringError) as exc:
            progress.empty()
            st.error(str(exc))
            return
        progress.empty()
        st.session_state["stage_comparison"] = {
            "plan": run["preprocessing"],
            "mode": mode,
            "outcomes": outcomes,
        }
    comparison = st.session_state.get("stage_comparison")
    if comparison is None or comparison["plan"] != run["preprocessing"]:
        return
    outcomes = comparison["outcomes"]
    st.caption(
        f"Mode: {MODE_LABELS[comparison['mode']]}. CVI scores are only comparable "
        "within a stage (different feature spaces); ARI against ground truth is comparable "
        "across stages."
    )
    table = pd.DataFrame(
        {
            "stage": [o.stage for o in outcomes],
            "rank": [o.rank for o in outcomes],
            "algorithm": [o.config["algorithm"] for o in outcomes],
            "CVI": [o.cvi for o in outcomes],
            "score": [round(o.score, 4) if o.valid else None for o in outcomes],
            "clusters": [o.n_clusters for o in outcomes],
            "ARI": [None if o.ari is None else round(o.ari, 3) for o in outcomes],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    for index, stage in enumerate(dict.fromkeys(o.stage for o in outcomes)):
        group = [o for o in outcomes if o.stage == stage]
        st.markdown(f"**{md_escape(stage)}**")
        for col, o in zip(st.columns(len(group)), group, strict=True):
            fig = scatter_figure(o.X, o.labels, f"#{o.rank} {o.config['algorithm']}", dims)
            fig.update_layout(height=300, showlegend=False)
            col.plotly_chart(fig, width="stretch", key=f"stage_chart|{index}|{o.rank}")
            ari = "" if o.ari is None else f" · ARI {o.ari:.3f}"
            col.caption(f"{o.cvi} {o.score:.4f} · {o.n_clusters} clusters{ari}")


def render_results_tab(
    run: dict,
    dims: int,
    current_plan: dict | None,
    prep: PreprocessingResult | None,
    data: dict,
    settings: dict,
) -> None:
    result, X = run["result"], run["X"]
    stale = current_plan is not None and current_plan != run["preprocessing"]
    if stale:
        st.info("The preprocessing plan changed since this run. Press **Run ML2DAC** again.")
    y = run["y"]
    cols = st.columns(4 if y is not None else 3)
    cols[0].metric("Best algorithm", result.best_config["algorithm"])
    cols[1].metric(f"Best {result.cvi}", f"{result.best_score:.4f}")
    cols[2].metric("Clusters found", int(len(np.unique(result.labels[result.labels != -1]))))
    if y is not None:
        cols[3].metric(
            "ARI vs. ground truth",
            f"{adjusted_rand_score(y, result.labels):.2f}",
            help="Adjusted Rand Index against the known labels (1 = perfect, 0 = random). "
            "Only for evaluation; ML2DAC never sees the labels.",
        )
    st.caption(
        f"Preprocessing: {md_escape(_plan_summary(run['preprocessing']))}"
        f" · CVI {'predicted by meta-learning' if result.cvi_predicted else 'selected manually'}"
        f" · {len(result.warmstarts)} warmstart configuration(s)"
        f" from {', '.join(result.similar_datasets) or 'no meta-datasets'}"
        f" · {result.optimization.elapsed:.1f}s"
    )
    if explain_meta_learning(X, load_mkr()).out_of_distribution:
        st.warning(
            "This data lies outside the meta-knowledge (see *Meta-learning per stage* in the "
            "Preprocessing tab): the predicted CVI and the warmstarts are unreliable."
        )
    st.json(result.best_config, expanded=False)

    left, right = st.columns(2)
    left.plotly_chart(scatter_figure(X, result.labels, "Predicted clusters", dims), width="stretch")
    right.plotly_chart(convergence_figure(result.history, result.cvi), width="stretch")
    with st.expander("Optimization history"):
        history = result.history.copy()
        history["params"] = history["params"].astype(str)
        st.dataframe(history, width="stretch")
    if not stale:
        render_cvi_alternatives(run, settings, dims)
        render_cvi_comparison(run, settings, dims)
        render_stage_comparison(run, prep, data, settings, dims)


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
            render_results_tab(run, dims, plan, prep, data, settings)
    with benchmark_tab:
        if run is None:
            st.info("No results yet.")
        else:
            render_benchmark_tab(run)


main()
