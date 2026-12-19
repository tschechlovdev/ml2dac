"""Plotly figures and tables for the Streamlit UI (importable without Streamlit)."""

from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from ml2dac.clustering_cs import FAILURE_SCORE
from ml2dac.cvis import CVIHandler

#: CVIs shown in the benchmark summary table.
SUMMARY_CVIS = ("silhouette", "davies_bouldin", "calinski_harabasz", "dbcv")
NOISE_NAME = "noise"

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")


def md_escape(text: object) -> str:
    """Escape user-provided text (column names, values) before rendering it as Markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def project(X: np.ndarray, n_components: int) -> np.ndarray:
    """Return ``n_components`` plotting coordinates (original axes if ``X`` is that small,
    otherwise a PCA projection; missing axes are filled with zeros)."""
    X = np.asarray(X, dtype=float)
    if n_components not in (2, 3):
        raise ValueError("n_components must be 2 or 3")
    if X.shape[1] == 1:
        X = np.column_stack([X, np.zeros(len(X))])
    if X.shape[1] <= n_components:
        coords = X
    else:
        coords = PCA(n_components=n_components, random_state=0).fit_transform(X)
    if coords.shape[1] < n_components:
        coords = np.column_stack([coords, np.zeros((len(coords), n_components - coords.shape[1]))])
    return coords


def _label_names(labels: np.ndarray) -> list[str]:
    return [NOISE_NAME if int(v) == -1 else f"cluster {int(v)}" for v in labels]


def scatter_figure(
    X: np.ndarray, labels: np.ndarray | None, title: str, dims: int = 2
) -> go.Figure:
    """2D/3D scatter plot coloured by ``labels`` (``None`` = uncoloured raw data)."""
    coords = project(X, dims)
    axes = ["x", "y", "z"][:dims]
    frame = pd.DataFrame(coords, columns=axes)
    if labels is None:
        frame["group"] = "data"
    else:
        labels = np.asarray(labels)
        if labels.shape[0] != len(frame):
            raise ValueError("labels must have one entry per row of X")
        frame["group"] = _label_names(labels)
        order = sorted(set(frame["group"]), key=lambda g: (g == NOISE_NAME, g))
        frame["group"] = pd.Categorical(frame["group"], categories=order)
    kwargs = {"color": "group", "title": title, "opacity": 0.85}
    if dims == 3:
        fig = px.scatter_3d(frame, x="x", y="y", z="z", **kwargs)
        fig.update_traces(marker={"size": 3})
    else:
        fig = px.scatter(frame, x="x", y="y", **kwargs)
        fig.update_traces(marker={"size": 7})
    fig.update_layout(legend_title_text="", margin={"l": 0, "r": 0, "t": 40, "b": 0})
    if labels is None:
        fig.update_layout(showlegend=False)
    return fig


def convergence_figure(history: pd.DataFrame, cvi: str) -> go.Figure:
    """Score per trial (valid trials) and best-so-far curve; warmstart trials are highlighted."""
    fig = go.Figure()
    valid = history[history["valid"]]
    regular = valid[~valid["warmstart"]]
    warm = valid[valid["warmstart"]]
    fig.add_trace(
        go.Scatter(
            x=regular["trial"], y=regular["score"], mode="markers", name="trial",
            marker={"size": 7, "opacity": 0.6},
            text=regular["algorithm"], hovertemplate="trial %{x}<br>%{text}<br>score %{y:.4f}",
        )
    )  # fmt: skip
    if len(warm):
        fig.add_trace(
            go.Scatter(
                x=warm["trial"], y=warm["score"], mode="markers", name="warmstart",
                marker={"size": 10, "symbol": "diamond"},
                text=warm["algorithm"], hovertemplate="trial %{x}<br>%{text}<br>score %{y:.4f}",
            )
        )  # fmt: skip
    finite_best = history["best_so_far"].where(history["best_so_far"] > FAILURE_SCORE)
    fig.add_trace(
        go.Scatter(x=history["trial"], y=finite_best, mode="lines", name="best so far",
                   line={"shape": "hv", "width": 3})
    )  # fmt: skip
    fig.update_layout(
        title="Convergence",
        xaxis_title="iteration",
        yaxis_title=f"{cvi} (larger is better)",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def benchmark_table(
    X: np.ndarray, labels: np.ndarray, labels_true: np.ndarray | None = None
) -> pd.DataFrame:
    """Internal CVIs (and ARI/AMI with ground truth) of a clustering as a one-row table.

    Internal CVIs are shown with their natural orientation (Davies-Bouldin: lower is better).
    """
    handler = CVIHandler()
    row = {name: handler.raw(name, X, labels) for name in SUMMARY_CVIS}
    if labels_true is not None:
        row["ARI"] = handler.external("ari", labels_true, labels)
        row["AMI"] = handler.external("ami", labels_true, labels)
    row["n_clusters"] = float(len(np.unique(labels[labels != -1])))
    row["noise_fraction"] = float(np.mean(labels == -1))
    return pd.DataFrame([row])


def feature_comparison_figure(
    before: pd.Series | np.ndarray, after: np.ndarray, name: str, after_label: str = "after"
) -> go.Figure:
    """Histograms of one feature before (raw, missing values left out) and after preprocessing."""
    raw = pd.to_numeric(pd.Series(before), errors="coerce")
    n_missing = int(raw.isna().sum())
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"before (raw{f', {n_missing} missing' if n_missing else ''})",
            html.escape(after_label),
        ),
    )
    fig.add_trace(go.Histogram(x=raw.dropna(), nbinsx=40, name="before"), row=1, col=1)
    fig.add_trace(go.Histogram(x=np.asarray(after), nbinsx=40, name="after"), row=1, col=2)
    fig.update_layout(
        title=f"Feature '{html.escape(str(name))}'",  # Plotly renders some HTML tags
        showlegend=False,
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
        bargap=0.05,
    )
    return fig


def cvi_probability_figure(probabilities: dict[str, dict[str, float]]) -> go.Figure:
    """Grouped bars: predicted CVI probabilities per stage (``{stage: {cvi: p}}``)."""
    fig = go.Figure()
    cvis = sorted({c for p in probabilities.values() for c in p})
    for stage, probs in probabilities.items():
        fig.add_trace(go.Bar(x=cvis, y=[probs.get(c, 0.0) for c in cvis], name=html.escape(stage)))
    fig.update_layout(
        barmode="group",
        title="Predicted CVI per stage",
        yaxis_title="probability",
        legend={"orientation": "h", "y": -0.25},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def meta_shift_figure(shift: pd.DataFrame, top: int = 8, clip: float = 5.0) -> go.Figure:
    """Heatmap of the meta-features that changed most between stages.

    Values are changes in MKR standard deviations relative to the first stage; colours are
    clipped at ``±clip`` so that one extreme value does not hide the rest (labels show the
    true value).
    """
    order = shift.abs().max().sort_values(ascending=False).index[:top]
    data = shift[order]
    fig = go.Figure(
        go.Heatmap(
            z=data.clip(-clip, clip).to_numpy(),
            x=list(order),
            y=[html.escape(str(i)) for i in data.index],
            text=data.round(2).to_numpy(),
            texttemplate="%{text}",
            textfont={"size": 13},
            colorscale="RdBu",
            reversescale=True,
            zmin=-clip,
            zmax=clip,
            colorbar={"title": "Δ (MKR sd)"},
        )
    )
    fig.update_layout(
        title="Meta-feature change vs. first stage",
        yaxis={"autorange": "reversed"},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def cvi_ari_figure(outcomes) -> go.Figure:
    """ARI per CVI (one ML2DAC run each); the predicted CVI is highlighted."""
    names = [o.cvi for o in outcomes]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=[0.0 if o.ari is None else o.ari for o in outcomes],
            marker_color=["#d62728" if o.predicted else "#1f77b4" for o in outcomes],
            text=["predicted" if o.predicted else "" for o in outcomes],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="ARI per CVI (red: predicted by meta-learning)",
        yaxis_title="ARI",
        yaxis_range=[min(0.0, min((o.ari or 0.0) for o in outcomes)), 1.05],
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def agreement_figure(agreement: pd.DataFrame) -> go.Figure:
    """ARI between the clusterings of different CVIs (1 = identical partitions)."""
    fig = px.imshow(
        agreement.astype(float).round(2),
        text_auto=True,
        zmin=0,
        zmax=1,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_layout(
        title="Agreement between the clusterings (ARI)",
        coloraxis_showscale=False,
        height=120 + 70 * len(agreement),
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig
