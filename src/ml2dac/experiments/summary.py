"""Summarise the paper grid (see :mod:`.real_world`) into tables, statistics and figures.

    python -m ml2dac.experiments.summary --results results/ --out results/summary

Writes ``summary.md`` (tables + Wilcoxon tests) and, if matplotlib is installed, PNG figures.
All numbers are means over datasets of per-dataset means over seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ORDER = ["raw", "standard", "robust", "standard+iforest"]


def to_markdown(table: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    head = [table.index.name or ""] + [str(c) for c in table.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in table.iterrows():
        cells = [str(idx)] + [
            "" if pd.isna(v) else f"{v:.3f}" if isinstance(v, int | float) else str(v) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(results: Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for f in sorted(results.glob("*.jsonl"))
        for line in f.read_text().splitlines()
        if line
    ]
    if not rows:
        raise ValueError(f"No *.jsonl results in {results}")
    return pd.DataFrame(rows)


def ml2dac_runs(df: pd.DataFrame, guard: bool = True) -> pd.DataFrame:
    """The regular ML2DAC result: the run with the predicted CVI."""
    return df[(df.cvi != "oracle_kmeans") & df.is_predicted & (df.guard == guard)]


def has_cvi_grid(df: pd.DataFrame) -> bool:
    """True if several CVIs were run per (pipeline, dataset, seed), i.e. a best CVI exists."""
    runs = df[df.cvi != "oracle_kmeans"]
    return bool(runs.groupby(["pipeline", "dataset", "seed", "guard"]).cvi.nunique().max() > 1)


def has_guard_off(df: pd.DataFrame) -> bool:
    return bool((~df[df.cvi != "oracle_kmeans"].guard).any())


def preprocessing_table(df: pd.DataFrame) -> pd.DataFrame:
    """ARI per pipeline (mean over datasets of per-dataset means over seeds): ML2DAC with and
    without guard (plus median), best CVI per run, k-means with true k, OOD share."""
    per_ds = {}
    for guard in (True, False) if has_guard_off(df) else (True,):
        runs = ml2dac_runs(df, guard)
        per_ds[f"ML2DAC{'' if guard else ' (no guard)'}"] = runs.groupby(
            ["pipeline", "dataset"]
        ).ari.mean()
    if has_cvi_grid(df):
        grid = df[(df.cvi != "oracle_kmeans") & df.guard]
        best = grid.groupby(["pipeline", "dataset", "seed"]).ari.max()
        per_ds["best CVI (oracle)"] = best.groupby(["pipeline", "dataset"]).mean()
    oracle = df[df.cvi == "oracle_kmeans"]
    per_ds["k-means, true k"] = oracle.groupby(["pipeline", "dataset"]).ari.mean()
    frame = pd.DataFrame(per_ds)
    table = frame.groupby("pipeline").mean()
    table.insert(1, "ML2DAC median", frame["ML2DAC"].groupby("pipeline").median())
    table["out of distribution"] = df.groupby("pipeline").out_of_distribution.mean()
    return table.reindex([p for p in ORDER if p in table.index])


def per_dataset_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ARI of ML2DAC (guard on) per dataset and pipeline."""
    table = ml2dac_runs(df, True).groupby(["dataset", "pipeline"]).ari.mean().unstack()
    return table[[p for p in ORDER if p in table.columns]]


def per_dataset_cvi_table(df: pd.DataFrame, pipeline: str) -> pd.DataFrame:
    """Per dataset (guard on, one pipeline): predicted CVI and its mean ARI over seeds, the CVI
    that is best on most seeds and the mean ARI of the best CVI per seed, the gap, and on how
    many seeds the predicted CVI was not the best. Sorted by gap (largest first)."""
    grid = df[(df.cvi != "oracle_kmeans") & df.guard & (df.pipeline == pipeline)]
    rows = {}
    for dataset, g in grid.groupby("dataset"):
        per_seed = g.groupby("seed")
        best = per_seed.apply(lambda s: s.loc[s.ari.idxmax()], include_groups=False)
        predicted = g[g.is_predicted]
        worse = int(
            (best.ari.values > predicted.groupby("seed").ari.mean().reindex(best.index).values
             + 1e-9).sum()
        )  # fmt: skip
        rows[dataset] = {
            "predicted CVI": g.predicted_cvi.iloc[0],
            "ARI predicted": predicted.ari.mean(),
            "most often best CVI": best.cvi.value_counts().index[0],
            "ARI best": best.ari.mean(),
            "gap": best.ari.mean() - predicted.ari.mean(),
            "seeds predicted worse": f"{worse}/{len(best)}",
        }
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("gap", ascending=False)
    table.index.name = "dataset"
    return table


def last_pipeline(df: pd.DataFrame) -> str:
    """The most processed pipeline present (``standard+iforest`` for the full grid)."""
    return [p for p in ORDER if p in set(df.pipeline)][-1]


def guard_table(df: pd.DataFrame, pipeline: str | None = None) -> pd.DataFrame:
    """Mean ARI per CVI with and without the cluster-size guard."""
    pipeline = pipeline or last_pipeline(df)
    grid = df[(df.cvi != "oracle_kmeans") & (df.pipeline == pipeline)]
    per_ds = grid.groupby(["cvi", "guard", "dataset"]).ari.mean().groupby(["cvi", "guard"]).mean()
    table = per_ds.unstack("guard").rename(columns={True: "guard", False: "no guard"})
    auto = {g: ml2dac_runs(df[df.pipeline == pipeline], g) for g in (True, False)}
    table.loc["ML2DAC (predicted)"] = [
        auto[False].groupby("dataset").ari.mean().mean(),
        auto[True].groupby("dataset").ari.mean().mean(),
    ]
    return table[["no guard", "guard"]]


def regret_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per pipeline: ARI of the predicted CVI vs. the best CVI, and how often they differ."""
    grid = df[(df.cvi != "oracle_kmeans") & df.guard]
    per_run = grid.groupby(["pipeline", "dataset", "seed"]).apply(
        lambda g: pd.Series(
            {
                "predicted": g.loc[g.is_predicted, "ari"].mean(),
                "best": g.ari.max(),
                "best_cvi": g.loc[g.ari.idxmax(), "cvi"],
                "predicted_cvi": g.predicted_cvi.iloc[0],
            }
        ),
        include_groups=False,
    )
    per_run["regret"] = per_run.best - per_run.predicted
    table = per_run.groupby("pipeline")[["predicted", "best", "regret"]].mean()
    return table.reindex([p for p in ORDER if p in table.index])


def scaling_blindness(df: pd.DataFrame) -> dict[str, int]:
    """Datasets where the predicted CVI is the same for raw and standard data, but the best
    CVI (majority over seeds) differs."""
    grid = df[(df.cvi != "oracle_kmeans") & df.guard & df.pipeline.isin(["raw", "standard"])]
    mean = grid.groupby(["dataset", "pipeline", "cvi"]).ari.mean()
    best = mean.groupby(["dataset", "pipeline"]).idxmax().map(lambda t: t[2]).unstack()
    pred = grid.groupby(["dataset", "pipeline"]).predicted_cvi.first().unstack()
    same_pred = pred["raw"] == pred["standard"]
    return {
        "datasets": int(len(pred)),
        "same predicted CVI": int(same_pred.sum()),
        "best CVI changes": int((best["raw"] != best["standard"])[same_pred].sum()),
    }


def paired_test(a: pd.Series, b: pd.Series) -> str:
    """Wilcoxon signed-rank test over datasets (two-sided)."""
    joined = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(joined) < 5 or np.allclose(joined.a, joined.b):
        return f"n={len(joined)}, not testable"
    stat = wilcoxon(joined.a, joined.b)
    return f"n={len(joined)}, mean diff {np.mean(joined.b - joined.a):+.3f}, p={stat.pvalue:.3g}"


def tests(df: pd.DataFrame) -> dict[str, str]:
    on = ml2dac_runs(df, True).groupby(["pipeline", "dataset"]).ari.mean()
    off = ml2dac_runs(df, False).groupby(["pipeline", "dataset"]).ari.mean()
    out = {}
    if {"raw", "standard"} <= set(on.index.get_level_values(0)):
        out["raw -> standard (ML2DAC)"] = paired_test(on["raw"], on["standard"])
    if {"raw", "standard+iforest"} <= set(on.index.get_level_values(0)):
        out["raw -> standard+iforest (ML2DAC)"] = paired_test(on["raw"], on["standard+iforest"])
    if has_guard_off(df):
        for pipeline in on.index.get_level_values(0).unique():
            out[f"guard off -> on ({pipeline})"] = paired_test(off[pipeline], on[pipeline])
    return out


def figures(df: pd.DataFrame, out: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    t = preprocessing_table(df)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    palette = {
        "ML2DAC (no guard)": "#b0b7c3",
        "ML2DAC": "#1f6feb",
        "best CVI (oracle)": "#7fb3ff",
        "k-means, true k": "#999999",
    }
    cols = [c for c in palette if c in t.columns]
    t[cols].plot.bar(ax=ax, rot=0, width=0.8, color=[palette[c] for c in cols])
    ax.set_ylabel("mean ARI")
    ax.set_xlabel("")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(out / "preprocessing.png")
    fig.savefig(paths[-1])
    if not has_cvi_grid(df):
        plt.close("all")
        return paths
    if not has_guard_off(df):
        r = regret_table(df)
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
        r[["predicted", "best"]].plot.bar(ax=ax, rot=0, width=0.7, color=["#d62728", "#1f77b4"])
        ax.set_ylabel("mean ARI")
        fig.tight_layout()
        paths.append(out / "regret.png")
        fig.savefig(paths[-1])
        plt.close("all")
        return paths
    g = guard_table(df)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    g.plot.bar(ax=ax, rot=30, width=0.8, color=["#b0b7c3", "#1f6feb"])
    ax.set_ylabel("mean ARI")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(out / "guard.png")
    fig.savefig(paths[-1])
    r = regret_table(df)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    r[["predicted", "best"]].plot.bar(ax=ax, rot=0, width=0.7, color=["#d62728", "#1f77b4"])
    ax.set_ylabel("mean ARI")
    ax.legend(["predicted CVI", "best CVI (oracle)"], frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(out / "regret.png")
    fig.savefig(paths[-1])
    plt.close("all")
    return paths


def write_summary(df: pd.DataFrame, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(s) for s in df.seed.unique())
    parts = [
        "# ML2DAC paper experiments",
        f"{df.dataset.nunique()} datasets, seeds {seeds}, {len(df)} runs, "
        f"MKR: {', '.join(sorted(df['mkr'].unique())) if 'mkr' in df else 'default'}.",
        "## Preprocessing (ARI)",
        to_markdown(preprocessing_table(df)),
    ]
    if has_cvi_grid(df) and has_guard_off(df):
        parts += [
            f"## Cluster-size guard ({last_pipeline(df)}, mean ARI per CVI)",
            to_markdown(guard_table(df)),
        ]
    if has_cvi_grid(df):
        parts += [
            "## Predicted vs. best CVI (guard on)",
            to_markdown(regret_table(df)),
            "## Scaling blindness (raw vs. standard)",
            "\n".join(f"- {k}: {v}" for k, v in scaling_blindness(df).items()),
        ]
    parts += [
        "## Paired Wilcoxon tests over datasets",
        "\n".join(f"- {k}: {v}" for k, v in tests(df).items()),
        "## Per dataset (ML2DAC, guard on, mean ARI over seeds)",
        to_markdown(per_dataset_table(df)),
    ]
    if has_cvi_grid(df):
        for pipeline in [p for p in ("raw", "standard") if p in set(df.pipeline)]:
            parts += [
                f"## Predicted vs. best CVI per dataset ({pipeline}, guard on)",
                to_markdown(per_dataset_cvi_table(df, pipeline)),
            ]
    path = out / "summary.md"
    path.write_text("\n\n".join(parts) + "\n")
    figures(df, out)
    return path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Summarise paper experiment results.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/summary"))
    args = parser.parse_args(argv)
    path = write_summary(load(args.results), args.out)
    print(path.read_text())
    return path


if __name__ == "__main__":
    main()
