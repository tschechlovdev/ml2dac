"""Reproduce the scenario numbers and data figures of the ML2DAC demo paper (SIGMOD 2027).

Every number the paper's demonstration section states, and Figures 2 and 3, come from here.
The runs use the UI defaults (30 trials, 5 warmstarts, at most 12 clusters, Optuna TPE) and the
shipped default MKR, so attendees see the same results in the UI::

    python -m ml2dac.experiments.demo_paper --out paper_results

writes ``numbers.json``, ``numbers.md`` and, with matplotlib installed (``pip install -e
".[paper]"``), ``fig_cvi_alternatives.pdf`` and ``fig_meta_learning_per_stage.pdf``. Table 1 and
the lessons L1-L5 come from the experiment workflow, see ``paper/README.md``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from ml2dac.experiments.cvi_comparison import compare_cvis
from ml2dac.meta_learning import (
    ML2DAC,
    MetaKnowledgeRepository,
    explain_meta_learning,
    rank_cvis,
    run_alternatives,
)
from ml2dac.preprocessing import PipelineStep, Preprocessor, default_config
from ml2dac.ui.data_generator import load_example

#: Search settings of the UI (sidebar defaults).
UI_SETTINGS = {"n_trials": 30, "n_warmstarts": 5, "max_clusters": 12}
STANDARD = [PipelineStep("scaling", "standard")]
STANDARD_IFOREST = [*STANDARD, PipelineStep("outliers", "isolation forest")]
SHORT = {
    "calinski_harabasz": "CH",
    "cop": "COP",
    "dbcv": "DBCV",
    "silhouette": "Silhouette",
    "davies_bouldin": "DB",
    "coggins_jain": "CJ",
    "dunn": "Dunn",
}


def stages(example: str, steps: Sequence[PipelineStep] = ()) -> tuple[list, np.ndarray]:
    """The preprocessing stages of an example dataset, as the UI computes them, and its labels.

    Rows removed by an outlier step are removed from the labels of that stage as well."""
    df, y = load_example(example)
    config = default_config(df)
    config.steps = list(steps)
    return Preprocessor(config).fit_transform(df).stages, np.asarray(y)


def _n_clusters(labels: np.ndarray) -> int:
    return int(len(np.unique(labels[labels != -1])))


def _fit(X: np.ndarray, mkr: MetaKnowledgeRepository, seed: int, **kwargs):
    return ML2DAC(mkr, seed=seed, normalize=False).fit(X, **UI_SETTINGS, **kwargs)


def meta_per_stage(mkr: MetaKnowledgeRepository) -> list[dict[str, Any]]:
    """Fig. 3: what meta-learning sees on Wine before and after each step."""
    wine, _ = stages("wine", STANDARD_IFOREST)
    rows = []
    for stage in wine:
        view = explain_meta_learning(stage.X, mkr)
        rows.append(
            {
                "stage": stage.name,
                "n_rows": int(len(stage.X)),
                "predicted_cvi": view.cvi,
                "cvi_probabilities": {c: float(p) for c, p in view.cvi_probabilities.items()},
                "nearest_distance": float(view.neighbours[0][1]),
                "reference_distance": float(view.reference_distance),
                "out_of_distribution": bool(view.out_of_distribution),
            }
        )
    return rows


def scenario_wine(mkr: MetaKnowledgeRepository, seeds: Sequence[int]) -> dict[str, Any]:
    """S1: Wine raw vs. standard scaling, and "which CVI would have been best?" on raw data."""
    raw_stages, y = stages("wine", STANDARD)
    out: dict[str, Any] = {}
    for name, stage in (("raw", raw_stages[0]), ("standard", raw_stages[1])):
        runs = []
        for seed in seeds:
            result = _fit(stage.X, mkr, seed)
            runs.append(
                {
                    "seed": seed,
                    "cvi": result.cvi,
                    "algorithm": result.best_config["algorithm"],
                    "n_clusters": _n_clusters(result.labels),
                    "ari": float(adjusted_rand_score(y, result.labels)),
                }
            )
        out[name] = {"runs": runs, "mean_ari": float(np.mean([r["ari"] for r in runs]))}
    best_other = []
    for seed in seeds:
        outcomes = compare_cvis(raw_stages[0].X, y, mkr, seed=seed, **UI_SETTINGS)
        others = [o for o in outcomes if not o.predicted and o.ari is not None]
        best = max(others, key=lambda o: o.ari)
        best_other.append({"seed": seed, "cvi": best.cvi, "ari": float(best.ari)})
    out["best_other_cvi_raw"] = best_other
    return out


def scenario_zoo(mkr: MetaKnowledgeRepository, seeds: Sequence[int]) -> dict[str, Any]:
    """S2: CVI ranking and the next two CVIs as alternatives on raw Zoo, without labels."""
    zoo, y = stages("zoo")
    X = zoo[0].X
    ranking = rank_cvis(X, mkr)
    runs = []
    for seed in seeds:
        main = _fit(X, mkr, seed)
        report = run_alternatives(
            X, mkr, ranking.next_after(main.cvi, 2), seed=seed, existing={main.cvi: main},
            y=y, n_jobs=1, **UI_SETTINGS,
        )  # fmt: skip
        runs.append(
            {
                "seed": seed,
                "clusterings": [
                    {
                        "cvi": a.cvi,
                        "algorithm": a.algorithm,
                        "n_clusters": a.n_clusters,
                        "ari": report.ari_truth.get(a.cvi) if report.ari_truth else None,
                    }
                    for a in report.alternatives
                ],
                "agreement": report.agreement.round(4).to_dict(),
                "cross_ranks": report.cross_ranks.to_dict(),
            }
        )
    return {
        "ranking": ranking.entries,
        "near_tie": ranking.near_tie,
        "out_of_distribution": ranking.out_of_distribution,
        "runs": runs,
    }


def run_all(seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict[str, Any]:
    mkr = MetaKnowledgeRepository.default()
    start = time.perf_counter()
    results = {
        "settings": {**UI_SETTINGS, "seeds": list(seeds), "mkr": "default"},
        "meta_per_stage_wine": meta_per_stage(mkr),
        "s1_wine": scenario_wine(mkr, seeds),
        "s2_zoo": scenario_zoo(mkr, seeds),
    }
    results["seconds"] = round(time.perf_counter() - start, 1)
    return results


def _span(values: Sequence[float]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}-{hi:.2f}"


def claims(results: dict[str, Any]) -> list[tuple[str, str]]:
    """The statements of the paper's demonstration section with the values computed here."""
    s1, s2, meta = results["s1_wine"], results["s2_zoo"], results["meta_per_stage_wine"]
    raw, std = s1["raw"]["runs"], s1["standard"]["runs"]
    n = len(raw)
    three = sum(r["n_clusters"] == 3 for r in std)
    rank = s2["ranking"]
    top = rank[0]
    out = [
        ("S1 raw: clusters", ", ".join(str(r["n_clusters"]) for r in raw)),
        ("S1 raw: mean ARI", f"{s1['raw']['mean_ari']:.2f}"),
        ("S1 raw: out of distribution", str(meta[0]["out_of_distribution"])),
        (
            "S1 raw: best other CVI (ARI, mean over seeds)",
            f"{np.mean([b['ari'] for b in s1['best_other_cvi_raw']]):.2f} "
            f"({', '.join(sorted({SHORT[b['cvi']] for b in s1['best_other_cvi_raw']}))})",
        ),
        (
            "S1 scaling leaves the CVI probabilities unchanged",
            str(meta[0]["cvi_probabilities"] == meta[1]["cvi_probabilities"]),
        ),
        (
            "S1 distance to nearest meta-dataset: raw, scaled (OOD threshold)",
            f"{meta[0]['nearest_distance']:.3f}, {meta[1]['nearest_distance']:.3f} "
            f"({meta[0]['reference_distance']:.2f})",
        ),
        ("S1 standard: mean ARI", f"{s1['standard']['mean_ari']:.2f}"),
        ("S1 standard: seeds with 3 clusters", f"{three} of {n}"),
        (
            "Fig. 3 isolation forest: rows removed, inside the meta-knowledge",
            f"{meta[1]['n_rows'] - meta[2]['n_rows']}, {not meta[2]['out_of_distribution']}",
        ),
        ("S2 predicted CVI (probability)", f"{SHORT[top[0]]} ({top[1]:.2f})"),
        ("S2 out of distribution", str(s2["out_of_distribution"])),
        ("S2 next CVIs of the ranking", ", ".join(SHORT[c] for c, _ in rank[1:3])),
    ]
    by_cvi: dict[str, list[dict]] = {}
    for run in s2["runs"]:
        for c in run["clusterings"]:
            by_cvi.setdefault(c["cvi"], []).append(c)
    for cvi, cs in by_cvi.items():
        algorithms = ", ".join(sorted({c["algorithm"] for c in cs}))
        ks = sorted({c["n_clusters"] for c in cs})
        k = str(ks[0]) if len(ks) == 1 else f"{ks[0]}-{ks[-1]}"
        aris = [c["ari"] for c in cs if c["ari"] is not None]
        label = f"S2 {SHORT[cvi]}: algorithm, clusters, ARI"
        out.append((label, f"{algorithms}, {k}, {_span(aris)}"))
    main = s2["runs"][0]["clusterings"][0]["cvi"]
    agreements = {
        other: [run["agreement"][main][other] for run in s2["runs"]]
        for other in by_cvi
        if other != main
    }
    for other, values in agreements.items():
        out.append((f"S2 agreement {SHORT[main]} vs. {SHORT[other]} (ARI)", _span(values)))
    return out


def markdown(results: dict[str, Any]) -> str:
    seeds = results["settings"]["seeds"]
    lines = [
        "# ML2DAC demo paper: scenario numbers",
        "",
        f"UI defaults ({UI_SETTINGS}), default MKR, seeds {seeds}. "
        f"Computed in {results['seconds']} s.",
        "",
        "| Statement | Value |",
        "|---|---|",
    ]
    lines += [f"| {claim} | {value} |" for claim, value in claims(results)]
    return "\n".join(lines) + "\n"


def figure_cvi_alternatives(results: dict[str, Any], path: Path) -> None:
    """Fig. 2: the clusterings of the predicted CVI and its alternatives on raw Zoo, seed 0."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mkr = MetaKnowledgeRepository.default()
    zoo, y = stages("zoo")
    X = zoo[0].X
    s2 = results["s2_zoo"]
    seed = s2["runs"][0]["seed"]
    main = _fit(X, mkr, seed)
    order = [c["cvi"] for c in s2["runs"][0]["clusterings"]]
    report = run_alternatives(
        X, mkr, order[1:], seed=seed, existing={main.cvi: main}, n_jobs=1, **UI_SETTINGS
    )
    probability = dict(s2["ranking"])
    coords = PCA(n_components=2, random_state=0).fit_transform(X)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, axes = plt.subplots(
        1, len(order) + 1, figsize=(6.0, 1.85),
        gridspec_kw={"width_ratios": [1] * len(order) + [1.05]},
    )  # fmt: skip
    cmap = plt.get_cmap("tab20")
    for ax, alt in zip(axes, report.alternatives, strict=False):
        colors = [cmap(int(lab) % 20) if lab >= 0 else (0.6, 0.6, 0.6, 1) for lab in alt.labels]
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=9, linewidths=0)
        tag = " (predicted)" if alt.cvi == main.cvi else ""
        ax.set_title(
            f"{SHORT[alt.cvi]}{tag}, p={probability[alt.cvi]:.2f}\n"
            f"{alt.algorithm}, k={alt.n_clusters}",
            fontsize=7,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    agreement = report.agreement.rename(index=SHORT, columns=SHORT).astype(float)
    ax = axes[-1]
    ax.imshow(agreement.values, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(agreement))
    ax.set_xticks(ticks, agreement.columns)
    ax.set_yticks(ticks, agreement.index)
    ax.tick_params(length=0)
    for i in ticks:
        for j in ticks:
            v = agreement.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "k")
    ax.set_title("Agreement (ARI)", fontsize=7)
    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(path)
    plt.close(fig)


def figure_meta_per_stage(results: dict[str, Any], path: Path) -> None:
    """Fig. 3: CVI probabilities and distance to the meta-knowledge per stage (Wine)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = results["meta_per_stage_wine"]
    removed = meta[1]["n_rows"] - meta[2]["n_rows"]
    names = ["S0 raw", "S1 + standard scaling", f"S2 + isolation forest (−{removed} rows)"]
    cvis = [c for c in SHORT if any(m["cvi_probabilities"].get(c, 0) > 0 for m in meta)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = ["#94a3b8", "#3b82f6", "#f59e0b"]
    y = np.arange(len(cvis))
    height = 0.26
    for i, (m, color) in enumerate(zip(meta, colors, strict=True)):
        values = [m["cvi_probabilities"].get(c, 0) for c in cvis]
        a.barh(y + (i - 1) * height, values, height, color=color, label=names[i])
    a.set_yticks(y, [SHORT[c] for c in cvis])
    a.invert_yaxis()
    a.set_xlabel("CVI probability")
    a.set_xlim(0, 0.5)
    a.spines[["top", "right"]].set_visible(False)
    distances = [m["nearest_distance"] for m in meta]
    reference = meta[0]["reference_distance"]
    b.bar(range(3), distances, color=colors, width=0.65)
    b.axhline(reference, color="#dc2626", lw=0.8, ls="--")
    b.text(2.45, reference + 0.05, "OOD threshold", color="#dc2626", ha="right", va="bottom",
           fontsize=6.3)  # fmt: skip
    b.set_xticks(range(3), ["S0", "S1", "S2"])
    b.set_ylabel("Distance to nearest\nmeta-dataset")
    b.set_ylim(0, max(distances) * 1.25)
    b.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=6.3, handlelength=1,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.3, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("paper_results"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = run_all(seeds)
        (args.out / "numbers.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (args.out / "numbers.md").write_text(markdown(results), encoding="utf-8")
        if not args.no_figures:
            figure_cvi_alternatives(results, args.out / "fig_cvi_alternatives.pdf")
            figure_meta_per_stage(results, args.out / "fig_meta_learning_per_stage.pdf")
    print(markdown(results))
    return results


if __name__ == "__main__":
    main()
