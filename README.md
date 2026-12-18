# ML2DAC: Meta-Learning to Democratize AutoML for Clustering Analyses

> **Looking for the code used in the paper?** The original research implementation (Python 3.9,
> SMAC-based, including all experiment scripts) is preserved unchanged on the
> [`paper`](https://github.com/tschechlovdev/ml2dac/tree/paper) branch. The `main` branch contains a
> modernized re-implementation for Python 3.11+ (see [Relationship to the paper](#relationship-to-the-paper)).
> The SIGMOD '23 reproducibility artifact is additionally available on the
> [`reproducibility`](https://github.com/tschechlovdev/ml2dac/tree/reproducibility) branch.

ML2DAC is an AutoML approach for **clustering without labels**. Analysts have to solve the
*combined algorithm selection and hyperparameter optimization* (CASH) problem: which of many
clustering algorithms, with which hyperparameters, judged by which cluster validity index (CVI)?
Novice analysts in particular struggle with this. ML2DAC uses **meta-learning** on past clustering
evaluations to

1. **select a CVI** that is likely to agree with the (unknown) ground truth of the new dataset, and
2. **select warmstart configurations** that performed well on similar datasets,

so that analysts obtain a good clustering in a short time. (The paper additionally describes
meta-learned pruning of the search space; see
[Relationship to the paper](#relationship-to-the-paper).)

## Contents

- [Relationship to the paper](#relationship-to-the-paper)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Streamlit UI](#streamlit-ui)
- [Use ML2DAC from an agent (MCP)](#use-ml2dac-from-an-agent-mcp)
- [Package layout](#package-layout)
- [Data in this repository](#data-in-this-repository)
- [Development](#development)
- [Citation](#citation)

## Relationship to the paper

| Branch | Content |
| --- | --- |
| [`paper`](https://github.com/tschechlovdev/ml2dac/tree/paper) | Implementation **as used in the paper**: Python 3.9, SMAC, `src/ClusteringCS`, `src/MetaLearning`, `src/Experiments`, … Use this branch to inspect or reproduce the published implementation. |
| [`reproducibility`](https://github.com/tschechlovdev/ml2dac/tree/reproducibility) | SIGMOD reproducibility artifact with step-by-step instructions (`reproducibility.md`). |
| `main` | Modernized library (this README): Python 3.11+, current scikit-learn/NumPy/pandas, Optuna and SMAC backends, tests, Streamlit UI, pre-built MKR. |

The modernization keeps the core idea of the paper (meta-feature based CVI prediction, KD-tree
based warmstart selection, optimization over a conditional search space of nine clustering
algorithms) but is **not** a bit-exact reproduction of the paper's experiments. Differences
include the optimizer backend (Optuna TPE by default instead of SMAC), a newly generated synthetic
default MKR, and the fact that search-space pruning is user-controlled (`algorithms`,
`max_clusters`) instead of meta-learned. Results reported in the paper, and the experiment code
that produced them, belong to the `paper` branch.

## How it works

ML2DAC has an **offline learning phase** and an **online application phase**.

**Learning phase** (done once; the result is the Meta-Knowledge Repository, MKR)

1. Take a repository of datasets with ground-truth labels.
2. Extract **meta-features** of each dataset (statistical, nearest-neighbour, PCA, Hopkins
   statistic, optionally `pymfe`).
3. Evaluate a pool of random clustering configurations on each dataset, rate them with every
   internal CVI and with the external ARI against the ground truth.
4. The CVI whose scores correlate best (Spearman) with the ARI is the dataset's best CVI. For
   every CVI, the top configurations are stored as warmstart candidates.

**Application phase** (for a new, unlabeled dataset)

1. Extract the meta-features of the new dataset.
2. A **classifier** (random forest) trained on the MKR predicts the best-suited internal CVI.
3. A **KD-tree** over the meta-features retrieves the most similar meta-datasets; their best
   configurations for the chosen CVI become **warmstart configurations**.
4. An **optimizer** (Optuna TPE, random search or SMAC) searches the conditional search space of
   9 clustering algorithms, starting with the warmstarts and maximising the chosen CVI.
5. The best configuration and its clustering are returned.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Learning phase (offline)"]
        D[(Meta-datasets<br/>with labels)] --> MFE1[Meta-feature<br/>extraction]
        D --> EV1[Evaluate configurations<br/>internal CVIs vs. ARI]
        MFE1 --> MKR[(Meta-Knowledge<br/>Repository)]
        EV1 --> MKR
    end

    subgraph Online["Application phase (online)"]
        RAW[/New raw table/] --> PRE[Preprocessing<br/>manual, explicit]
        PRE --> X[/Feature matrix X/]
        X --> MFE2[Meta-feature<br/>extraction]
        MFE2 --> CVIP[CVI prediction<br/>random forest]
        MFE2 --> KNN[Similar datasets<br/>KD-tree]
        MKR --> CVIP
        MKR --> KNN
        KNN --> WS[Warmstart<br/>configurations]
        CVIP --> OPT
        WS --> OPT[Optimizer<br/>Optuna / Random / SMAC]
        SS[Search space<br/>9 algorithms] --> OPT
        OPT <--> EVAL[Configuration evaluation<br/>run algorithm + CVI]
        OPT --> RES[/ML2DACResult<br/>best config, labels, history/]
    end
```

Module dependencies inside the package:

```mermaid
flowchart TD
    ui[ui<br/>Streamlit app, plots, data generators] --> meta
    ui --> pre[preprocessing<br/>explicit pipeline + step reports]
    experiments[experiments<br/>warm vs. cold start] --> meta
    meta[meta_learning<br/>ML2DAC, MKR, learning phase,<br/>meta-feature extractor] --> opt
    meta --> cs
    meta --> cvis
    opt[optimizers<br/>Optuna, random, SMAC] --> cs
    cs[clustering_cs<br/>search space + evaluation] --> cvis
    cvis[cvis<br/>internal + external indices]
```

Key design decisions:

- **One optimizer interface.** Optuna (TPE), random search and SMAC implement the same
  `Optimizer` abstraction and accept warmstart configurations, so backends are interchangeable
  and warm vs. cold start (`n_warmstarts=0`) can be compared directly.
- **Uniform "larger is better" CVIs.** Davies-Bouldin and COP are sign-flipped inside the
  optimizer. Degenerate clusterings (single cluster, mostly noise, estimator failures) receive a
  failure score instead of raising.
- **No pickles.** The MKR is a gzip-compressed JSON file; the scaler, KD-tree and classifier are
  derived deterministically at load time.
- **Works out of the box.** A pre-built MKR (150 synthetic meta-datasets) ships with the package.

## Installation

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"      # library + tests + Streamlit UI
pip install -e ".[smac]"        # optional: SMAC3 optimizer backend
```

## Quick start

```python
from ml2dac import ML2DAC
from ml2dac.ui.data_generator import generate_dataset

X, y = generate_dataset("blobs", n_samples=300, n_clusters=4, noise=0.5)

result = ML2DAC().fit(X, n_trials=30)  # CVI predicted, 5 warmstarts, Optuna
print(result.cvi, result.best_config, result.best_score)
print(result.evaluate(y))  # internal CVIs + ARI/AMI/... if labels are given
labels = result.labels
```

Useful options of `ML2DAC.fit`:

| Argument | Meaning |
| --- | --- |
| `cvi="auto"` / `"silhouette"`, … | predict the CVI with meta-learning or fix it manually |
| `n_warmstarts` | warmstart configurations taken from similar meta-datasets (`0` = cold start) |
| `algorithms`, `max_clusters` | prune the search space |
| `time_limit`, `n_trials` | optimization budget |
| `callback` | called with every finished trial (progress reporting) |

`ML2DAC(optimizer="optuna" | "random" | "smac", seed=…, mkr=…)` selects the backend,
random seed and MKR. See [`examples/demo_clustering.py`](examples/demo_clustering.py) for a
runnable tour including warmstart-vs-coldstart comparison
(`ml2dac.experiments.compare_warm_cold`).

### Paper experiments (real-world data)

The grid behind the demo paper (preprocessing pipelines x cluster-size guard on/off x all
internal CVIs x seeds, plus k-means with the true k as reference) runs on the labelled
datasets in `real_world_data/` (Git LFS):

```bash
pip install -e ".[paper]"
python -m ml2dac.experiments.real_world --data real_world_data/wine.csv --out results
python -m ml2dac.experiments.summary --results results --out results/summary
```

`--preset paper` uses the application settings of the SIGMOD '23 real-world experiment instead:
100 trials, 50 warmstarts from the single most similar meta-dataset, clustering on a
standardised copy (as the paper's optimizer did), search space limited to
the algorithms of these warmstarts (`ML2DAC.fit(..., limit_algorithms=True)`), all rows, only
the predicted CVI and k up to `min(200, n / 2)`; pipelines raw and standard; at most 15 min per
run (the paper allowed 2 h). Combine it with the
paper MKR (`--mkr src/ml2dac/data/paper_mkr.json.gz`). The summary reports mean and median ARI
and a per-dataset table.

On GitHub, the manually triggered workflow **Paper experiments**
([`.github/workflows/experiments.yml`](.github/workflows/experiments.yml)) runs one job per
dataset and uploads the JSON lines, `summary.md` (tables + Wilcoxon tests) and figures as
artifacts.

### Paper meta-features (pymfe)

`ml2dac-build-mkr --meta-features paper` uses the meta-features of the paper's real-world
experiment instead of the 22 native ones: all label-free features of the pymfe groups
`statistical` and `general` (48 values, missing values set to 0), computed on min-max scaled
data. Because the learned knowledge (best CVI, warmstarts) does not depend on the
meta-features, `--reuse-learning` swaps them in an existing MKR without a new learning phase:

```bash
ml2dac-build-mkr --source paper --meta-features paper \
  --reuse-learning src/ml2dac/data/paper_mkr.json.gz --out src/ml2dac/data/paper_mkr_pymfe.json.gz
```

`paper_mkr_pymfe.json.gz` is built with exactly this command. Applications pick up the
extractor settings from the MKR file automatically.

The paper computed its meta-features on the data *as given* (no scaling, all rows). With
`--meta-features paper-raw` (or `native-raw` for the native set) the extractor does the same;
by default it standardises its input, which makes meta-features unit-free but blind to scaling
steps. `paper_mkr_pymfe_raw.json.gz` is built like `paper_mkr_pymfe.json.gz` with
`--meta-features paper-raw`; its values match the paper's stored meta-features. Note that it
keeps this library's learned labels, and that the paper's CVI classifier was trained without a
fixed seed: retraining it on the paper's own meta-features and labels with 20 seeds agrees with
the stored model on only 8-17 of 21 real-world datasets.

### Building your own MKR (learning phase)

```python
from ml2dac import ML2DAC, MetaKnowledgeRepository
from ml2dac.meta_learning import LearningPhase

mkr = LearningPhase(n_configs=60, top_k=3).build([("name", X, y_true), ...])
mkr.save("my_mkr.json.gz")
model = ML2DAC(MetaKnowledgeRepository.load("my_mkr.json.gz"))
```

The default MKR can be rebuilt with `ml2dac-build-mkr --n-datasets 150 --n-configs 40`. The shipped file
is built with exactly this command (seed 0, `--n-jobs` does not change the result).

### The paper's meta-knowledge

The default MKR is small (150 synthetic datasets with 150-400 points, 2-8 features and 2-8
clusters) so that it ships with the package and builds quickly. The SIGMOD '23 paper used 78
larger synthetic datasets (gaussian and varied blobs with k, d in {10, 30, 50}; circles and
moons with noise in {0, 0.01, 0.05, 0.1}; n in {1000, 5000, 10000}).
`ml2dac.meta_learning.paper_datasets` regenerates them with the paper's generator settings and
seed, and the learning phase of this library turns them into an MKR:

```bash
ml2dac-build-mkr --source paper --list                     # the 78 dataset names
ml2dac-build-mkr --source paper --paper-settings --max-clusters 200 --out paper_mkr.json.gz
```

`--paper-settings` follows the paper's learning phase: an optimizer maximises ARI for 100
trials per meta-dataset (`--strategy optimize`; the paper used SMAC, here Optuna TPE), all
internal CVIs are computed for every evaluated configuration, the best CVI is the one with the
highest Spearman correlation to ARI, and the warmstarts are the configurations with the highest
ARI (`--warmstarts-by ari`, without repeating an algorithm with the same ARI; 50 per
meta-dataset, `--top-k 50`). The default MKR
uses 40 random configurations and the top configurations per CVI instead.

Building all 78 datasets takes hours on a laptop. The manually triggered workflow **Build MKR**
([`.github/workflows/build-mkr.yml`](.github/workflows/build-mkr.yml)) learns one dataset per
job, merges the shards and pushes the result to a new branch `mkr/<source>-<run id>` for a
pull request. Meta-features (no pymfe), search space and optimizer (Optuna TPE instead of SMAC)
are those of this library, so the result follows the paper's meta-datasets and learning
procedure but is not a bit-exact copy of the paper's MKR.

Dunn, COP and DBCV need all pairwise distances. In the UI and the application phase they are
computed on a fixed subsample of 5,000 points for larger datasets, to protect against large
uploads (`MAX_PAIRWISE_SAMPLES` in `ml2dac.cvis.internal`). The learning phase uses all points
by default, as in the paper (`ml2dac-build-mkr --cvi-max-samples N` sets a limit). For the
largest paper meta-dataset (n = 10,000, d = 50) this needs at most about 2 GB per process.
Agglomerative clustering is skipped above 20,000 points (`MAX_AGGLOMERATIVE_SAMPLES`) instead of
running out of memory.

To rebuild only some meta-datasets, run the workflow with `name_filter` (e.g. `n=10000`) and
`reuse_run` (the id of an earlier run); all other shards are taken from that run.

One more difference matters for the large datasets: to keep memory bounded, Dunn, COP and DBCV
are computed on a fixed random subsample of 5,000 points (seed 0) when a dataset is larger,
and silhouette on at most 10,000 points (`MAX_PAIRWISE_SAMPLES` and `MAX_SILHOUETTE_SAMPLES`
in `ml2dac.cvis.internal`). For the paper's meta-datasets this affects Dunn, COP and DBCV on
the 26 datasets with n = 10,000 (silhouette and n <= 5,000 are computed on all points), so their
learned best CVI can differ from a computation on all points. With the subsample, the largest meta-dataset (n =
10,000, d = 50, k = 50) needs about 1 GB per process for every algorithm and CVI.

## Streamlit UI

```bash
ml2dac-ui                       # or: streamlit run src/ml2dac/ui/app.py
```

The server binds to `127.0.0.1` by default (`ml2dac-ui --host … --port …` to change).

![ML2DAC Streamlit UI](assets/ui_screenshot.png)

* **Dataset** — example datasets with known classes (Wine, Breast cancer Wisconsin,
  Iris; UCI, CC BY 4.0, shipped with scikit-learn), synthetic generators (Gaussian, anisotropic and varied-variance blobs, moons,
  circles, `make_classification`) with controls for sample/feature/cluster count, noise and
  seed, or upload your own CSV. *Make the data messy* injects missing values, a categorical
  column, outliers, a feature in a different unit and an ID column to demonstrate
  preprocessing.
* **Preprocessing** — explicit, manual pipeline (`ml2dac.preprocessing`), **empty by
  default** (no preprocessing). A column plan (feature / ignore / ground-truth label,
  missing-value handling, encoding) is followed by optional steps in a user-defined order:
  outlier handling (IQR, z-score, Isolation Forest, LOF; remove or clip) and scaling
  (standard, min-max, robust), each with its parameters. Every step is shown with what it
  changed; removed rows are reported, never dropped silently. The plan can be downloaded as
  JSON. ML2DAC runs on exactly this data (meta-features are extracted from a standardised
  copy to match the MKR).
  *Meta-learning per stage* shows live what ML2DAC concludes after every stage
  (`ml2dac.meta_learning.explain_meta_learning`): predicted CVI with probabilities, nearest
  meta-datasets with distances, the meta-features that changed most, and a warning when the
  data lies outside the meta-knowledge (nearest meta-dataset farther than the 95 % quantile of
  neighbour distances within the MKR).
* **AutoML configuration** — auto-predicted vs. manual CVI, optimizer backend, number of
  iterations and warmstarts, algorithm subset / maximum number of clusters (search-space
  pruning), optional cold-start comparison.
* **Results** — 2D/3D Plotly scatter plots (raw data, ground truth, predicted clusters),
  live progress bar, best configuration, convergence curve, CVI prediction probabilities and
  the full optimization history.
  With ground truth, the Results tab shows the ARI and *Which CVI would have been best?*
  runs ML2DAC once per CVI (`ml2dac.experiments.compare_cvis`) to show when the predicted
  CVI does not fit the data.
  *Compare preprocessing stages* shows the top-1..3 clusterings after every stage, either by
  applying this run's best configurations to every stage or by running ML2DAC again per stage
  (`ml2dac.experiments.evaluate_stages`), with ARI when ground truth exists.
* **Benchmark** — Silhouette, Davies-Bouldin, Calinski-Harabasz and DBCV of the result,
  ARI/AMI when ground truth exists, plus warm- vs. cold-start summary.

## Use ML2DAC from an agent (MCP)

`ml2dac-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server (stdio) that
lets an agent such as Claude Code or IBM Bob profile data, build preprocessing pipelines, run
ML2DAC, compare stages and inspect meta-learning, and then explain the results.

```bash
pip install -e ".[mcp]"
```

| Tool | Purpose |
|------|---------|
| `load_dataset` | CSV below the data directory, a generator (incl. `messy=True`) or a built-in example (`iris`, `wine`, `breast_cancer`) -> `dataset_id`, profile |
| `profile_dataset` | column kinds, missing/distinct values, tiny sample, default plan |
| `preprocess` | explicit plan (column overrides + ordered steps) -> `pipeline_id`, report per step |
| `explain_meta_learning` | predicted CVI, nearest meta-datasets, out-of-distribution flag per stage |
| `run_ml2dac` | search on the final stage -> `run_id`, best/top-3 configurations, noise, ARI |
| `compare_stages` | results after every stage (`apply` the run's configurations or `rerun`) |
| `get_cluster_summary` | cluster sizes and feature means in original units |

The resource `ml2dac://guide` and the prompt `analyse_dataset` describe the workflow and its
pitfalls (CVI scores are only comparable within a stage, out-of-distribution data, ...).

`python examples/mcp_walkthrough.py` plays an agent session (scripted tool calls through a real
MCP client, no LLM) on two real-world datasets: wine without vs. with scaling, and
breast_cancer (WDBC), where the predicted CVI does not react to scaling but a different CVI
would have been better.

**Claude Code**

```bash
claude mcp add ml2dac --env ML2DAC_MCP_DATA_DIR=/path/to/data -- ml2dac-mcp
```

**Any MCP client (stdio), e.g. `.mcp.json`**

```json
{
  "mcpServers": {
    "ml2dac": {
      "command": "ml2dac-mcp",
      "env": { "ML2DAC_MCP_DATA_DIR": "/path/to/data" }
    }
  }
}
```

Security: files are only read below `ML2DAC_MCP_DATA_DIR` (default: the working directory),
only `.csv` (max. 50 MB, 100,000 rows); paths outside it, including symlinks, are rejected. The
server makes no network calls, keeps data in memory only (at most 20 datasets, pipelines and
runs each) and returns summaries, never full data.

## Package layout

```
src/ml2dac/
├── clustering_cs/   9 algorithms, conditional search space, configuration evaluation
├── cvis/            internal (Silhouette, DB, CH, Dunn, DBCV, COP, Coggins-Jain)
│                    and external (ARI, AMI, homogeneity, completeness, V, FM) indices
├── meta_learning/   meta-features, MKR, learning phase, application phase (ML2DAC)
├── optimizers/      Optuna (TPE), random search, SMAC behind one interface
├── preprocessing/   manual, transparent preprocessing pipeline with step reports
├── mcp/             MCP server for agents (ml2dac-mcp) around a stateful service
├── experiments/     warm- vs. cold-start benchmark, paper grid (real_world, summary)
├── ui/              Streamlit app, Plotly figures, dataset generators
└── data/            pre-built default MKR
```

The nine supported clustering algorithms are KMeans, MiniBatchKMeans, Gaussian mixture,
Agglomerative (Ward), Birch, Spectral, DBSCAN, MeanShift and Affinity Propagation.

## Data in this repository

- [`evaluation_results/`](evaluation_results) — CSV results of the paper's evaluation
  (Section 7), stored with Git LFS.
- [`real_world_data/`](real_world_data) — real-world datasets used in the paper's evaluation.

## Development

```bash
pytest                      # full suite (unit, integration, UI via streamlit.testing)
pytest -m "not slow"        # skip the slower end-to-end tests
ruff check . && ruff format --check .
```

## Citation

If you use ML2DAC, please cite the paper:

```bibtex
@article{TrederTschechlov2023ML2DAC,
  author  = {Treder-Tschechlov, Dennis and Fritz, Manuel and Schwarz, Holger and Mitschang, Bernhard},
  title   = {{ML2DAC}: Meta-Learning to Democratize AutoML for Clustering Analysis},
  journal = {Proceedings of the ACM on Management of Data},
  volume  = {1},
  number  = {2},
  year    = {2023},
  doi     = {10.1145/3589289}
}
```
