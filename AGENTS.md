# AGENTS.md

Guidelines for coding agents (and humans) working on this repository. Read this file before
making changes. If a rule here conflicts with a request, stop and ask.

## Project in one paragraph

ML2DAC is an AutoML approach for clustering without labels: meta-learning predicts a cluster
validity index (CVI) and warmstart configurations, then an optimizer searches algorithms and
hyperparameters. `main` is a modernized Python 3.11+ library with a Streamlit UI. The current
goal is a **demo** that adds **manual, transparent preprocessing** to the UI (see
[Demo principles](#demo-principles)).

## Workflow (hard rules)

1. **Never push to `main`.** Every change goes through a feature branch and a pull request.
   `main` is protected; CI must be green before merging. If something lands on `main` by
   accident, revert it via a pull request.
2. **One step, one pull request.** Keep pull requests small and focused on one step of the
   plan. Do not stack unrelated changes. Every pull request targets `main`; no stacked pull
   requests (merging a stacked PR lands it on the other feature branch, not on `main`). If a
   step depends on an open pull request, wait until it is merged.
3. **Do not merge your own pull requests.** The repository owner reviews and merges.
4. **Never touch the `paper`, `reproducibility` and `sigmod_23` branches.** They preserve the
   published implementation and the SIGMOD '23 artifact.
5. **No force pushes** to shared branches and no history rewriting of anything already pushed
   (except your own unreviewed feature branch).
6. **No AI attribution.** Commits are authored by the repository owner. Do not add
   `Co-authored-by` trailers, "generated with ..." lines or similar notes to commits, pull
   requests, issues or code.
7. **English only** for code, comments, docstrings, commit messages, issues and pull requests.

## Pull request format

The owner reviews pull requests mainly through images, so keep the text short:

- **Executive summary**: 3-5 bullets (what changed and why). No long prose.
- **Screenshots** for every UI change: at most ~5, following the user flow, before/after where
  something changed.
- **Architecture diagram before/after** whenever modules, data flow or CI change.
- **Checks**: one line on what was tested.

Images are stored on the orphan branch `pr-assets` (folder per pull request) and linked with
commit-pinned raw URLs, so they never end up in `main`. The template is in
[`.github/pull_request_template.md`](.github/pull_request_template.md).

## Quality gates

Run before every push (CI runs the same on Python 3.11 and 3.13):

```bash
ruff check . && ruff format --check .
pytest                     # full suite; `-m "not slow"` for a quick loop
```

- Every behavior change comes with tests. Bug fixes start with a failing test.
- Do not delete, skip or `xfail` tests to make CI pass. The only exception is a known,
  pre-existing failure with a linked GitHub issue in the `reason`.
- Do not weaken assertions or hand-pick seeds until a test passes. If a result is not robust,
  say so in the pull request.
- Keep runs deterministic: every randomized component takes a `seed`.

## Scientific integrity

- The core method (meta-features, CVI prediction, warmstarts, search space) must not change
  silently. Changes to scoring, CVIs, the search space or the meta-knowledge repository (MKR)
  are called out explicitly in the pull request.
- Regenerate the default MKR (`ml2dac-build-mkr`) only when a pull request is about that, and
  document the command and parameters.
- Report negative or unexpected results honestly; do not tune the demo to hide weaknesses.
- Numbers in the paper come from the **Paper experiments** workflow (all datasets, all
  seeds), never from a single hand-picked run.

## Demo principles

- Preprocessing is **manual and visible**: the user chooses every step (imputation, encoding,
  scaling, outlier handling, feature selection) and sees its effect. Nothing is applied
  automatically or hidden. Defaults are allowed but must be shown in the UI.
- Every preprocessing step is reproducible: it is part of an explicit pipeline object that can
  be inspected and exported.
- Never drop rows or columns silently. If data is removed, the UI says how much and why.

## Security and privacy

- **No secrets** in the repository (tokens, keys, `.env` files). Use environment variables.
- **Uploaded data stays local and in memory.** Do not write uploaded data to disk, logs or
  caches outside the Streamlit session, and do not send it anywhere.
- **No network calls at runtime** (no telemetry, no external APIs, no CDN assets). The UI binds
  to `127.0.0.1` by default and Streamlit usage statistics stay disabled.
- **Never deserialize untrusted input** with `pickle`, `joblib.load`, `eval`, `exec` or
  `yaml.load`. Uploaded files are parsed as CSV only; enforce size limits.
- Do not render user-provided strings as HTML (`unsafe_allow_html=True`) or Markdown without
  escaping (column names are user input).
- Do not run shell commands built from user input.

## Dependencies and data

- Add dependencies only when necessary, with a lower bound in `pyproject.toml`, and mention
  them in the pull request. Prefer what is already installed (NumPy, pandas, scikit-learn,
  Plotly, Streamlit).
- Do not commit large files. CSVs are tracked with Git LFS (`.gitattributes`). Demo datasets
  must be small and their source and license noted.

## Repository map

```
src/ml2dac/
├── clustering_cs/   search space of 9 algorithms + configuration evaluation
├── cvis/            internal and external cluster validity indices
├── meta_learning/   meta-features, MKR, learning phase, application phase (ML2DAC)
├── optimizers/      Optuna, random search, SMAC behind one interface
├── preprocessing/   manual, transparent preprocessing pipeline with step reports
├── mcp/             MCP server for agents (ml2dac-mcp); same security rules as the UI
├── experiments/     warm- vs. cold-start benchmark, paper grid (real_world, summary)
├── ui/              Streamlit app, Plotly figures, dataset generators
└── data/            pre-built default MKR
tests/               pytest suite (unit, integration, UI via streamlit.testing)
```

Useful commands:

```bash
pip install -e ".[dev,ui,mcp]"   # library + tests + UI + MCP server
ml2dac-ui                        # start the UI on 127.0.0.1:8501
ml2dac-mcp                       # MCP server (stdio) for agents
```
