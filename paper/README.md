# Reproducing the ML2DAC demo paper (SIGMOD 2027)

Every number and figure in the paper comes from code in this repository.

| Paper | Source | Command |
|---|---|---|
| Table 1, lessons L1-L5 | **Paper experiments** workflow: 22 UCI datasets, 4 pipelines, guard on/off, 7 CVIs, 5 seeds | Actions → *Paper experiments* → *Run workflow* with the defaults (or locally: `python -m ml2dac.experiments.real_world --data real_world_data/<name>.csv --out results` per dataset, then `python -m ml2dac.experiments.summary --results results`) |
| Scenarios S1-S2, Figs. 2-3 | `ml2dac.experiments.demo_paper` (UI defaults: 30 trials, 5 warmstarts, at most 12 clusters; default MKR; 5 seeds) | `python -m ml2dac.experiments.demo_paper --out paper_results` (about 1.5 minutes), or Actions → *Demo paper* |
| Fig. 1 | drawing | `python paper/fig_architecture.py paper_results/fig_architecture.pdf` |
| Scenario S3, video | recorders on branch `feature/demo-recording` | `python demo/record_demo.py`, `python demo/record_mcp_clip.py` |

Install with `pip install -e ".[paper]"` (adds matplotlib).

`demo_paper` writes:

- `numbers.md`: each statement of the demonstration section with its value, for example
  "S1 raw: mean ARI | 0.14"
- `numbers.json`: all runs (per seed: CVI, algorithm, number of clusters, ARI; agreement and
  cross ranks of the CVI alternatives)
- `fig_cvi_alternatives.pdf` (Fig. 2, seed 0) and `fig_meta_learning_per_stage.pdf` (Fig. 3)

Labels are only used to report the ARI; ML2DAC never sees them.
