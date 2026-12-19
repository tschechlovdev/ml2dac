# ML2DAC demo: clickthrough and recording

A ~4.5 minute walkthrough: explicit preprocessing (Wine), checking the predicted CVI without
labels (Zoo), and an agent using the same diagnostics via MCP (Wine). The same storyline serves
as live demo script and as the basis for the demo video.

## Record the video

```bash
pip install -e ".[ui,demo,mcp]"
playwright install chromium          # once; or pass --browser /path/to/chrome
python demo/record_demo.py           # scenarios 1-2: demo/output/ml2dac_demo.mp4 (needs ffmpeg)
python demo/record_mcp_clip.py       # scenario 3: demo/output/ml2dac_mcp_clip.mp4
```

`record_demo.py` starts the app on a free local port, clicks through the scenes below in a
headless browser, overlays captions and a visible cursor, and stops the app again. Options:
`--out DIR`, `--browser PATH`, `--slow FACTOR` (e.g. `1.5` for more time per scene),
`--no-captions`. `record_mcp_clip.py` plays a scripted agent (no LLM) against the MCP server
and records the live responses in a terminal-style page. The clip goes before the takeaways
title of the UI recording. Videos are not committed (see `.gitignore`).

## Storyline

Three scenarios on real data (example datasets, seed 0, default settings; numbers checked
against the library):

| # | Scene | What to click / call | Caption / message |
|---|-------|----------------------|-------------------|
| 0 | Intro | – | AutoML for clustering without labels, transparent preprocessing, visible meta-learning. |
| 1 | Wine, raw | *Example dataset* → Wine, *Run ML2DAC* | Predicted CH, out of distribution; 12 clusters, ARI 0.15. |
| 2 | Wine, which CVI? | *Compare CVIs* | Another CVI helps only a little (DBCV 0.40): the problem is the data. |
| 3 | Wine, scaled | *Add a step* → Scaling, *Run* | Meta-learning does not see the step; 3 clusters, ARI 0.90. |
| 4 | Zoo, raw | Dataset → Zoo, remove the step, *Run* | Predicted COP: 2 clusters. |
| 5 | CVI ranking | *CVI ranking & alternatives* | COP first, but only p = 0.39 and out of distribution. |
| 6 | Alternatives | *Run alternatives* (CH, DBCV) | COP and CH agree on 2 clusters, DBCV finds 12; agreement 0.47 without labels. |
| 7 | Check + adopt | ARI per alternative, *Use this result* (DBCV) | DBCV 0.75 vs. COP 0.40; DBCV becomes the result. |
| 8 | Agent via MCP | `load_dataset`, `explain_meta_learning`, `preprocess`, `run_ml2dac`, `compare_stages`, `get_cluster_summary` | Meta-learning unsure and blind to scaling; both stages run; proposal with its evidence. |
| 9 | Takeaways | – | Preprocessing matters; the CVI choice can be uncertain; ML2DAC shows both, in the UI and via MCP. |

## Talking points (live demo)

- **Transparency:** nothing is applied automatically; every row removal is reported.
- **Meta-learning reacts to preprocessing:** out-of-distribution warning and CVI switch
  after outlier removal (scene 4 → 6).
- **CVI vs. ARI:** stage comparison shows cases where the CVI improves but ARI drops
  (research question in issue #10).
