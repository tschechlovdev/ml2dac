# ML2DAC demo: clickthrough and recording

A ~4 minute walkthrough of the UI: from messy data via explicit preprocessing to comparing
clustering results stage by stage. The same storyline serves as live demo script and as the
basis for the demo video.

## Record the video

```bash
pip install -e ".[ui,demo]"
playwright install chromium          # once; or pass --browser /path/to/chrome
python demo/record_demo.py           # writes demo/output/ml2dac_demo.mp4 (needs ffmpeg)
```

The script starts the app on a free local port, clicks through the scenes below in a headless
browser, overlays captions and a visible cursor, and stops the app again. Options:
`--out DIR`, `--browser PATH`, `--slow FACTOR` (e.g. `1.5` for more time per scene),
`--no-captions`. Videos are not committed (see `.gitignore`).

## Storyline

Two scenarios on real data (example datasets, seed 0, default settings; numbers checked
against the library):

| # | Scene | What to click | Caption / message |
|---|-------|---------------|-------------------|
| 0 | Intro | – | AutoML for clustering without labels, transparent preprocessing, visible meta-learning. |
| 1 | Wine, raw | *Example dataset* → Wine, *Run ML2DAC* | No preprocessing: 12 clusters, ARI 0.14; the largest units dominate. |
| 2 | Wine, scaled | *Add a step* → Scaling, *Run* | Standard scaling: 3 clusters, ARI 0.90. |
| 3 | Breast cancer, raw | Dataset → Breast cancer, remove the step, *Run* | Meta-learning predicts COP, ARI 0.29. |
| 4 | Breast cancer, scaled | *Add a step* → Scaling, Meta-learning per stage | Prediction stays COP: meta-features are computed on standardised data, scaling is invisible. |
| 5 | Run | *Run* | Predicted CVI gives only ARI 0.10. |
| 6 | Which CVI? | *Compare CVIs* | Silhouette would reach 0.65: preprocessing changed which CVI fits, not the prediction. |
| 7 | Outliers | *Add a step* → Outlier handling, Isolation Forest | Meta-features change, prediction switches to Calinski-Harabasz. |
| 8 | Run | *Run* | ARI 0.73. |
| 9 | Takeaways | – | Preprocessing matters; meta-features do not see every step; ML2DAC makes both visible. |

## Talking points (live demo)

- **Transparency:** nothing is applied automatically; every row removal is reported.
- **Meta-learning reacts to preprocessing:** out-of-distribution warning and CVI switch
  after outlier removal (scene 4 → 6).
- **CVI vs. ARI:** stage comparison shows cases where the CVI improves but ARI drops
  (research question in issue #10).
