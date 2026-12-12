# ML2DAC demo: clickthrough and recording

A ~3 minute walkthrough of the UI: from messy data via explicit preprocessing to comparing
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

| # | Scene | What to click | What to say / caption |
|---|-------|---------------|-----------------------|
| 1 | Intro | – | ML2DAC: AutoML for clustering without labels; this demo adds transparent, manual preprocessing. |
| 2 | Messy data | Sidebar: *Make the data messy* → **Data** tab | Real tables have missing values, different units, outliers, categorical and ID columns. |
| 3 | Nothing happens silently | **Preprocessing** tab | Default is *no preprocessing*. ML2DAC cannot run before missing values are handled explicitly. |
| 4 | Column plan | Set `x1` → *median* | Every decision is visible and reported. Meta-learning warns: the data lies far outside the meta-knowledge (nearest meta-dataset at distance ~84, typical < 4.2). |
| 5 | Scaling | *Add a step* → Scaling (standard) | Scaling does not change what meta-learning concludes (meta-features are computed on standardised data). |
| 6 | Outliers | *Add a step* → Outlier handling (IQR) | Removing outliers moves the data into the meta-knowledge; the predicted CVI switches. Removed rows are reported. |
| 7 | Order matters | Move the outlier step up (↑) | Steps can be reordered and configured; multivariate methods such as LOF depend on the scaling before them. |
| 8 | Run | Sidebar: *Run ML2DAC* → **Results** | Meta-learning picks the CVI and warmstarts; the optimizer searches algorithm and hyperparameters. |
| 9 | Compare stages (apply) | *Compare preprocessing stages*: 3 configurations, *Compare stages* | The best configurations applied to every stage. CVI scores are only comparable within a stage; ARI across stages. |
| 10 | Compare stages (rerun) | Mode *Run ML2DAC again on every stage* → *Compare stages* | ML2DAC adapts to each stage. A higher CVI does not always mean a better clustering. |
| 11 | Outro | – | Takeaways: explicit preprocessing, meta-learning made visible, stage-by-stage comparison. |

## Talking points (live demo)

- **Transparency:** nothing is applied automatically; every row removal is reported.
- **Meta-learning reacts to preprocessing:** out-of-distribution warning and CVI switch
  after outlier removal (scene 4 → 6).
- **CVI vs. ARI:** stage comparison shows cases where the CVI improves but ARI drops
  (research question in issue #10).
