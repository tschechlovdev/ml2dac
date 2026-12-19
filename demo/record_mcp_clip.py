"""Record the MCP clip (scenario 3): a scripted agent drives the ML2DAC MCP server.

The script plays the agent (no LLM): it calls the same MCP tools an LLM agent would and shows
the live responses in a terminal-style page, which Playwright records as video.

Usage::

    python demo/record_mcp_clip.py [--out demo/output] [--slow 1.0]
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import shutil
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

from mcp.client.client import Client
from playwright.sync_api import sync_playwright

from ml2dac.mcp.server import create_server

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1600, 900
RUN = {"n_trials": 30, "n_warmstarts": 5, "max_clusters": 12, "seed": 0}
STANDARD = {"steps": [{"kind": "scaling", "method": "standard"}]}


async def collect() -> list[dict[str, Any]]:
    """Run the agent's tool calls against the MCP server and return the events to show."""
    events: list[dict[str, Any]] = []

    def show(kind: str, text: str, pause: float = 1.0) -> None:
        events.append({"kind": kind, "text": text, "pause": pause})

    async with Client(create_server()) as client:

        async def call(tool: str, shown: str, **args: Any) -> dict[str, Any]:
            show("call", f"{tool}({shown})", 0.9)
            res = await client.call_tool(tool, args)
            if res.is_error:
                raise RuntimeError(f"{tool} failed: {res.content[0].text}")
            return res.structured_content

        def stage_name(stage: str) -> str:
            return "raw" if stage == "Columns" else stage

        def explain_text(e: dict[str, Any]) -> tuple[str, str]:
            p = e["cvi_probabilities"][e["predicted_cvi"]]
            near = e["nearest_meta_datasets"][0]
            text = (
                f"stage '{stage_name(e['stage'])}': predicted CVI {e['predicted_cvi']} "
                f"(p = {p:.2f}); "
                f"nearest meta-dataset at {near['distance']:.2f} > reference "
                f"{e['reference_distance']:.2f}"
            )
            warn = "OUT OF DISTRIBUTION: CVI prediction and warmstarts are unreliable"
            return text, (warn if e["out_of_distribution"] else "")

        show("caption", "The agent loads the data and looks at it.", 0.2)
        ds = await call("load_dataset", 'example="wine"', example="wine")
        cols = {c["column"]: c for c in ds["columns"]}
        numeric = sum(c["kind"] == "numeric" for c in ds["columns"])
        show(
            "resp",
            f"{ds['n_rows']} rows, {numeric} numeric columns, no missing values; e.g. "
            f"hue = {cols['hue']['example']}, magnesium = {cols['magnesium']['example']}, "
            f"proline = {cols['proline']['example']}",
            1.6,
        )
        show("caption", "13 measurements on very different scales.", 3.5)

        raw = (await call("preprocess", "dataset_id=<wine>", dataset_id=ds["dataset_id"]))[
            "pipeline_id"
        ]
        show("resp", "pipeline 'raw': no preprocessing", 0.6)
        e_raw = await call("explain_meta_learning", "pipeline_id=<raw>", pipeline_id=raw)
        text, warn = explain_text(e_raw)
        show("resp", text, 0.8)
        if warn:
            show("warn", warn, 0.8)
        p_raw = e_raw["cvi_probabilities"][e_raw["predicted_cvi"]]
        show(
            "caption",
            f"Meta-learning is unsure: p = {p_raw:.2f}, and the data lies outside its "
            "meta-knowledge.",
            4.5,
        )

        show(
            "caption",
            "The agent proposes standard scaling and checks what meta-learning sees.",
            0.2,
        )
        std = (
            await call(
                "preprocess",
                'dataset_id=<wine>, plan={scaling: "standard"}',
                dataset_id=ds["dataset_id"],
                plan=STANDARD,
            )
        )["pipeline_id"]
        show("resp", "pipeline 'scaled': 1 step (standard scaling)", 0.6)
        e_std = await call(
            "explain_meta_learning",
            'pipeline_id=<scaled>, stage="scaling"',
            pipeline_id=std,
            stage="scaling",
        )
        text, warn = explain_text(e_std)
        show("resp", text, 0.8)
        if warn:
            show("warn", warn, 0.8)
        same = e_std["cvi_probabilities"] == e_raw["cvi_probabilities"]
        show(
            "caption",
            "Nothing changes: meta-learning cannot judge this step. So the agent runs both."
            if same
            else "The prediction changes with scaling. The agent runs both stages.",
            4.5,
        )

        r_std = await call("run_ml2dac", 'pipeline_id=<scaled>, cvi="auto"', pipeline_id=std, **RUN)
        show(
            "resp",
            f"CVI {r_std['cvi']} (predicted), {r_std['best_config']['algorithm']}, "
            f"{r_std['n_clusters']} clusters, noise {r_std['noise_fraction']:.2f}",
            0.8,
        )
        cmp = await call("compare_stages", f'run_id="{r_std["run_id"]}"', run_id=r_std["run_id"])
        for row in cmp["rows"]:
            stage = "raw" if row["stage"] == "Columns" else "scaled"
            show(
                "resp",
                f"{stage:<7} {row['algorithm']:<8} {row['clusters']:>3} clusters   "
                f"{row['cvi']} = {row['score']:.1f}   ARI {row['ari']:.2f}",
                0.5,
            )
        show("warn", f"note: {cmp['note']}", 0.8)
        rows = {("raw" if r["stage"] == "Columns" else "scaled"): r for r in cmp["rows"]}
        show(
            "caption",
            f"Raw: {rows['raw']['clusters']} clusters, scaled: {rows['scaled']['clusters']}. "
            "CVI scores do not compare across stages; the labels, used only to check, "
            f"do: ARI {rows['raw']['ari']:.2f} → {rows['scaled']['ari']:.2f}.",
            6.5,
        )

        summary = await call(
            "get_cluster_summary", f'run_id="{r_std["run_id"]}"', run_id=r_std["run_id"]
        )
        overall = summary["overall_means"]
        spread = {
            f: (
                max(c["feature_means"][f] for c in summary["clusters"])
                - min(c["feature_means"][f] for c in summary["clusters"])
            )
            / abs(overall[f])
            for f in overall
        }
        top = sorted(spread, key=spread.get, reverse=True)[:3]
        sizes = ", ".join(str(c["size"]) for c in summary["clusters"])
        show("resp", f"{len(summary['clusters'])} clusters of sizes {sizes} (original units)", 0.5)
        for f in top:
            means = " / ".join(f"{c['feature_means'][f]:.2f}" for c in summary["clusters"])
            show("resp", f"{f:<16} {means}   (overall {overall[f]:.2f})", 0.4)
        show("caption", "The agent explains the clusters in the original units.", 4.0)

        ratio = overall["proline"] / overall["hue"]
        show(
            "proposal",
            json.dumps(
                {
                    "proposal": "standard scaling, then ML2DAC with the predicted CVI",
                    "why": [
                        f"feature means differ about {ratio:,.0f}x (hue {overall['hue']:.2f} "
                        f"vs. proline {overall['proline']:.0f})",
                        f"meta-learning: out of distribution, p = {p_raw:.2f}, "
                        "unchanged by scaling, so both stages were run",
                        f"scaled: {rows['scaled']['clusters']} clusters, differing mainly in "
                        f"{', '.join(top)}",
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            1.0,
        )
        show(
            "caption",
            "A proposal the user can check: every argument comes from ML2DAC's diagnostics.",
            6.0,
        )
    return events


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body { margin: 0; background: #f3f4f6; font-family: system-ui, sans-serif; }
#title { position: fixed; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 18px; background: #fff; color: #111827; z-index: 5;
  transition: opacity .5s; }
#title h1 { font-size: 52px; margin: 0; } #title p { font-size: 26px; margin: 0; color: #374151;
  max-width: 1100px; text-align: center; line-height: 1.5; }
#win { position: absolute; left: 60px; right: 60px; top: 40px; bottom: 130px; border-radius: 12px;
  background: #0f172a; box-shadow: 0 10px 30px rgba(0,0,0,.25); overflow: hidden;
  display: flex; flex-direction: column; }
#bar { padding: 10px 16px; background: #1e293b; color: #94a3b8;
  font: 15px ui-monospace, monospace; }
#term { flex: 1; padding: 18px 22px; overflow: hidden; color: #e2e8f0;
  font: 19px/1.5 "DejaVu Sans Mono", ui-monospace, monospace; white-space: pre-wrap; }
.call { color: #67e8f9; margin-top: 10px; } .resp { color: #cbd5e1; padding-left: 28px; }
.warn { color: #fbbf24; padding-left: 28px; }
.proposal { color: #bbf7d0; border: 2px solid #22c55e; border-radius: 8px; padding: 10px 16px;
  margin-top: 14px; }
#caption { position: fixed; left: 50%; bottom: 28px; transform: translateX(-50%);
  max-width: 1300px; padding: 14px 26px; border-radius: 12px; background: rgba(17,24,39,.88);
  color: #fff; font: 500 22px/1.4 system-ui, sans-serif; text-align: center;
  transition: opacity .35s; opacity: 0; }
</style></head><body>
<div id="title"><h1>3 · Agent via MCP</h1><p>__SUB__</p></div>
<div id="win"><div id="bar">ML2DAC MCP server · scripted agent (no LLM) · live responses</div>
<div id="term"></div></div><div id="caption"></div>
<script>
const EVENTS = __EVENTS__; const SLOW = __SLOW__;
const sleep = ms => new Promise(r => setTimeout(r, ms * SLOW));
const term = document.getElementById('term'), cap = document.getElementById('caption');
async function type(el, text, ms) {
  for (const ch of text) { el.textContent += ch; await sleep(ms); } }
window.done = false;
(async () => {
  await sleep(5500); document.getElementById('title').style.opacity = 0; await sleep(700);
  for (const e of EVENTS) {
    if (e.kind === 'caption') { cap.textContent = e.text; cap.style.opacity = 1; }
    else {
      const el = document.createElement('div'); el.className = e.kind; term.appendChild(el);
      if (e.kind === 'call') await type(el, '→ ' + e.text, 22);
      else el.textContent = (e.kind === 'proposal' ? '' : '← ') + e.text;
      while (term.scrollHeight > term.clientHeight && term.children.length > 1)
        term.firstChild.remove();
    }
    await sleep(e.pause * 1000);
  }
  cap.style.opacity = 0; await sleep(800); window.done = true;
})();
</script></body></html>"""

SUBTITLE = (
    "An agent works with ML2DAC through MCP. Here a scripted client calls the same tools an "
    "LLM agent uses; all responses come live from the ML2DAC server."
)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "output")
    parser.add_argument("--slow", type=float, default=1.0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = asyncio.run(collect())
    page_html = (
        PAGE.replace("__EVENTS__", json.dumps(events))
        .replace("__SLOW__", str(args.slow))
        .replace("__SUB__", html.escape(SUBTITLE))
    )
    page_file = args.out / "mcp_clip.html"
    page_file.write_text(page_html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        context = browser.new_context(
            viewport={"width": WIDTH, "height": HEIGHT},
            record_video_dir=str(args.out),
            record_video_size={"width": WIDTH, "height": HEIGHT},
        )
        page = context.new_page()
        start = time.monotonic()
        page.goto(page_file.as_uri())
        trim = time.monotonic() - start
        page.wait_for_function("window.done === true", timeout=300_000)
        video = Path(page.video.path())
        context.close()
        browser.close()
    mp4 = args.out / "ml2dac_mcp_clip.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{trim:.2f}", "-i", str(video),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(mp4),
            ],
            check=True,
        )  # fmt: skip
        video.unlink()
    else:
        mp4 = video
    print(f"MCP clip: {mp4}")
    return mp4


if __name__ == "__main__":
    main()
