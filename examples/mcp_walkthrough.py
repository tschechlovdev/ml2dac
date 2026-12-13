"""Walkthrough: an agent analyses two real-world datasets with ML2DAC through MCP.

The script plays the role of the agent (no LLM): it opens an MCP client session against the
ML2DAC server and calls the same tools an agent would, printing a readable transcript.

* Scenario A (wine): no preprocessing vs. standard scaling.
* Scenario B (breast_cancer / WDBC): what meta-learning predicts per preprocessing stage, and
  how the predicted CVI compares with a manually chosen alternative.

Run with ``python examples/mcp_walkthrough.py`` (requires ``pip install -e ".[mcp]"``).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from mcp.client.client import Client

from ml2dac.mcp.server import create_server
from ml2dac.mcp.service import ML2DACService

#: Settings used for every run (fixed, not tuned per scenario).
RUN = {"n_trials": 30, "n_warmstarts": 5, "max_clusters": 12, "seed": 0}
STANDARD = {"steps": [{"kind": "scaling", "method": "standard"}]}
STANDARD_IFOREST = {
    "steps": [
        {"kind": "scaling", "method": "standard"},
        {"kind": "outliers", "method": "isolation forest", "params": {"contamination": 0.05}},
    ]
}
ALTERNATIVE_CVI = "davies_bouldin"


def _fmt(value: Any) -> str:
    return json.dumps(value, separators=(", ", ": "), default=str)


async def walkthrough(
    n_trials: int = RUN["n_trials"],
    out: Callable[[str], None] = print,
    service: ML2DACService | None = None,
) -> dict[str, Any]:
    """Run both scenarios through an MCP client session; returns the key numbers."""
    settings = {**RUN, "n_trials": n_trials}
    results: dict[str, Any] = {"A": {}, "B": {}}

    async with Client(create_server(service or ML2DACService())) as client:

        async def call(tool: str, **args: Any) -> dict[str, Any]:
            shown = {k: v for k, v in args.items() if k not in RUN}
            out(f"-> {tool}({_fmt(shown)})")
            res = await client.call_tool(tool, args)
            if res.is_error:
                raise RuntimeError(f"{tool} failed: {res.content[0].text}")
            return res.structured_content

        async def run(pipeline_id: str, cvi: str = "auto") -> dict[str, Any]:
            r = await call("run_ml2dac", pipeline_id=pipeline_id, cvi=cvi, **settings)
            out(
                f"   CVI {r['cvi']} ({'predicted' if r['cvi_predicted'] else 'manual'}), "
                f"{r['best_config']['algorithm']}, {r['n_clusters']} clusters, "
                f"noise {r['noise_fraction']:.2f}, ARI {r['ari']:.2f}"
            )
            return r

        async def explain(pipeline_id: str, stage: int | str) -> dict[str, Any]:
            e = await call("explain_meta_learning", pipeline_id=pipeline_id, stage=stage)
            nearest = e["nearest_meta_datasets"][0]
            out(
                f"   stage '{e['stage']}': predicted CVI {e['predicted_cvi']} "
                f"(p={e['cvi_probabilities'][e['predicted_cvi']]:.2f}), nearest meta-dataset "
                f"{nearest['name']} at {nearest['distance']:.1f} "
                f"(reference {e['reference_distance']:.1f}"
                f"{', OUT OF DISTRIBUTION' if e['out_of_distribution'] else ''})"
            )
            return e

        # -- scenario A ------------------------------------------------------------------------
        out("## Scenario A: wine, no preprocessing vs. standard scaling")
        ds = (await call("load_dataset", example="wine"))["dataset_id"]
        raw = (await call("preprocess", dataset_id=ds))["pipeline_id"]
        results["A"]["raw"] = (await run(raw))["ari"]
        std = (await call("preprocess", dataset_id=ds, plan=STANDARD))["pipeline_id"]
        results["A"]["standard"] = (await run(std))["ari"]
        out(f"   => ARI {results['A']['raw']:.2f} -> {results['A']['standard']:.2f}")

        # -- scenario B ------------------------------------------------------------------------
        out("")
        out("## Scenario B: breast_cancer (WDBC), meta-learning per preprocessing stage")
        ds = (await call("load_dataset", example="breast_cancer"))["dataset_id"]
        b = results["B"]
        raw = (await call("preprocess", dataset_id=ds))["pipeline_id"]
        b["raw_predicted"] = (await explain(raw, 0))["predicted_cvi"]
        b["raw_ari"] = (await run(raw))["ari"]

        std = (await call("preprocess", dataset_id=ds, plan=STANDARD))["pipeline_id"]
        b["standard_predicted"] = (await explain(std, "scaling"))["predicted_cvi"]
        b["standard_ari"] = (await run(std))["ari"]
        b["standard_alternative_ari"] = (await run(std, cvi=ALTERNATIVE_CVI))["ari"]

        both = (await call("preprocess", dataset_id=ds, plan=STANDARD_IFOREST))["pipeline_id"]
        b["iforest_predicted"] = (await explain(both, "outliers"))["predicted_cvi"]
        b["iforest_ari"] = (await run(both))["ari"]

        unchanged = b["raw_predicted"] == b["standard_predicted"]
        out(
            f"   => scaling {'does not change' if unchanged else 'changes'} the predicted CVI "
            f"({b['raw_predicted']} -> {b['standard_predicted']}); with scaling the predicted "
            f"CVI reaches ARI {b['standard_ari']:.2f}, {ALTERNATIVE_CVI} "
            f"{b['standard_alternative_ari']:.2f}; outlier removal predicts "
            f"{b['iforest_predicted']} (ARI {b['iforest_ari']:.2f})"
        )
    results["settings"] = settings
    return results


def main() -> None:
    asyncio.run(walkthrough())


if __name__ == "__main__":
    main()
