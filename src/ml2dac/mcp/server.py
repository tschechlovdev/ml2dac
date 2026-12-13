"""MCP server exposing ML2DAC to agents (stdio transport).

Start with ``ml2dac-mcp``. Files are only read below ``ML2DAC_MCP_DATA_DIR`` (default: the
working directory). See :data:`ml2dac.mcp.service.GUIDE` for the recommended workflow.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ml2dac.mcp.service import GUIDE, ML2DACService
from ml2dac.meta_learning import NoValidClusteringError

INSTRUCTIONS = (
    "AutoML for clustering without labels. Workflow: load_dataset -> preprocess (explicit plan, "
    "default is no preprocessing) -> explain_meta_learning per stage -> run_ml2dac -> "
    "compare_stages -> get_cluster_summary. CVI scores are only comparable within a stage. "
    "Read the resource ml2dac://guide for details and pitfalls."
)


def _call(fn: Callable[..., dict[str, Any]], *args: Any) -> dict[str, Any]:
    """Run a service call; expected problems (bad input, unknown ids, no valid clustering)
    reach the agent as readable tool errors, anything else stays a generic server error."""
    try:
        return fn(*args)
    except (ValueError, NoValidClusteringError) as exc:
        raise ToolError(str(exc)) from exc


def create_server(service: ML2DACService | None = None) -> MCPServer:
    """Build the MCP server around a :class:`ML2DACService` (one per process/session)."""
    svc = service or ML2DACService()
    server = MCPServer("ml2dac", instructions=INSTRUCTIONS)

    @server.tool()
    def load_dataset(
        path: str | None = None,
        generator: str | None = None,
        n_samples: int = 300,
        n_features: int = 2,
        n_clusters: int = 3,
        noise: float = 1.0,
        seed: int = 0,
        messy: bool = False,
        label_column: str | None = None,
        example: str | None = None,
    ) -> dict[str, Any]:
        """Load exactly one of: a CSV file (path relative to the allowed data directory), a
        synthetic dataset (generator: blobs, anisotropic, varied_variance, moons, circles,
        classification; messy=True injects missing values, outliers, mixed units and
        categorical/ID columns) or a built-in real-world example (example: iris, wine,
        breast_cancer; class labels serve as ground truth). label_column marks a ground-truth
        column of a CSV (used only for ARI). Returns a dataset_id, the column profile and the
        default (empty) plan."""
        return _call(
            svc.load_dataset,
            path,
            generator,
            n_samples,
            n_features,
            n_clusters,
            noise,
            seed,
            messy,
            label_column,
            example,
        )

    @server.tool()
    def profile_dataset(dataset_id: str) -> dict[str, Any]:
        """Column profile of a loaded dataset: kind, missing values, distinct values, a tiny
        sample of rows and the default plan."""
        return _call(svc.profile_dataset, dataset_id)

    @server.tool()
    def preprocess(dataset_id: str, plan: dict[str, Any] | None = None) -> dict[str, Any]:
        """Apply an explicit preprocessing plan and return a pipeline_id plus a report per step.

        plan = {"columns": {"<name>": {"role": "feature|ignore|label",
                                       "missing": "none|median|mean|most frequent|drop rows",
                                       "encoding": "one-hot|ordinal"}},
                "steps": [{"kind": "outliers", "method": "iqr|z-score|isolation forest|lof",
                           "params": {...}},
                          {"kind": "scaling", "method": "standard|min-max|robust",
                           "params": {...}}]}
        Only columns you want to change need to be listed. Steps run in the given order, at
        most one per kind. Default (no plan): no preprocessing at all."""
        return _call(svc.preprocess, dataset_id, plan)

    @server.tool()
    def explain_meta_learning(pipeline_id: str, stage: int | str | None = None) -> dict[str, Any]:
        """What meta-learning concludes for one stage (index, name or kind; default: last):
        predicted CVI with probabilities, nearest meta-datasets with distances and whether the
        data is out of distribution (then CVI prediction and warmstarts are unreliable)."""
        return _call(svc.explain_meta_learning, pipeline_id, stage)

    @server.tool()
    def run_ml2dac(
        pipeline_id: str,
        n_trials: int = 30,
        n_warmstarts: int = 5,
        cvi: str = "auto",
        algorithms: list[str] | None = None,
        max_clusters: int = 12,
        seed: int = 0,
        optimizer: str = "optuna",
    ) -> dict[str, Any]:
        """Run ML2DAC on the final stage of a pipeline. Returns a run_id, the best
        configuration, CVI and score, number of clusters, noise fraction, ARI (if ground truth
        is known), the top-3 distinct configurations and the runtime."""
        return _call(
            svc.run_ml2dac,
            pipeline_id,
            n_trials,
            n_warmstarts,
            cvi,
            algorithms,
            max_clusters,
            seed,
            optimizer,
        )

    @server.tool()
    def compare_stages(run_id: str, mode: str = "rerun", k: int = 1) -> dict[str, Any]:
        """Clustering results after every preprocessing stage. mode="apply" applies the run's
        top-k configurations to every stage; mode="rerun" runs ML2DAC again per stage. CVI
        scores are only comparable within a stage, ARI across stages."""
        return _call(svc.compare_stages, run_id, mode, k)

    @server.tool()
    def get_cluster_summary(run_id: str) -> dict[str, Any]:
        """Cluster sizes and per-cluster means of the numeric input features in their original
        units (plus the most frequent categories), to describe and name the clusters."""
        return _call(svc.get_cluster_summary, run_id)

    @server.resource("ml2dac://guide", name="guide", mime_type="text/markdown")
    def guide() -> str:
        """Recommended workflow and pitfalls when analysing data with ML2DAC."""
        return GUIDE

    @server.prompt()
    def analyse_dataset(path: str, label_column: str | None = None) -> str:
        """Analyse a CSV dataset with ML2DAC and suggest preprocessing improvements."""
        label = f" The ground-truth column is '{label_column}'." if label_column else ""
        return (
            f"Analyse the dataset '{path}' with the ml2dac tools.{label} Follow this guide:\n\n"
            f"{GUIDE}\nFinally summarise the clusters and recommend a preprocessing plan, "
            "explaining the evidence (meta-learning per stage, CVI, ARI if available)."
        )

    return server


def main() -> None:
    create_server().run("stdio")


if __name__ == "__main__":
    main()
