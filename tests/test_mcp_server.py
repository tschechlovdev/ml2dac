"""MCP server: service logic, security limits and the protocol round trip."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from ml2dac.mcp.service import GUIDE, MAX_FILE_BYTES, ML2DACService

PLAN = {
    "columns": {
        "x1": {"missing": "median"},
        "segment": {"role": "feature", "missing": "most frequent"},
    },
    "steps": [
        {"kind": "scaling", "method": "standard"},
        {"kind": "outliers", "method": "iqr", "params": {"factor": 1.5}},
    ],
}


@pytest.fixture()
def svc(tmp_path, default_mkr) -> ML2DACService:
    return ML2DACService(data_dir=tmp_path, mkr=default_mkr)


def _csv(path, rows: int = 30) -> None:
    lines = ["a,b,kind,label"] + [f"{i % 7},{i * 0.5},{'uv'[i % 2]},{i % 3}" for i in range(rows)]
    path.write_text("\n".join(lines))


# -- loading and security --------------------------------------------------------------------
def test_load_csv_below_the_data_dir(svc, tmp_path) -> None:
    _csv(tmp_path / "data.csv")
    out = svc.load_dataset(path="data.csv", label_column="label")
    assert out["n_rows"] == 30 and out["n_columns"] == 4
    assert out["ground_truth"] == "column 'label'"
    assert len(out["sample_rows"]) == 3  # only a tiny sample of raw rows
    assert out["default_plan"]["columns"]["label"]["role"] == "label"
    assert out["default_plan"]["steps"] == []
    json.dumps(out)  # JSON-serialisable


@pytest.mark.parametrize("path", ["../outside.csv", "/etc/passwd", "sub/../../outside.csv"])
def test_paths_outside_the_data_dir_are_rejected(svc, tmp_path, path) -> None:
    _csv(tmp_path.parent / "outside.csv")
    with pytest.raises(ValueError, match="outside the allowed directory|Only .csv"):
        svc.load_dataset(path=path)


def test_symlinks_escaping_the_data_dir_are_rejected(svc, tmp_path) -> None:
    outside = tmp_path.parent / "secret.csv"
    _csv(outside)
    os.symlink(outside, tmp_path / "link.csv")
    with pytest.raises(ValueError, match="outside the allowed directory"):
        svc.load_dataset(path="link.csv")


def test_non_csv_missing_and_oversized_files_are_rejected(svc, tmp_path) -> None:
    (tmp_path / "model.pkl").write_bytes(b"\x80\x04")
    with pytest.raises(ValueError, match="Only .csv"):
        svc.load_dataset(path="model.pkl")
    with pytest.raises(ValueError, match="not found"):
        svc.load_dataset(path="missing.csv")
    big = tmp_path / "big.csv"
    with big.open("wb") as f:
        f.truncate(MAX_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="too large"):
        svc.load_dataset(path="big.csv")


def test_data_dir_defaults_to_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ML2DAC_MCP_DATA_DIR", str(tmp_path))
    assert ML2DACService().data_dir == tmp_path.resolve()


def test_invalid_load_arguments(svc) -> None:
    with pytest.raises(ValueError, match="either"):
        svc.load_dataset()
    with pytest.raises(ValueError, match="Unknown generator"):
        svc.load_dataset(generator="spirals")


def test_unknown_ids_are_reported(svc) -> None:
    with pytest.raises(ValueError, match="Unknown dataset id 'nope'"):
        svc.profile_dataset("nope")
    with pytest.raises(ValueError, match="Unknown pipeline id"):
        svc.explain_meta_learning("nope")
    with pytest.raises(ValueError, match="Unknown run id"):
        svc.compare_stages("nope")


def test_store_is_bounded(tmp_path, default_mkr) -> None:
    small = ML2DACService(data_dir=tmp_path, mkr=default_mkr, max_items=2)
    ids = [small.load_dataset(generator="blobs", n_samples=50)["dataset_id"] for _ in range(3)]
    assert list(small.datasets) == ids[1:]
    with pytest.raises(ValueError, match="Unknown dataset id"):
        small.profile_dataset(ids[0])


# -- workflow ------------------------------------------------------------------------------
def test_default_plan_is_no_preprocessing_and_missing_values_need_a_strategy(svc) -> None:
    messy = svc.load_dataset(generator="blobs", messy=True)
    assert "injected_problems" in messy
    with pytest.raises(ValueError, match="Missing values in feature column"):
        svc.preprocess(messy["dataset_id"])
    clean = svc.load_dataset(generator="blobs", n_samples=100)
    out = svc.preprocess(clean["dataset_id"])
    assert [s["name"] for s in out["stages"]] == ["Columns"] and out["rows_removed_total"] == 0


def test_plan_validation(svc) -> None:
    ds = svc.load_dataset(generator="blobs", messy=True)["dataset_id"]
    with pytest.raises(ValueError, match="not in the data"):
        svc.preprocess(ds, {"columns": {"nope": {"role": "ignore"}}})
    with pytest.raises(ValueError, match="Unknown plan keys"):
        svc.preprocess(ds, {"scaling": "standard"})
    with pytest.raises(ValueError, match="Unknown column settings"):
        svc.preprocess(ds, {"columns": {"x1": {"impute": "median"}}})
    with pytest.raises(ValueError):
        svc.preprocess(
            ds, {"columns": {"x1": {"missing": "median"}}, "steps": [{"kind": "x", "method": "y"}]}
        )


def test_end_to_end_workflow_on_messy_blobs(svc) -> None:
    ds = svc.load_dataset(generator="blobs", messy=True, n_samples=200)["dataset_id"]
    pipe = svc.preprocess(ds, PLAN)
    assert [s["name"].split(" · ")[0] for s in pipe["stages"]] == ["Columns", "Scaling", "Outliers"]
    assert pipe["rows_removed_total"] > 0
    assert any(s["rows_removed"] for s in pipe["steps"])

    first = svc.explain_meta_learning(pipe["pipeline_id"], 0)
    last = svc.explain_meta_learning(pipe["pipeline_id"], "outliers")
    assert first["out_of_distribution"]
    # outlier removal moves the data towards the meta-knowledge (one-hot columns keep it
    # outside: the MKR only contains numeric datasets)
    distance = [e["nearest_meta_datasets"][0]["distance"] for e in (first, last)]
    assert distance[1] < distance[0]
    assert abs(sum(last["cvi_probabilities"].values()) - 1) < 1e-6

    run = svc.run_ml2dac(pipe["pipeline_id"], n_trials=8, seed=0)
    assert run["stage"].startswith("Outliers")
    assert 0 <= run["noise_fraction"] <= 1 and run["ari"] is not None
    assert 1 <= len(run["top_configs"]) <= 3 and run["top_configs"][0]["rank"] == 1

    cmp = svc.compare_stages(run["run_id"], "apply", k=2)
    assert len(cmp["rows"]) == 3 * 2 and all(r["ari"] is not None for r in cmp["rows"])
    with pytest.raises(ValueError, match="Unknown mode"):
        svc.compare_stages(run["run_id"], "both")

    summary = svc.get_cluster_summary(run["run_id"])
    sizes = sum(c["size"] for c in summary["clusters"])
    assert sizes == pipe["stages"][-1]["n_rows"]
    assert set(summary["clusters"][0]["feature_means"]) == {"x1", "x2"}
    assert "segment" in summary["clusters"][0]["top_categories"]
    # means are in original units (x2 is multiplied by 1000 in the messy data)
    assert abs(summary["overall_means"]["x2"]) > 100
    json.dumps([pipe, first, run, cmp, summary])


def test_outlier_removal_brings_numeric_messy_data_into_the_meta_knowledge(svc) -> None:
    ds = svc.load_dataset(generator="blobs", messy=True, n_samples=200)["dataset_id"]
    plan = {"columns": {"x1": {"missing": "median"}}, "steps": PLAN["steps"]}
    pid = svc.preprocess(ds, plan)["pipeline_id"]
    assert svc.explain_meta_learning(pid, 0)["out_of_distribution"]
    assert not svc.explain_meta_learning(pid)["out_of_distribution"]


def test_stage_selection(svc) -> None:
    ds = svc.load_dataset(generator="blobs", messy=True, n_samples=150)["dataset_id"]
    pid = svc.preprocess(ds, PLAN)["pipeline_id"]
    assert svc.explain_meta_learning(pid, "-1")["stage"].startswith("Outliers")
    assert svc.explain_meta_learning(pid, "scaling")["stage"].startswith("Scaling")
    with pytest.raises(ValueError, match="out of range"):
        svc.explain_meta_learning(pid, 7)
    with pytest.raises(ValueError, match="Unknown stage"):
        svc.explain_meta_learning(pid, "clustering")


# -- MCP protocol ----------------------------------------------------------------------------
def test_mcp_round_trip(svc) -> None:
    pytest.importorskip("mcp")
    from mcp.client.client import Client

    from ml2dac.mcp.server import create_server

    async def session() -> None:
        async with Client(create_server(svc)) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            assert tools == {
                "load_dataset",
                "profile_dataset",
                "preprocess",
                "explain_meta_learning",
                "run_ml2dac",
                "compare_stages",
                "get_cluster_summary",
            }
            loaded = await client.call_tool(
                "load_dataset", {"generator": "blobs", "messy": True, "n_samples": 120}
            )
            assert not loaded.is_error
            ds = loaded.structured_content["dataset_id"]
            pipe = await client.call_tool("preprocess", {"dataset_id": ds, "plan": PLAN})
            assert not pipe.is_error
            run = await client.call_tool(
                "run_ml2dac", {"pipeline_id": pipe.structured_content["pipeline_id"], "n_trials": 5}
            )
            assert not run.is_error and run.structured_content["n_clusters"] >= 1

            denied = await client.call_tool("load_dataset", {"path": "../x.csv"})
            assert denied.is_error and "outside the allowed directory" in denied.content[0].text
            unknown = await client.call_tool("get_cluster_summary", {"run_id": "run-0"})
            assert unknown.is_error and "Unknown run id" in unknown.content[0].text

            guide = await client.read_resource("ml2dac://guide")
            assert "Pitfalls" in guide.contents[0].text
            prompts = {p.name for p in (await client.list_prompts()).prompts}
            assert prompts == {"analyse_dataset"}

    asyncio.run(session())
    assert "CVI scores are only comparable within a stage" in GUIDE


# -- examples and walkthrough ----------------------------------------------------------------
def test_example_datasets_have_ground_truth(svc) -> None:
    loaded = svc.load_dataset(example="wine")
    assert loaded["n_rows"] == 178 and loaded["n_columns"] == 13
    assert loaded["ground_truth"].startswith("known labels")
    assert "UCI" in loaded["description"]
    with pytest.raises(ValueError, match="Unknown example"):
        svc.load_dataset(example="titanic")
    with pytest.raises(ValueError, match="either"):
        svc.load_dataset(example="wine", generator="blobs")


def test_walkthrough_runs_through_mcp(svc) -> None:
    """Shortened version of examples/mcp_walkthrough.py (few trials, numbers not asserted)."""
    pytest.importorskip("mcp")
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "mcp_walkthrough.py"
    spec = importlib.util.spec_from_file_location("mcp_walkthrough", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lines: list[str] = []
    results = asyncio.run(module.walkthrough(n_trials=10, out=lines.append, service=svc))
    assert set(results["A"]) == {"raw", "standard"}
    assert results["B"]["raw_predicted"] == results["B"]["standard_predicted"]  # scaling-blind
    assert all(-1 <= v <= 1 for v in results["A"].values())
    assert any(line.startswith("-> explain_meta_learning") for line in lines)
    assert results["settings"]["n_trials"] == 10
