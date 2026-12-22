import pytest

from ml2dac.experiments import demo_paper


@pytest.fixture(scope="module")
def results():
    return demo_paper.run_all(seeds=[0])


@pytest.mark.slow
def test_run_all_covers_every_scenario(results):
    assert results["settings"]["seeds"] == [0]
    assert {"raw", "standard", "best_other_cvi_raw"} <= set(results["s1_wine"])
    s2 = results["s2_zoo"]
    probabilities = [p for _, p in s2["ranking"]]
    assert probabilities == sorted(probabilities, reverse=True)
    clusterings = s2["runs"][0]["clusterings"]
    assert clusterings[0]["cvi"] == s2["ranking"][0][0]  # the main run uses the top CVI
    assert len(clusterings) == 3
    assert all(c["ari"] is not None for c in clusterings)


@pytest.mark.slow
def test_scaling_does_not_change_meta_learning(results):
    raw, scaled, outliers_removed = results["meta_per_stage_wine"]
    assert raw["cvi_probabilities"] == scaled["cvi_probabilities"]
    # The meta-features are computed on internally standardized data, so standard scaling
    # changes them only by numerical detail (the paper says "practically unchanged").
    assert raw["nearest_distance"] == pytest.approx(scaled["nearest_distance"], rel=1e-2)
    assert outliers_removed["n_rows"] < scaled["n_rows"]


@pytest.mark.slow
def test_report_and_figures(results, tmp_path):
    claims = dict(demo_paper.claims(results))
    assert "S1 raw: mean ARI" in claims and "S2 predicted CVI (probability)" in claims
    assert "| S1 standard: mean ARI |" in demo_paper.markdown(results)
    pytest.importorskip("matplotlib")
    demo_paper.figure_cvi_alternatives(results, tmp_path / "fig2.pdf")
    demo_paper.figure_meta_per_stage(results, tmp_path / "fig3.pdf")
    assert (tmp_path / "fig2.pdf").stat().st_size > 1000
    assert (tmp_path / "fig3.pdf").stat().st_size > 1000
