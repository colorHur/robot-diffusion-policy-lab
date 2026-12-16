"""Lightweight checks requiring just numpy and pytest."""
import json

import numpy as np
import pytest

from lift.results import EVIDENCE, METHODS, scores, tables, timings


def test_archived_protocol():
    rows = dict(tables(json.loads((EVIDENCE / "task-counts.json").read_text())))
    assert len(rows) == 30
    np.testing.assert_allclose(rows["visual"][:2], [293/300, 889/900])
    np.testing.assert_allclose(rows["low_dim"][:2], [269/300, 870/900])
    for name, file in (("visual", EVIDENCE / "summary.json"),
                       ("low_dim", EVIDENCE.parents[1] / "franka-sim/evidence/summary.json")):
        source = json.loads(file.read_text())["paired_comparison"]
        np.testing.assert_allclose(rows[name][3:], source["task_cluster_percentile_95_interval"])
    np.testing.assert_allclose(rows["augmentation/diffusion_policy/occlusion-24"],
                               [6/150, 96/150, .60, 73/150, 107/150])
    assert rows["augmentation/diffusion_policy/clean"][3] < -.05
    assert rows["stress/diffusion_policy/occlusion-24"][1] == pytest.approx(7/150)


@pytest.mark.parametrize("bad", [2, -1, 0.4, True, None])
def test_counts_are_bounded_integers(bad):
    with pytest.raises(ValueError):
        scores({"bc": [[bad]*3], "diffusion_policy": [[2]*3]}, METHODS, 1, repeats=3)


def test_latency_archive():
    summary = timings()
    assert np.all(summary["optimized"] < summary["upstream"])
    np.testing.assert_allclose(summary["optimized"], [43.93, 45.14], atol=.005)


def test_clean_and_occluded_flips_do_not_cancel_silently():
    from lift.results import paired_flips
    dp = json.loads((EVIDENCE / "task-counts.json").read_text())["augmentation"]["diffusion_policy"]
    assert paired_flips(dp, "occlusion-24") == (91, 1)
    assert paired_flips(dp, "clean") == (0, 11)
