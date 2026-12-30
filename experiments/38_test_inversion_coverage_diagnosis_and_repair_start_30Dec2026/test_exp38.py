"""Deterministic pytest suite for Experiment 38 (including negative-mutation traps)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def test_prereg_rigor12_sections_and_webb_moments():
    prereg = (HERE / "PREREG.md").read_text()
    for required in (
        "BEFORE any Experiment 38 simulation",
        "Holm–Bonferroni",
        "Ready-to-Paste Anonymous OSF / AsPredicted Pre-Registration Draft",
        "Accurate ICML 2027 Submission-Form Answer",
        "H38-1",
        "H38-2",
        "H38-3",
    ):
        assert required in prereg, f"Missing {required!r} in PREREG.md"

    webb = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
    assert abs(float(np.mean(webb))) < 1e-15
    assert abs(float(np.mean(webb ** 2)) - 1.0) < 1e-15


def test_kkt_fast_path_and_early_stop_decision_parity():
    import sys
    sys.path.insert(0, str(HERE))
    import run_exp38 as m

    N = np.array([0.1, 0.1, 0.1, 0.3, 0.3, 0.3, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0]) * 1e6
    D = np.array([1.2, 2.4, 3.6, 3.6, 7.2, 10.8, 12.0, 24.0, 36.0, 36.0, 72.0, 108.0]) * 1e6
    cl = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    Nr = N / np.min(N)
    mu = 1.8 + 3.0 * (Nr ** (-0.25)) + 0.4 * ((D / 1e9) ** (-0.38))
    max_diff = m.verify_kkt_parity_against_exp32(N, D, mu)
    assert max_diff < 1e-12

    sc = m.SurfaceCache(N, D, delta=0.67)
    uniq = np.unique(cl)
    masks = [cl == g for g in uniq]
    rng = np.random.default_rng(123)
    for trial in range(8):
        y = mu + (0.0 if trial < 4 else 0.4 * (Nr ** (-0.92))) + rng.normal(0.0, 0.02, size=len(N))
        f0 = m.fit_joint_constrained_fast(sc, y, delta0=0.20, E_min=1.0, fast=True)
        ff = m.fit_joint_free_fast(sc, y, E_min=1.0, warm=(f0["alpha"], f0["gamma"]), fast=True)
        t_obs = float(len(y) * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < 0.20 else 0.0
        res0 = (y - f0["yhat"]) * math.sqrt(4.0 / 1.0)
        full = m._bootstrap_from_fits(sc, uniq, masks, f0["yhat"], t_obs, res0, m.WEBB_6, 0.20, 49, 700 + trial, 1.0, early_stop_decision=False)
        fast = m._bootstrap_from_fits(sc, uniq, masks, f0["yhat"], t_obs, res0, m.WEBB_6, 0.20, 49, 700 + trial, 1.0, early_stop_decision=True)
        assert full["reject_h0"] == fast["reject_h0"]


def test_summary_and_306_real_grid_completeness():
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["n_rep"] == 200
    assert summary["bootstrap_draws_sim"] == 199
    assert summary["bootstrap_draws_real"] == 250
    assert set(summary["coverage_cells"]) == {
        "dgp_porian_d0_0.05",
        "dgp35_d0_0.05",
        "dgp35_d0_0.20",
        "dgp35_d0_0.44",
    }
    for cell in summary["coverage_cells"].values():
        for arm in ("arm0", "arm1", "arm2", "arm3"):
            c = cell[arm]
            assert c["n_rep"] == 200
            assert abs(c["rate"] + c["coverage_95"] - 1.0) < 1e-12
            assert c["pass_le_0085"] == (c["rejections"] <= 17)

    m = summary["h38_3_paired_mcnemar_400"]
    assert m["n_independent_surfaces"] == 400
    assert m["both_reject"] + m["only_arm0_rejects"] + m["only_arm3_rejects"] + m["neither_rejects"] == 400
    assert m["arm0_total_false_rej"] == m["both_reject"] + m["only_arm0_rejects"]
    assert m["arm3_total_false_rej"] == m["both_reject"] + m["only_arm3_rejects"]

    rows = [json.loads(line) for line in (OUT / "real_margins_306.jsonl").read_text().splitlines()]
    assert len(rows) == 6 * 51 == 306
    for sname, srec in summary["real_surfaces_restricted_webb_wc"].items():
        sr = sorted([r for r in rows if r["surface"] == sname], key=lambda r: r["grid_index"])
        assert len(sr) == 51
        assert [r["grid_index"] for r in sr] == list(range(51))
        for r in sr:
            assert 1.0 / 251.0 - 1e-12 <= r["p_val"] <= 1.0
            assert r["reject_h0"] == (r["p_val"] < 0.05)
        accepted = [r["margin"] for r in sr if not r["reject_h0"]]
        rejected = [r["margin"] for r in sr if r["reject_h0"]]
        assert srec["largest_nonrejected"] == (max(accepted) if accepted else None)
        assert srec["first_rejected"] == (min(rejected) if rejected else None)
        if srec["monotone_decisions"] and rejected:
            assert srec["binary_bound_cal"] == min(rejected)
