"""Deterministic pytest suite for Experiment 38 (with ledger recomputation and negative-mutation traps)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_exp38 as m  # noqa: E402


EXPECTED_SURFACES = {
    "porian_owt2_ts_c0",
    "porian_rw_ts_c0",
    "chinchilla_clean_234_c0",
    "openlm_3corpora_c0",
    "striped_hyena_26_rep",
    "exp35_joint_means_c0",
}


def validate_summary_and_ledgers(summary: dict, res35: list[dict], resp: list[dict], real_rows: list[dict]) -> None:
    assert summary["prereg_commit"] == m.FROZEN_PREREG_COMMIT == "78efc4b"
    assert summary["prereg_sha256"] == m.FROZEN_PREREG_SHA256
    assert summary["n_rep"] == 200
    assert len(res35) == 200 and {int(r["rep"]) for r in res35} == set(range(200))
    assert len(resp) == 200 and {int(r["rep"]) for r in resp} == set(range(200))

    # No censored p-values masquerading as exact 0.055
    for r in res35:
        for sk in ("005", "020", "044"):
            for ak in ("arm0", "arm1", "arm2", "arm3"):
                if r[sk][ak]["early_stopped_nonrej"]:
                    assert r[sk][ak]["p_val"] is None
                    assert r[sk][ak]["p_val_lower_bound"] >= 0.05
                    assert r[sk][ak]["reject_h0"] is False

    # Recompute H38-1, H38-2, H38-3 and Holm values directly from ledgers
    assert set(summary["coverage_cells"]) == {"dgp_porian_d0_0.05", "dgp35_d0_0.05", "dgp35_d0_0.20", "dgp35_d0_0.44"}
    for pcell in summary["power_cells"].values():
        for ak in ("arm0", "arm1", "arm2", "arm3"):
            assert "coverage_95" not in pcell[ak] and "pass_le_0085" not in pcell[ak]

    g2 = summary["h38_2_calibration_gate"]
    assert "all4_cells_le_0085" in g2 and "power_d0_015_rate" in g2 and "pass_gate" in g2
    all4 = all(summary["coverage_cells"][cn]["arm3"]["rejections"] <= 17 for cn in summary["coverage_cells"])
    assert g2["all4_cells_le_0085"] == all4
    pow15 = sum(bool(r["pow015"]["arm3"]["reject_h0"]) for r in resp) / 200.0
    assert math.isclose(g2["power_d0_015_rate"], pow15, abs_tol=1e-12)
    assert g2["pass_gate"] == bool(all4 and g2["all4_holm_nonrejecting"] and pow15 >= 0.80)

    diffs = (
        [r["020"]["rms_free_wmin"] - r["020"]["rms_res0_wmin"] for r in res35 if r["020"]["active_slow"]]
        + [r["cov005"]["rms_free_wmin"] - r["cov005"]["rms_res0_wmin"] for r in resp if r["cov005"]["active_slow"]]
    )
    _, p1_raw = wilcoxon(np.array(diffs), alternative="two-sided")
    assert math.isclose(summary["h38_1_leverage_shrinkage"]["p_raw"], float(p1_raw), rel_tol=1e-9)

    pairs = (
        [(bool(r["cov005"]["arm0"]["reject_h0"]), bool(r["cov005"]["arm3"]["reject_h0"])) for r in resp]
        + [(bool(r["020"]["arm0"]["reject_h0"]), bool(r["020"]["arm3"]["reject_h0"])) for r in res35]
    )
    b0 = sum(1 for a0, a3 in pairs if a0 and not a3)
    c3 = sum(1 for a0, a3 in pairs if (not a0) and a3)
    p3_raw = m.mcnemar_exact_two_sided(b0, c3)
    assert summary["h38_3_paired_mcnemar_400"]["only_arm0_rejects"] == b0
    assert summary["h38_3_paired_mcnemar_400"]["only_arm3_rejects"] == c3
    assert math.isclose(summary["h38_3_paired_mcnemar_400"]["p_mcnemar_raw"], p3_raw, rel_tol=1e-9)

    holm_re = m.holm_adjust({"H38_1": float(p1_raw), "H38_2": g2["p_power_gt_050_raw"], "H38_3": p3_raw})
    for hk, hv in holm_re.items():
        assert math.isclose(summary["holm_m3_adjusted_p"][hk], hv, rel_tol=1e-9)

    # Non-vacuous check of all 6 required real surfaces
    assert set(summary["real_surfaces_restricted_webb_wc"]) == EXPECTED_SURFACES
    assert len(real_rows) == 6 * 51 == 306
    for sname in EXPECTED_SURFACES:
        srec = summary["real_surfaces_restricted_webb_wc"][sname]
        sr = sorted([r for r in real_rows if r["surface"] == sname], key=lambda r: r["grid_index"])
        assert len(sr) == 51 and [r["grid_index"] for r in sr] == list(range(51))
        for r in sr:
            assert r["p_val"] is not None and (1.0 / 251.0 - 1e-12 <= r["p_val"] <= 1.0)
            assert r["reject_h0"] == (r["p_val"] < 0.05)


def test_prereg_rigor12_sections_and_actual_webb6_constant():
    prereg_bytes = (HERE / "PREREG.md").read_bytes()
    assert hashlib.sha256(prereg_bytes).hexdigest() == m.FROZEN_PREREG_SHA256
    prereg = prereg_bytes.decode("utf-8")
    for required in (
        "BEFORE any Experiment 38 simulation",
        "Holm–Bonferroni",
        "Ready-to-Paste Anonymous OSF / AsPredicted Pre-Registration Draft",
        "Accurate ICML 2027 Submission-Form Answer",
        "H38-1",
        "H38-2",
        "H38-3",
    ):
        assert required in prereg
    assert len(m.WEBB_6) == 6
    assert abs(float(np.mean(m.WEBB_6))) < 1e-15
    assert abs(float(np.mean(m.WEBB_6 ** 2)) - 1.0) < 1e-15


def test_kkt_fast_path_and_early_stop_decision_parity():
    N = np.array([0.1, 0.1, 0.1, 0.3, 0.3, 0.3, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0]) * 1e6
    D = np.array([1.2, 2.4, 3.6, 3.6, 7.2, 10.8, 12.0, 24.0, 36.0, 36.0, 72.0, 108.0]) * 1e6
    cl = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    Nr = N / np.min(N)
    mu = 1.8 + 3.0 * (Nr ** (-0.25)) + 0.4 * ((D / 1e9) ** (-0.38))
    assert m.verify_kkt_parity_against_exp32(N, D, mu) < 1e-12

    sc = m.SurfaceCache(N, D, delta=0.67)
    uniq = np.unique(cl)
    masks = [cl == g for g in uniq]
    rng = np.random.default_rng(123)
    for trial in range(8):
        y = mu + (0.0 if trial < 4 else 0.4 * (Nr ** (-0.92))) + rng.normal(0.0, 0.02, size=len(N))
        E_min = 1.0
        f0 = m.fit_joint_constrained_fast(sc, y, delta0=0.20, E_min=E_min, fast=True)
        ff = m.fit_joint_free_fast(sc, y, E_min=E_min, warm=(f0["alpha"], f0["gamma"]), fast=True)
        t_obs = float(len(y) * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < 0.20 else 0.0
        res0 = (y - f0["yhat"]) * math.sqrt(4.0 / 1.0)
        full = m._bootstrap_from_fits(sc, uniq, masks, f0["yhat"], t_obs, res0, m.WEBB_6, 0.20, 49, 700 + trial, E_min, early_stop_decision=False)
        fast = m._bootstrap_from_fits(sc, uniq, masks, f0["yhat"], t_obs, res0, m.WEBB_6, 0.20, 49, 700 + trial, E_min, early_stop_decision=True)
        assert full["reject_h0"] == fast["reject_h0"]
        if fast["early_stopped_nonrej"]:
            assert fast["p_val"] is None and fast["p_val_lower_bound"] >= 0.05


def test_summary_306_completeness_and_negative_mutations():
    summary = json.loads((OUT / "summary.json").read_text())
    res35 = [json.loads(line) for line in (OUT / "dgp35_reps.jsonl").read_text().splitlines()]
    resp = [json.loads(line) for line in (OUT / "porian_reps.jsonl").read_text().splitlines()]
    real_rows = [json.loads(line) for line in (OUT / "real_margins_306.jsonl").read_text().splitlines()]
    validate_summary_and_ledgers(summary, res35, resp, real_rows)

    # Negative-mutation traps (must fail loud!)
    m1 = copy.deepcopy(summary)
    m1["real_surfaces_restricted_webb_wc"] = {}
    m2 = copy.deepcopy(summary)
    m2["h38_2_calibration_gate"] = {}
    for bad in (m1, m2):
        try:
            validate_summary_and_ledgers(bad, res35, resp, real_rows)
        except (AssertionError, KeyError):
            pass
        else:
            raise AssertionError("Verifier failed to catch emptied summary block!")
