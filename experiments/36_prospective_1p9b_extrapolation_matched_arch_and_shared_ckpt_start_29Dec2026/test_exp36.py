"""Deterministic pytest verification suite for Experiment 36."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "out"


def test_prereg_and_icml_rigor12_sections_present() -> None:
    txt = (HERE / "PREREG.md").read_text()
    assert "AsPredicted / OSF Pre-Registration Draft" in txt
    assert "ICML 2027 Submission Form Answer" in txt
    assert "Holm--Bonferroni" in txt


def test_summary_and_device_uniformity() -> None:
    s = json.loads((OUT / "summary.json").read_text())
    assert s["prereg_commit"] == "18b935f"
    assert len(s["devices"]) == 1, f"Cross-device mixing detected: {s['devices']}"

    # Pillar 36A checks
    p36a = s["pillar_36A"]
    assert p36a["n_rep"] == 200
    assert 0.0 <= p36a["dgp35"]["null_lrt_cl_rej"]["rate"] <= 1.0
    assert 0.0 <= p36a["dgp_porian_rw_hetero_ar1_rho07"]["inv005_cl_rej"]["rate"] <= 1.0

    # Pillar 36B checks (OpenLM 1.40B across 3 corpora + StripedHyena 1.90B + E5 + Porian)
    b1 = s["pillar_36B"]["openlm_3corpora_1p4B"]
    assert set(b1["per_corpus"].keys()) == {"RefinedWeb", "C4", "RedPajama"}
    assert b1["N0_span"] > 1300.0
    b2 = s["pillar_36B"]["striped_hyena_1p9B"]
    assert b2["n_runs"] == 26 and b2["n_scales"] == 14
    assert b2["min_D_over_N"] >= 1.0
    assert abs(b2["param_max_B"] - 1.904207616) < 1e-4

    # Pillar 36C-1 shared-checkpoint invariants
    c1 = s["pillar_36C"]["substudy_36C1_shared_ckpt_data_rep"]
    assert c1["n_trunks"] == 12 and c1["n_endpoints"] == 36
    assert c1["warmup_steps_all_arms"] == 100
    assert c1["cooldown_steps_all_arms"] == 120
    assert c1["budget_ratio_deviation_pct"] == 0.0
    p12 = c1["pooled_12pairs"]
    assert math.isclose(
        p12["delta_steps_shared"]["mean"] + p12["delta_unique_shared"]["mean"],
        p12["delta_total_shared"]["mean"],
        abs_tol=1e-10,
    )
    assert math.isclose(p12["share_steps"] + p12["share_unique"], 1.0, abs_tol=1e-10)

    # Pillar 36C-2 matched 7-width exact-cubic invariants
    c2 = s["pillar_36C"]["substudy_36C2_matched_7w_arch_and_extrapolation"]
    assert c2["n_runs"] == 84 and c2["G_widths"] == 7
    assert math.isclose(c2["exact_cubic_N0_span_dense"], 64.0, rel_tol=1e-9)
    cl_boot = c2["paired_continuous_c"]["free_E_ge_1"]["exact_128state_paired_width_cluster_G7"]
    assert cl_boot["n_states"] == 128

    # Holm p-values >= raw p-values and in [0, 1]
    for fam in (s["pillar_36B"], s["pillar_36C"]):
        for k, raw_p in fam["primary_pvals_raw"].items():
            hp = fam["primary_pvals_holm"][k]
            assert raw_p - 1e-12 <= hp <= 1.0 + 1e-12


def test_raw_c1_bit_identical_shared_trunk_and_results_md_numbers() -> None:
    c1_files = sorted((RAW / "part_c1").glob("*/result.json"))
    assert len(c1_files) == 12
    for p in c1_files:
        d = json.loads(p.read_text())
        eb = d["arms"]["B_rep_shared"]["val_epoch1_shared_trunk_ref_nats"]
        ec = d["arms"]["C_fresh_shared"]["val_epoch1_shared_trunk_ref_nats"]
        assert eb == ec == d["val_epoch1_shared_trunk_ref_nats"]

    c2_files = sorted((RAW / "part_c2").glob("*/result.json"))
    assert len(c2_files) == 84

    s = json.loads((OUT / "summary.json").read_text())
    res_md = (HERE / "results.md").read_text()
    assert "**Status:** COMPLETE" in res_md
    assert f"{s['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['delta_steps_shared']['mean']:.4f}" in res_md
    assert f"{s['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['delta_unique_shared']['mean']:.4f}" in res_md
    assert f"{s['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_continuous_c']['free_E_ge_1']['delta_c_conv_minus_dense']:.4f}" in res_md
