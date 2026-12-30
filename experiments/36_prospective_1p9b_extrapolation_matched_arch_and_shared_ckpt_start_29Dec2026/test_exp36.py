"""Deterministic pytest verification suite for Experiment 36."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "out"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_exp36_analysis as ana  # noqa: E402


def test_prereg_and_icml_rigor12_sections_present() -> None:
    txt = (HERE / "PREREG.md").read_text()
    assert "AsPredicted / OSF Pre-Registration Draft" in txt
    assert "ICML 2027 Submission Form Answer" in txt
    assert "Holm--Bonferroni" in txt


def test_summary_no_nan_holm_recompute_and_device_uniformity() -> None:
    for fn in ("part_a_b.json", "summary.json"):
        raw_txt = (OUT / fn).read_text()
        assert "NaN" not in raw_txt and "Infinity" not in raw_txt, f"Non-standard JSON token in {fn}"

    s = json.loads((OUT / "summary.json").read_text())
    assert s["prereg_commit"] == "18b935f"
    assert len(s["devices"]) == 1, f"Cross-device mixing detected: {s['devices']}"

    p36a = s["pillar_36A"]
    assert p36a["n_rep"] == 200
    assert 0.0 <= p36a["dgp35"]["null_lrt_cl_rej"]["rate"] <= 1.0
    assert 0.0 <= p36a["dgp_porian_rw_hetero_ar1_rho07"]["inv005_cl_rej"]["rate"] <= 1.0

    b1 = s["pillar_36B"]["openlm_3corpora_1p4B"]
    assert set(b1["per_corpus"].keys()) == {"RefinedWeb", "C4", "RedPajama"}
    assert b1["N0_span"] > 1300.0
    b2 = s["pillar_36B"]["striped_hyena_1p9B"]
    assert b2["n_runs"] == 26 and b2["n_scales"] == 14
    assert b2["min_D_over_N"] >= 1.0
    assert abs(b2["param_max_B"] - 1.904207616) < 1e-4

    b3 = s["pillar_36B"]["e5_and_porian_prospective"]
    assert b3["registered_H36B3_porian_disjoint_tuned_w640_832_huber"]["n_test_disjoint_tuned"] == 2
    assert b3["porian_ts_2d_w_le_384_to_w_gt_384"]["pooled_n_test_trajectories"] == 18
    assert b3["porian_ts_2d_w_le_384_to_w_gt_384"]["pooled_n_test_widths"] == 9
    assert b3["e5_phase1_to_phase2"]["joint_cool10_20_P1_60_to_P2_20"]["n_train_cells"] == 60
    assert b3["e5_phase1_to_phase2"]["joint_cool10_20_P1_60_to_P2_20"]["n_test_cells"] == 20

    c2 = s["pillar_36C"]["substudy_36C2_matched_7w_arch_and_extrapolation"]
    assert c2["n_runs"] == 84 and c2["G_widths"] == 7
    assert math.isclose(c2["exact_cubic_N0_span_dense"], 64.0, rel_tol=1e-9)
    assert math.isclose(c2["N0_span_causal_conv"], 1725440.0 / 27968.0, rel_tol=1e-9)
    assert c2["paired_continuous_c"]["free_E_ge_1"]["exact_128state_paired_width_cluster_G7"]["n_states"] == 128

    # Independently recompute Holm p-values from raw p-values
    for fam in (s["pillar_36B"], s["pillar_36C"]):
        recomputed = ana.holm_adjust(fam["primary_pvals_raw"])
        for k, val in recomputed.items():
            assert math.isclose(fam["primary_pvals_holm"][k], val, abs_tol=1e-12), k


def test_raw_budget_ratio_row_permutation_invariance_and_ckpt_state_roundtrip() -> None:
    import torch
    import train_exp36_gpu as tr_mod

    # 1. Compute budget ratio deviation directly from raw C1 records
    c1_files = sorted((RAW / "part_c1").glob("*/result.json"))
    assert len(c1_files) == 12
    for p in c1_files:
        d = json.loads(p.read_text())
        assert d["arms"]["B_rep_shared"]["steps"] == 3 * d["arms"]["A_short_shared"]["steps"]
        assert d["arms"]["C_fresh_shared"]["steps"] == 3 * d["arms"]["A_short_shared"]["steps"]
        assert d["arms"]["B_rep_shared"]["D_seen_tokens"] == 3 * d["arms"]["A_short_shared"]["D_seen_tokens"]
        assert d["arms"]["C_fresh_shared"]["D_seen_tokens"] == 3 * d["arms"]["A_short_shared"]["D_seen_tokens"]
        assert d["arms"]["B_rep_shared"]["U_unique_tokens"] == d["arms"]["A_short_shared"]["U_unique_tokens"]
        assert d["arms"]["C_fresh_shared"]["U_unique_tokens"] == 3 * d["arms"]["B_rep_shared"]["U_unique_tokens"]
        n0 = float(d["counts"]["N_nonemb"])
        assert abs(d["arms"]["A_short_shared"]["D_seen_tokens"] / n0 - 12.0) / 12.0 < 0.01
        assert abs(d["arms"]["C_fresh_shared"]["U_unique_tokens"] / n0 - 36.0) / 36.0 < 0.01

    # 2. Direct model + AdamW optimizer state_dict round-trip fidelity test
    torch.manual_seed(0)
    m1 = tr_mod.FlexLanguageModel(arch="dense", w=32, d=2, nh=2, h=96, V=64, tied=False)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 17))
    logits = m1(x[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    opt1.step()
    snap_model = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    snap_opt = copy.deepcopy(opt1.state_dict())

    # Branch B and Branch C restored independently from identical trunk snapshot
    for _ in range(2):
        mb = tr_mod.FlexLanguageModel(arch="dense", w=32, d=2, nh=2, h=96, V=64, tied=False)
        ob = torch.optim.AdamW(mb.parameters(), lr=1e-3)
        mb.load_state_dict(snap_model)
        ob.load_state_dict(copy.deepcopy(snap_opt))
        for k, v in mb.state_dict().items():
            assert torch.equal(v, snap_model[k])
        for st1, stb in zip(snap_opt["state"].values(), ob.state_dict()["state"].values()):
            assert torch.equal(st1["exp_avg"], stb["exp_avg"])
            assert torch.equal(st1["exp_avg_sq"], stb["exp_avg_sq"])
        # Verify identical forward+step output from restored trunk
        logits_b = mb(x[:, :-1])
        assert torch.equal(logits_b, m1(x[:, :-1]))

    # 3. Row-permutation invariance of keyed H36C-2b 12-block and 6-stream grouping
    rng = np.random.default_rng(42)
    rows = [
        dict(arch=a, d=d, tie=t, seed=sd, sq_diff=float(rng.normal()))
        for a in ("dense", "causal_conv")
        for d in (7, 8)
        for t in ("tied", "untied")
        for sd in (0, 1, 2)
    ]
    df1 = pd.DataFrame(rows)
    df2 = df1.sample(frac=1.0, random_state=99).reset_index(drop=True)
    p1_12 = ana.exact_sign_flip_p(df1.groupby(["arch", "d", "seed"])["sq_diff"].mean().to_numpy())
    p2_12 = ana.exact_sign_flip_p(df2.groupby(["arch", "d", "seed"])["sq_diff"].mean().to_numpy())
    p1_6 = ana.exact_sign_flip_p(df1.groupby(["d", "seed"])["sq_diff"].mean().to_numpy())
    p2_6 = ana.exact_sign_flip_p(df2.groupby(["d", "seed"])["sq_diff"].mean().to_numpy())
    assert p1_12 == p2_12 and p1_6 == p2_6
