"""Real-data analysis for Experiment 24 (run AFTER controls pass)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from py_src.two_term_lrt import bootstrap_lr_test  # noqa: E402
from lib24 import (  # noqa: E402
    ALL_WIDTHS,
    PHASE1_WIDTHS,
    PHASE2_WIDTHS,
    aggregate_cells,
    fit_body_free_cw,
    fit_joint_m1,
    fit_joint_m_av,
    fit_m1_1d,
    fit_m_av_1d,
    joint_lrt_bootstrap,
    load_e5_evals,
    predict_joint_m1,
    predict_joint_m_av,
    predict_m1_1d,
    predict_m_av_1d,
    profile_joint_m1,
    profile_m1_1d,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _strip_yhat(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("yhat", "profile")}


def _lowo_1d(cells: list[dict]) -> dict:
    ws = sorted({c["width"] for c in cells})
    se_m1, se_mav, se_c0 = [], [], []
    for w in ws:
        tr = [c for c in cells if c["width"] != w]
        te = [c for c in cells if c["width"] == w]
        f1 = profile_m1_1d(tr)
        f0 = fit_m1_1d(tr, c=0.0)
        fa = fit_m_av_1d(tr)
        yt = np.array([c["y"] for c in te])
        se_m1.extend(((yt - predict_m1_1d(f1, te)) ** 2).tolist())
        se_c0.extend(((yt - predict_m1_1d(f0, te)) ** 2).tolist())
        se_mav.extend(((yt - predict_m_av_1d(fa, te)) ** 2).tolist())
    return dict(
        lowo_rmse_m1_c=math.sqrt(float(np.mean(se_m1))),
        lowo_rmse_m1_c0=math.sqrt(float(np.mean(se_c0))),
        lowo_rmse_m_av_c0=math.sqrt(float(np.mean(se_mav))),
        n_eval=len(se_m1),
    )


def _lowo_joint(cells: list[dict], d_key: str = "D_ref") -> dict:
    ws = sorted({c["width"] for c in cells})
    se_m1, se_mav, se_c0 = [], [], []
    for w in ws:
        tr = [c for c in cells if c["width"] != w]
        te = [c for c in cells if c["width"] == w]
        f1 = profile_joint_m1(tr, d_key=d_key, fast=True)
        f0 = fit_joint_m1(tr, c=0.0, d_key=d_key, fast=True)
        fa = fit_joint_m_av(tr, d_key=d_key, fast=True)
        yt = np.array([c["y"] for c in te])
        se_m1.extend(((yt - predict_joint_m1(f1, te)) ** 2).tolist())
        se_c0.extend(((yt - predict_joint_m1(f0, te)) ** 2).tolist())
        se_mav.extend(((yt - predict_joint_m_av(fa, te)) ** 2).tolist())
    return dict(
        lowo_rmse_joint_m1_c=math.sqrt(float(np.mean(se_m1))),
        lowo_rmse_joint_m1_c0=math.sqrt(float(np.mean(se_c0))),
        lowo_rmse_joint_m_av_c0=math.sqrt(float(np.mean(se_mav))),
        n_eval=len(se_m1),
    )


def run_real() -> dict:
    t0 = time.time()
    ctrl_path = OUT_DIR / "controls.json"
    assert ctrl_path.exists(), "Must run run_controls.py first!"
    ctrl = json.loads(ctrl_path.read_text())

    rows = load_e5_evals()

    # D/N_nonemb summary per width at tpp=20
    dn_summary = {}
    for w in ALL_WIDTHS:
        sub = [r for r in rows if r["width"] == w and r["kind"] == "cool@20"]
        dn_summary[str(w)] = dict(
            N_nonemb=int(sub[0]["nonemb"]),
            N_ref=int(sub[0]["n_ref"]),
            D_ref_at_20=float(np.mean([r["D_ref"] for r in sub])),
            D_ref_over_N_nonemb=float(np.mean([r["D_ref"] / r["nonemb"] for r in sub])),
            D_tok_over_N_nonemb_max=float(max(r["D_tok"] / r["nonemb"] for r in sub)),
        )

    # ---------------- Test 24A: Full 10-width additive joint (N_eff, D) law ----------------
    cool_120 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"])
    cool_p1_90 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"], widths=PHASE1_WIDTHS)
    cool_p2_30 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"], widths=PHASE2_WIDTHS)
    cool_p1_20_eval = aggregate_cells(rows, kinds=["cool@20"], widths=PHASE1_WIDTHS, vocabs=(8192, 50432))

    const_160 = aggregate_cells(rows, kinds=["const"], tpps=[2.5, 5.0, 10.0, 20.0])
    const_120 = aggregate_cells(rows, kinds=["const"], tpps=[5.0, 10.0, 20.0])
    const_p2_30 = aggregate_cells(rows, kinds=["const"], tpps=[5.0, 10.0, 20.0], widths=PHASE2_WIDTHS)
    const_p1_20_eval = aggregate_cells(rows, kinds=["const"], tpps=[20.0], widths=PHASE1_WIDTHS, vocabs=(8192, 50432))

    j_cool_all = profile_joint_m1(cool_120, d_key="D_ref")
    j_cool_all_dtok = profile_joint_m1(cool_120, d_key="D_tok")
    j_cool_p1 = profile_joint_m1(cool_p1_90, d_key="D_ref")
    j_cool_p2 = profile_joint_m1(cool_p2_30, d_key="D_ref")
    j_const_120 = profile_joint_m1(const_120, d_key="D_ref")
    j_const_160 = profile_joint_m1(const_160, d_key="D_ref")
    j_const_p2 = profile_joint_m1(const_p2_30, d_key="D_ref")

    # Reverse-ladder P3 under Joint (N_eff, D) vs 1D N-only
    # Cool: fit on Phase 2 (30 cool cells), predict Phase 1 cool@20 (20 cells in 8k & 50k)
    y_p1_cool = np.array([c["y"] for c in cool_p1_20_eval])
    pred_p3_joint_cool = predict_joint_m1(j_cool_p2, cool_p1_20_eval)
    resid_p3_joint_cool = y_p1_cool - pred_p3_joint_cool

    # Also test c=0 (pure N_nonemb + D) reverse-ladder P3
    j_cool_p2_c0 = fit_joint_m1(cool_p2_30, c=0.0, d_key="D_ref")
    resid_p3_joint_cool_c0 = y_p1_cool - predict_joint_m1(j_cool_p2_c0, cool_p1_20_eval)

    # Const: fit on Phase 2 (30 const cells), predict Phase 1 const@20 (20 cells in 8k & 50k)
    y_p1_const = np.array([c["y"] for c in const_p1_20_eval])
    pred_p3_joint_const = predict_joint_m1(j_const_p2, const_p1_20_eval)
    resid_p3_joint_const = y_p1_const - pred_p3_joint_const
    j_const_p2_c0 = fit_joint_m1(const_p2_30, c=0.0, d_key="D_ref")
    resid_p3_joint_const_c0 = y_p1_const - predict_joint_m1(j_const_p2_c0, const_p1_20_eval)

    # 1D N-only P3 reproduction (own Phase 2 10 points -> Phase 1 20 points)
    cool_p2_10 = aggregate_cells(rows, kinds=["cool@20"], widths=PHASE2_WIDTHS)
    const_p2_10 = aggregate_cells(rows, kinds=["const"], tpps=[20.0], widths=PHASE2_WIDTHS)
    m1_p2_cool_1d = profile_m1_1d(cool_p2_10)
    resid_p3_1d_cool = y_p1_cool - predict_m1_1d(m1_p2_cool_1d, cool_p1_20_eval)
    m1_p2_const_1d = profile_m1_1d(const_p2_10)
    resid_p3_1d_const = y_p1_const - predict_m1_1d(m1_p2_const_1d, const_p1_20_eval)

    # Joint fast-N LRT on full 120-point annealed surface (B = 300)
    lrt_120_cool = joint_lrt_bootstrap(cool_120, c=j_cool_all["c"], n_boot=300, seed=20261225)
    lrt_120_cool_c0 = joint_lrt_bootstrap(cool_120, c=0.0, n_boot=300, seed=20261226)

    # ---------------- Test 24B: Single-arm 10-width ladders (zero cross-vocab confounding) ----------------
    single_arm = {}
    for arm_name, V_arm, tie_arm in [("untied_50k", 50432, "untied"), ("tied_8k", 8192, "tied")]:
        c20_all = aggregate_cells(rows, kinds=["cool@20"], vocabs=(V_arm,), ties=(tie_arm,))
        c20_p1 = [c for c in c20_all if c["phase"] == "phase1"]
        c20_p2 = [c for c in c20_all if c["phase"] == "phase2"]
        j_all = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"], vocabs=(V_arm,), ties=(tie_arm,))
        j_p1 = [c for c in j_all if c["phase"] == "phase1"]
        j_p2 = [c for c in j_all if c["phase"] == "phase2"]

        arm_res = {}
        for mode, c_val in [("N_nonemb_c0", 0.0), ("N_total_c1", 1.0)]:
            # Forward: P1 -> P2
            f_p1 = fit_m1_1d(c20_p1, c=c_val)
            r_fwd = np.array([c["y"] for c in c20_p2]) - predict_m1_1d(f_p1, c20_p2)
            # Reverse: P2 -> P1
            f_p2 = fit_m1_1d(c20_p2, c=c_val)
            r_rev = np.array([c["y"] for c in c20_p1]) - predict_m1_1d(f_p2, c20_p1)
            # 2-term calibrated LRT on all 10 widths
            N_vec = np.array([c["nonemb"] + c_val * c["emb"] for c in c20_all])
            L_vec = np.array([c["y"] for c in c20_all])
            lrt_res = bootstrap_lr_test(N_vec, L_vec, B=500, rng=20261225)
            arm_res[mode] = dict(
                fwd_rmse=math.sqrt(float(np.mean(r_fwd ** 2))),
                fwd_mean_resid=float(np.mean(r_fwd)),
                rev_rmse=math.sqrt(float(np.mean(r_rev ** 2))),
                rev_mean_resid=float(np.mean(r_rev)),
                lrt_T=float(lrt_res.T),
                lrt_p=float(lrt_res.p_value),
                lrt_reject=bool(lrt_res.detect),
            )
        # Joint (N_nonemb, D) forward & reverse on single arm
        jf_p1 = fit_joint_m1(j_p1, c=0.0, d_key="D_ref")
        r_jfwd = np.array([c["y"] for c in c20_p2]) - predict_joint_m1(jf_p1, c20_p2)
        jf_p2 = fit_joint_m1(j_p2, c=0.0, d_key="D_ref")
        r_jrev = np.array([c["y"] for c in c20_p1]) - predict_joint_m1(jf_p2, c20_p1)
        arm_res["Joint_N_nonemb_D"] = dict(
            fwd_rmse=math.sqrt(float(np.mean(r_jfwd ** 2))),
            fwd_mean_resid=float(np.mean(r_jfwd)),
            rev_rmse=math.sqrt(float(np.mean(r_jrev ** 2))),
            rev_mean_resid=float(np.mean(r_jrev)),
            p1_alpha=jf_p1["alpha"],
            p1_gamma=jf_p1["gamma"],
            p2_alpha=jf_p2["alpha"],
            p2_gamma=jf_p2["gamma"],
        )
        single_arm[arm_name] = arm_res

    # ---------------- Test 24C: Cross-vocab M1(c) vs M_AV(c=0) & body-curvature-free c_w ----------------
    cool_40 = aggregate_cells(rows, kinds=["cool@20"])
    const_40 = aggregate_cells(rows, kinds=["const"], tpps=[20.0])

    c2_cool_40 = dict(
        M1_c=_strip_yhat(profile_m1_1d(cool_40)),
        M1_c0=_strip_yhat(fit_m1_1d(cool_40, c=0.0)),
        M_AV_c0=_strip_yhat(fit_m_av_1d(cool_40)),
        lowo=_lowo_1d(cool_40),
    )
    c2_const_40 = dict(
        M1_c=_strip_yhat(profile_m1_1d(const_40)),
        M1_c0=_strip_yhat(fit_m1_1d(const_40, c=0.0)),
        M_AV_c0=_strip_yhat(fit_m_av_1d(const_40)),
        lowo=_lowo_1d(const_40),
    )
    c2_cool_120 = dict(
        M1_joint_c=_strip_yhat(j_cool_all),
        M1_joint_c0=_strip_yhat(fit_joint_m1(cool_120, c=0.0, d_key="D_ref")),
        M_AV_joint_c0=_strip_yhat(fit_joint_m_av(cool_120, d_key="D_ref")),
        lowo=_lowo_joint(cool_120, d_key="D_ref"),
    )

    bodyfree_cool_40 = fit_body_free_cw(cool_40)
    bodyfree_const_40 = fit_body_free_cw(const_40)

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        controls_all_passed=ctrl["all_passed"],
        dn_summary=dn_summary,
        test_24A=dict(
            joint_cool_120_Dref=_strip_yhat(j_cool_all),
            joint_cool_120_Dtok=_strip_yhat(j_cool_all_dtok),
            joint_cool_p1_90=_strip_yhat(j_cool_p1),
            joint_cool_p2_30=_strip_yhat(j_cool_p2),
            joint_const_120=_strip_yhat(j_const_120),
            joint_const_160=_strip_yhat(j_const_160),
            p3_reverse_cool=dict(
                one_d_mean_resid=float(np.mean(resid_p3_1d_cool)),
                one_d_rmse=math.sqrt(float(np.mean(resid_p3_1d_cool ** 2))),
                one_d_c=m1_p2_cool_1d["c"],
                joint_c_mean_resid=float(np.mean(resid_p3_joint_cool)),
                joint_c_rmse=math.sqrt(float(np.mean(resid_p3_joint_cool ** 2))),
                joint_c_p2=j_cool_p2["c"],
                joint_c0_mean_resid=float(np.mean(resid_p3_joint_cool_c0)),
                joint_c0_rmse=math.sqrt(float(np.mean(resid_p3_joint_cool_c0 ** 2))),
            ),
            p3_reverse_const=dict(
                one_d_mean_resid=float(np.mean(resid_p3_1d_const)),
                one_d_rmse=math.sqrt(float(np.mean(resid_p3_1d_const ** 2))),
                one_d_c=m1_p2_const_1d["c"],
                joint_c_mean_resid=float(np.mean(resid_p3_joint_const)),
                joint_c_rmse=math.sqrt(float(np.mean(resid_p3_joint_const ** 2))),
                joint_c_p2=j_const_p2["c"],
                joint_c0_mean_resid=float(np.mean(resid_p3_joint_const_c0)),
                joint_c0_rmse=math.sqrt(float(np.mean(resid_p3_joint_const_c0 ** 2))),
            ),
            lrt_120_cool=dict(
                T_obs=lrt_120_cool["T_obs"],
                p_val=lrt_120_cool["p_val"],
                dBIC=lrt_120_cool["dBIC"],
                sigma_hat=lrt_120_cool["sigma_hat"],
                m2_B=lrt_120_cool["m2"]["B"],
                m2_delta=lrt_120_cool["m2"]["delta"],
            ),
            lrt_120_cool_c0=dict(
                T_obs=lrt_120_cool_c0["T_obs"],
                p_val=lrt_120_cool_c0["p_val"],
                dBIC=lrt_120_cool_c0["dBIC"],
                sigma_hat=lrt_120_cool_c0["sigma_hat"],
                m2_B=lrt_120_cool_c0["m2"]["B"],
                m2_delta=lrt_120_cool_c0["m2"]["delta"],
            ),
        ),
        test_24B_single_arm=single_arm,
        test_24C=dict(
            cool_40=c2_cool_40,
            const_40=c2_const_40,
            cool_120_joint=c2_cool_120,
            bodyfree_cool_40=bodyfree_cool_40,
            bodyfree_const_40=bodyfree_const_40,
        ),
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_real()
