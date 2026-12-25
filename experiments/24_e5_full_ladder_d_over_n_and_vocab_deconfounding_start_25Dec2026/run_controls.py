"""Preregistered synthetic controls for Experiment 24 (run BEFORE any real-data fit)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from lib24 import (
    N_SCALE,
    D_SCALE,
    aggregate_cells,
    fit_joint_m1,
    fit_joint_m_av,
    fit_m1_1d,
    fit_m_av_1d,
    joint_lrt_bootstrap,
    load_e5_evals,
    predict_m1_1d,
    predict_m_av_1d,
    profile_joint_m1,
    profile_m1_1d,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_controls() -> dict:
    t0 = time.time()
    rows = load_e5_evals()
    # Design skeleton ONLY (no real y used)
    cool_120 = aggregate_cells(rows, kinds=["cool@5", "cool@10", "cool@20"])
    cool_40 = aggregate_cells(rows, kinds=["cool@20"])
    assert len(cool_120) == 120, f"Expected 120 cool cells, got {len(cool_120)}"
    assert len(cool_40) == 40, f"Expected 40 cool@20 cells, got {len(cool_40)}"

    rng = np.random.default_rng(2026122501)

    # --- Gate G24-1: Joint recovery of c = 0.04 on 120-point design (20 reps, sd = 0.006) ---
    true_E = {8192: 1.65, 32768: 1.55, 50432: 1.50}
    true_c, true_A, true_alpha, true_G, true_gamma = 0.04, 3.2, 0.25, 0.85, 0.30
    g1_c_hats, g1_covered = [], 0
    for rep in range(20):
        syn = []
        for cell in cool_120:
            N_eff = (cell["nonemb"] + true_c * cell["emb"]) / N_SCALE
            D = cell["D_ref"] / D_SCALE
            y_true = true_E[cell["V"]] + true_A * (N_eff ** (-true_alpha)) + true_G * (D ** (-true_gamma))
            c2 = dict(cell)
            c2["y"] = float(y_true + rng.normal(0.0, 0.006))
            syn.append(c2)
        fit = profile_joint_m1(syn, fast=True)
        g1_c_hats.append(fit["c"])
        lo, hi = fit["c_ci95"]
        if lo - 1e-9 <= true_c <= hi + 1e-9:
            g1_covered += 1
    g1_med_err = float(np.median(np.abs(np.array(g1_c_hats) - true_c)))
    g1_pass = (g1_med_err <= 0.015) and (g1_covered >= 17)

    # --- Gate G24-2: Joint null & planted fast-N (+0.15 nat at w128) at sd=0.006 and sd=0.0377 ---
    w128_n = min(c["nonemb"] for c in cool_120) / N_SCALE
    delta_plant = 1.5
    B_plant = 0.15 * (w128_n ** (true_alpha + delta_plant))

    g2_results = {}
    for sd_label, sd_val in [("seed_0.006", 0.006), ("real_resid_0.0377", 0.0377)]:
        null_rej = 0
        plant_rej = 0
        for rep in range(20):
            # Null
            syn_null = []
            for cell in cool_120:
                N_eff = (cell["nonemb"] + true_c * cell["emb"]) / N_SCALE
                D = cell["D_ref"] / D_SCALE
                y0 = true_E[cell["V"]] + true_A * (N_eff ** (-true_alpha)) + true_G * (D ** (-true_gamma))
                c2 = dict(cell)
                c2["y"] = float(y0 + rng.normal(0.0, sd_val))
                syn_null.append(c2)
            lrt_n = joint_lrt_bootstrap(syn_null, c=true_c, n_boot=100, seed=10000 + rep)
            if lrt_n["p_val"] <= 0.05:
                null_rej += 1

            # Planted +0.15 nat at w128
            syn_pl = []
            for cell in cool_120:
                N_eff = (cell["nonemb"] + true_c * cell["emb"]) / N_SCALE
                D = cell["D_ref"] / D_SCALE
                y0 = (
                    true_E[cell["V"]]
                    + true_A * (N_eff ** (-true_alpha))
                    + B_plant * (N_eff ** (-(true_alpha + delta_plant)))
                    + true_G * (D ** (-true_gamma))
                )
                c2 = dict(cell)
                c2["y"] = float(y0 + rng.normal(0.0, sd_val))
                syn_pl.append(c2)
            lrt_p = joint_lrt_bootstrap(syn_pl, c=true_c, n_boot=100, seed=20000 + rep)
            if lrt_p["p_val"] <= 0.05:
                plant_rej += 1

        g2_results[sd_label] = dict(
            sd=sd_val,
            null_rejections=null_rej,
            planted_detections=plant_rej,
            n_reps=20,
            null_pass=null_rej <= 4,
            planted_pass=(plant_rej >= 16) if sd_label == "seed_0.006" else None,
        )
    g2_pass = g2_results["seed_0.006"]["null_pass"] and g2_results["seed_0.006"]["planted_pass"] and g2_results["real_resid_0.0377"]["null_pass"]

    # --- Gate G24-3: Model discrimination M1(c=0.05) vs M_AV(c=0) via 10-fold LOWO-CV on 40-point cool@20 ---
    def lowo_rmse(syn_cells):
        ws = sorted({c["width"] for c in syn_cells})
        se_m1, se_mav = [], []
        for w in ws:
            tr = [c for c in syn_cells if c["width"] != w]
            te = [c for c in syn_cells if c["width"] == w]
            f1 = profile_m1_1d(tr, c_grid=np.linspace(0.0, 0.30, 31))
            fa = fit_m_av_1d(tr)
            p1 = predict_m1_1d(f1, te)
            pa = predict_m_av_1d(fa, te)
            yt = np.array([c["y"] for c in te])
            se_m1.extend(((yt - p1) ** 2).tolist())
            se_mav.extend(((yt - pa) ** 2).tolist())
        return math.sqrt(float(np.mean(se_m1))), math.sqrt(float(np.mean(se_mav)))

    m1_wins_on_m1 = 0
    mav_wins_on_mav = 0
    for rep in range(10):
        # Generate from M1(c=0.05)
        syn1 = []
        for cell in cool_40:
            N_eff = (cell["nonemb"] + 0.05 * cell["emb"]) / N_SCALE
            y0 = true_E[cell["V"]] + 3.5 * (N_eff ** (-0.22))
            c2 = dict(cell)
            c2["y"] = float(y0 + rng.normal(0.0, 0.006))
            syn1.append(c2)
        r1, ra = lowo_rmse(syn1)
        if r1 < ra:
            m1_wins_on_m1 += 1

        # Generate from M_AV(c=0, distinct A_V)
        A_V = {8192: 3.65, 32768: 3.45, 50432: 3.30}
        syn2 = []
        for cell in cool_40:
            N_eff = cell["nonemb"] / N_SCALE
            y0 = true_E[cell["V"]] + A_V[cell["V"]] * (N_eff ** (-0.22))
            c2 = dict(cell)
            c2["y"] = float(y0 + rng.normal(0.0, 0.006))
            syn2.append(c2)
        r1, ra = lowo_rmse(syn2)
        if ra < r1:
            mav_wins_on_mav += 1
    g3_pass = (m1_wins_on_m1 >= 8) and (mav_wins_on_mav >= 8)

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        G24_1=dict(
            true_c=true_c,
            median_abs_err=g1_med_err,
            median_c_hat=float(np.median(g1_c_hats)),
            ci95_coverage=g1_covered,
            n_reps=20,
            passed=g1_pass,
        ),
        G24_2=g2_results,
        G24_2_passed=g2_pass,
        G24_3=dict(
            m1_wins_on_m1=m1_wins_on_m1,
            mav_wins_on_mav=mav_wins_on_mav,
            n_reps=10,
            passed=g3_pass,
        ),
        all_passed=bool(g1_pass and g2_pass and g3_pass),
    )
    (OUT_DIR / "controls.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_controls()
