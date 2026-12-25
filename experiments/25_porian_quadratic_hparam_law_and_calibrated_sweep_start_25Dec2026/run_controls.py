"""Preregistered synthetic controls for Experiment 25 (run BEFORE real-data fits)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from lib25 import (
    LARGE,
    LARGE_TRAIN,
    SMALL,
    TINY_TRAIN,
    VARIANTS,
    WIDTHS,
    fit_m_base,
    fit_m_quad,
    js_envelope_analysis,
    load_sweep_and_meta,
    predict_m_base,
    predict_m_quad,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_controls() -> dict:
    t0 = time.time()
    T, sd, _ = load_sweep_and_meta()
    assert len(T) == 566, f"Expected 566 sweep runs, got {len(T)}"
    sdv = T["width"].map(sd).values
    rng = np.random.default_rng(2026122502)

    # True width baselines for synthetic null/planted
    L0_w = {96.0: 5.15, 128.0: 4.80, 224.0: 4.35, 320.0: 4.04, 480.0: 3.77, 640.0: 3.54, 832.0: 3.31}
    y0_flat = T["width"].map(L0_w).values

    # --- Gate G25-1: Flat null (40 reps) ---
    g1_cov = {f"{v}__{s}": 0 for v in VARIANTS for s in ("all_w96_w128", "low_noise_w128_w224")}
    g1_bias_w96, g1_bias_w128 = [], []
    for rep in range(40):
        y_syn = y0_flat + rng.normal(0.0, sdv)
        res = js_envelope_analysis(T, y_syn, sd, rng=np.random.default_rng(1000 + rep), B=400, k_top=6)
        g1_bias_w96.append(res["env"]["96"]["corr"] - L0_w[96.0])
        g1_bias_w128.append(res["env"]["128"]["corr"] - L0_w[128.0])
        for key, d in res["deltas"].items():
            if d["ci95"][0] <= 0.0 <= d["ci95"][1]:
                g1_cov[key] += 1

    med_bias_w96 = float(np.median(g1_bias_w96))
    med_bias_w128 = float(np.median(g1_bias_w128))
    g1_pass = (
        g1_cov["fixed_b64_lr3e3_b95__all_w96_w128"] >= 34
        and g1_cov["fixed_b128_lr3e3_b99__all_w96_w128"] >= 34
        and abs(med_bias_w96) <= 0.015
        and abs(med_bias_w128) <= 0.015
    )

    # --- Gate G25-2: Planted quadratic mistuning (40 reps) ---
    N = T["N_e5_p2"].values / 1e6
    logN = np.log(N)
    u_true = np.log(T["lr"].values) - (-4.2 - 0.35 * logN)
    v_true = np.log(T["bs"].values) - (3.1 + 0.45 * logN)
    Q_true = (0.30 * u_true) ** 2 + (0.25 * v_true) ** 2
    y0_planted = 1.9 + 3.1 * (N ** (-0.22)) + Q_true

    # Measure true Delta_small of planted surface
    g2_det = {f"{v}__all_w96_w128": 0 for v in VARIANTS}
    for rep in range(40):
        y_syn = y0_planted + rng.normal(0.0, sdv)
        res = js_envelope_analysis(T, y_syn, sd, rng=np.random.default_rng(2000 + rep), B=400, k_top=6)
        for v in VARIANTS:
            key = f"{v}__all_w96_w128"
            d = res["deltas"][key]
            if d["ci95"][0] > 0.0 and d["delta_small"] >= 0.15:
                g2_det[key] += 1
    g2_pass = all(c >= 32 for c in g2_det.values())

    # --- Gate G25-3: M_quad_full held-out RMSE recovery (20 reps) ---
    tr_tiny = T[T["width"].isin(TINY_TRAIN)].reset_index(drop=True)
    te_tiny = T[T["width"].isin(SMALL)].reset_index(drop=True)
    tr_large = T[T["width"].isin(LARGE_TRAIN)].reset_index(drop=True)
    te_large = T[T["width"].isin(LARGE)].reset_index(drop=True)
    idx_tr_tiny = T["width"].isin(TINY_TRAIN).values
    idx_te_tiny = T["width"].isin(SMALL).values
    idx_tr_large = T["width"].isin(LARGE_TRAIN).values
    idx_te_large = T["width"].isin(LARGE).values

    g3_tiny_wins, g3_large_wins, g3_never_worse = 0, 0, True
    for rep in range(20):
        y_syn = y0_planted + rng.normal(0.0, sdv)
        fb_t = fit_m_base(tr_tiny, "N_e5_p2", y=y_syn[idx_tr_tiny])
        fq_t = fit_m_quad(tr_tiny, "N_e5_p2", y=y_syn[idx_tr_tiny], diagonal=False)
        rb_t = math.sqrt(float(np.mean((y_syn[idx_te_tiny] - predict_m_base(fb_t, te_tiny)) ** 2)))
        rq_t = math.sqrt(float(np.mean((y_syn[idx_te_tiny] - predict_m_quad(fq_t, te_tiny)[0]) ** 2)))
        if 1.0 - rq_t / rb_t >= 0.30:
            g3_tiny_wins += 1
        if rq_t > rb_t:
            g3_never_worse = False

        fb_l = fit_m_base(tr_large, "N_e5_p2", y=y_syn[idx_tr_large])
        fq_l = fit_m_quad(tr_large, "N_e5_p2", y=y_syn[idx_tr_large], diagonal=False)
        rb_l = math.sqrt(float(np.mean((y_syn[idx_te_large] - predict_m_base(fb_l, te_large)) ** 2)))
        rq_l = math.sqrt(float(np.mean((y_syn[idx_te_large] - predict_m_quad(fq_l, te_large)[0]) ** 2)))
        if 1.0 - rq_l / rb_l >= 0.30:
            g3_large_wins += 1
        if rq_l > rb_l:
            g3_never_worse = False

    g3_pass = (g3_tiny_wins >= 18) and (g3_large_wins >= 18) and g3_never_worse

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        G25_1=dict(
            coverage_out_of_40=g1_cov,
            median_bias_w96=med_bias_w96,
            median_bias_w128=med_bias_w128,
            passed=g1_pass,
        ),
        G25_2=dict(detections_out_of_40=g2_det, passed=g2_pass),
        G25_3=dict(
            tiny_ge30pct_out_of_20=g3_tiny_wins,
            large_ge30pct_out_of_20=g3_large_wins,
            never_worse_than_base=g3_never_worse,
            passed=g3_pass,
        ),
        all_passed=bool(g1_pass and g2_pass and g3_pass),
    )
    (OUT_DIR / "controls.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_controls()
