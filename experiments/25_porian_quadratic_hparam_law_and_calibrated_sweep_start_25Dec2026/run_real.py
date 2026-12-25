"""Real-data analysis for Experiment 25 (run AFTER controls pass)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from lib25 import (
    COUNTS,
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


def run_real() -> dict:
    t0 = time.time()
    ctrl_path = OUT_DIR / "controls.json"
    assert ctrl_path.exists(), "Must run run_controls.py first!"
    ctrl = json.loads(ctrl_path.read_text())

    T, sd, _ = load_sweep_and_meta()
    rng = np.random.default_rng(2026122503)

    # --- Test 25A: Calibrated James-Stein top-6 envelope ---
    env_res = js_envelope_analysis(T, T["y"].values, sd, rng=rng, B=2000, k_top=6)

    # --- Test 25B: Convex quadratic hyperparameter-mistuning scaling law ---
    tr_tiny = T[T["width"].isin(TINY_TRAIN)].reset_index(drop=True)
    te_tiny = T[T["width"].isin(SMALL)].reset_index(drop=True)
    tr_large = T[T["width"].isin(LARGE_TRAIN)].reset_index(drop=True)
    te_large = T[T["width"].isin(LARGE)].reset_index(drop=True)

    heldout = {}
    full_fits = {}
    recovery = {}
    for col in COUNTS:
        # Full-data fit for reporting optimal scaling exponents (a_lr, b_lr, a_bs, b_bs)
        fq_all = fit_m_quad(T, col, diagonal=False, loss="linear")
        fb_all = fit_m_base(T, col)
        full_fits[col] = dict(base=fb_all, quad_full=fq_all)

        # Tiny-end held-out (train w224..w832, predict w96, w128)
        fb_t = fit_m_base(tr_tiny, col)
        fqd_t = fit_m_quad(tr_tiny, col, diagonal=True, loss="linear")
        fqf_t = fit_m_quad(tr_tiny, col, diagonal=False, loss="linear")
        fqh_t = fit_m_quad(tr_tiny, col, diagonal=False, loss="soft_l1", f_scale=0.05)

        yt_t = te_tiny["y"].values
        rb_t = math.sqrt(float(np.mean((yt_t - predict_m_base(fb_t, te_tiny)) ** 2)))
        rqd_t = math.sqrt(float(np.mean((yt_t - predict_m_quad(fqd_t, te_tiny)[0]) ** 2)))
        rqf_t = math.sqrt(float(np.mean((yt_t - predict_m_quad(fqf_t, te_tiny)[0]) ** 2)))
        rqh_t = math.sqrt(float(np.mean((yt_t - predict_m_quad(fqh_t, te_tiny)[0]) ** 2)))

        # Large-end held-out (train w96..w480, predict w640, w832)
        fb_l = fit_m_base(tr_large, col)
        fqd_l = fit_m_quad(tr_large, col, diagonal=True, loss="linear")
        fqf_l = fit_m_quad(tr_large, col, diagonal=False, loss="linear")
        fqh_l = fit_m_quad(tr_large, col, diagonal=False, loss="soft_l1", f_scale=0.05)

        yt_l = te_large["y"].values
        rb_l = math.sqrt(float(np.mean((yt_l - predict_m_base(fb_l, te_large)) ** 2)))
        rqd_l = math.sqrt(float(np.mean((yt_l - predict_m_quad(fqd_l, te_large)[0]) ** 2)))
        rqf_l = math.sqrt(float(np.mean((yt_l - predict_m_quad(fqf_l, te_large)[0]) ** 2)))
        rqh_l = math.sqrt(float(np.mean((yt_l - predict_m_quad(fqh_l, te_large)[0]) ** 2)))

        # Leave-one-width-out CV (7-fold)
        se_b_cv, se_q_cv = [], []
        for w in WIDTHS:
            tr_w = T[T["width"] != w].reset_index(drop=True)
            te_w = T[T["width"] == w].reset_index(drop=True)
            fb_w = fit_m_base(tr_w, col)
            fq_w = fit_m_quad(tr_w, col, diagonal=False, loss="linear")
            se_b_cv.extend(((te_w["y"].values - predict_m_base(fb_w, te_w)) ** 2).tolist())
            se_q_cv.extend(((te_w["y"].values - predict_m_quad(fq_w, te_w)[0]) ** 2).tolist())

        heldout[col] = dict(
            tiny_end=dict(
                n_train=len(tr_tiny),
                n_test=len(te_tiny),
                rmse_base=rb_t,
                rmse_quad_diag=rqd_t,
                rmse_quad_full=rqf_t,
                rmse_quad_huber=rqh_t,
                cut_diag=1.0 - rqd_t / rb_t,
                cut_full=1.0 - rqf_t / rb_t,
                cut_huber=1.0 - rqh_t / rb_t,
            ),
            large_end=dict(
                n_train=len(tr_large),
                n_test=len(te_large),
                rmse_base=rb_l,
                rmse_quad_diag=rqd_l,
                rmse_quad_full=rqf_l,
                rmse_quad_huber=rqh_l,
                cut_diag=1.0 - rqd_l / rb_l,
                cut_full=1.0 - rqf_l / rb_l,
                cut_huber=1.0 - rqh_l / rb_l,
            ),
            lowo_cv=dict(
                rmse_base=math.sqrt(float(np.mean(se_b_cv))),
                rmse_quad_full=math.sqrt(float(np.mean(se_q_cv))),
                cut_full=1.0 - math.sqrt(float(np.mean(se_q_cv))) / math.sqrt(float(np.mean(se_b_cv))),
            ),
        )

        # Fixed-recipe out-of-sample excess removal on held-out tiny widths (w96, w128) using fqf_t
        rec_col = {}
        _, base_tiny, pen_tiny = predict_m_quad(fqf_t, te_tiny)
        for vname, (bs, lr, b2) in VARIANTS.items():
            mask = (
                np.isclose(te_tiny["bs"].values, bs)
                & np.isclose(te_tiny["lr"].values, lr)
                & np.isclose(te_tiny["beta2"].values, b2)
            )
            sub_y = te_tiny["y"].values[mask]
            sub_base = base_tiny[mask]
            sub_pen = pen_tiny[mask]
            raw_excess = sub_y - sub_base
            corr_excess = (sub_y - sub_pen) - sub_base
            rec_col[vname] = dict(
                raw_mean_excess=float(np.mean(raw_excess)),
                predicted_penalty_mean=float(np.mean(sub_pen)),
                corrected_mean_excess=float(np.mean(corr_excess)),
                fraction_removed=float(1.0 - abs(np.mean(corr_excess)) / max(abs(np.mean(raw_excess)), 1e-12)),
                per_width={
                    str(int(w)): dict(
                        raw_excess=float(re),
                        pred_penalty=float(pp),
                        corr_excess=float(ce),
                    )
                    for w, re, pp, ce in zip(te_tiny["width"].values[mask], raw_excess, sub_pen, corr_excess)
                },
            )
        recovery[col] = rec_col

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        controls_all_passed=ctrl["all_passed"],
        test_25A_envelope=env_res,
        test_25B_heldout=heldout,
        test_25B_full_fits=full_fits,
        test_25B_fixed_recipe_recovery=recovery,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_real()
