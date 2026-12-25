"""Experiment 27: Controls-first asymmetric convex hyperparameter-mistuning law M_asym
unified at c=0 (N_nonemb) and non-circular tuned-envelope recovery.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

from lib27 import (  # noqa: E402
    COUNTS,
    LARGE,
    LARGE_TRAIN,
    SMALL,
    TINY_TRAIN,
    WIDTHS,
    eval_q_asym,
    evaluate_noncircular_recovery_oos,
    fit_m_asym,
    fit_m_base,
    fit_m_quad,
    js_envelope_analysis,
    load_disjoint_tuned_baseline,
    load_sweep_and_meta,
    predict_m_asym,
    predict_m_base,
    predict_m_quad,
)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return math.sqrt(float(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def eval_splits(
    T: pd.DataFrame,
    count_col: str,
    loss: str,
    y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate M_base, M_quad, M_asym_diag, and M_asym on tiny, large, and 7-fold LOWO-CV."""
    df = T.copy()
    if y is not None:
        df["y"] = np.asarray(y, dtype=float)

    tr_tiny = df[df["width"].isin(TINY_TRAIN)].reset_index(drop=True)
    te_tiny = df[df["width"].isin(SMALL)].reset_index(drop=True)
    tr_large = df[df["width"].isin(LARGE_TRAIN)].reset_index(drop=True)
    te_large = df[df["width"].isin(LARGE)].reset_index(drop=True)

    # Full fits
    fb_full = fit_m_base(df, count_col)
    fq_full = fit_m_quad(df, count_col, diagonal=False, loss=loss)
    fad_full = fit_m_asym(df, count_col, diagonal=True, loss=loss)
    fa_full = fit_m_asym(df, count_col, diagonal=False, loss=loss)

    # Tiny-held-out (train w224..w832 -> eval w96, w128)
    fb_t = fit_m_base(tr_tiny, count_col)
    fq_t = fit_m_quad(tr_tiny, count_col, diagonal=False, loss=loss)
    fad_t = fit_m_asym(tr_tiny, count_col, diagonal=True, loss=loss)
    fa_t = fit_m_asym(tr_tiny, count_col, diagonal=False, loss=loss)

    tiny_rmse = dict(
        M_base=rmse(te_tiny["y"], predict_m_base(fb_t, te_tiny)),
        M_quad=rmse(te_tiny["y"], predict_m_quad(fq_t, te_tiny)[0]),
        M_asym_diag=rmse(te_tiny["y"], predict_m_asym(fad_t, te_tiny)[0]),
        M_asym=rmse(te_tiny["y"], predict_m_asym(fa_t, te_tiny)[0]),
    )

    # Large-held-out (train w96..w480 -> eval w640, w832)
    fb_l = fit_m_base(tr_large, count_col)
    fq_l = fit_m_quad(tr_large, count_col, diagonal=False, loss=loss)
    fad_l = fit_m_asym(tr_large, count_col, diagonal=True, loss=loss)
    fa_l = fit_m_asym(tr_large, count_col, diagonal=False, loss=loss)

    large_rmse = dict(
        M_base=rmse(te_large["y"], predict_m_base(fb_l, te_large)),
        M_quad=rmse(te_large["y"], predict_m_quad(fq_l, te_large)[0]),
        M_asym_diag=rmse(te_large["y"], predict_m_asym(fad_l, te_large)[0]),
        M_asym=rmse(te_large["y"], predict_m_asym(fa_l, te_large)[0]),
    )

    # 7-fold LOWO-CV (also collect strictly out-of-sample penalties pen_oos for leak-free recovery!)
    sq = {"M_base": [], "M_quad": [], "M_asym_diag": [], "M_asym": []}
    pen_oos_quad = np.zeros(len(df), dtype=float)
    pen_oos_asym = np.zeros(len(df), dtype=float)
    for w in WIDTHS:
        mask_te = df["width"].values == w
        tr = df[~mask_te].reset_index(drop=True)
        te = df[mask_te].reset_index(drop=True)
        sq["M_base"].append((te["y"].values - predict_m_base(fit_m_base(tr, count_col), te)) ** 2)
        fq_cv = fit_m_quad(tr, count_col, diagonal=False, loss=loss)
        pq_tot, _, pq_pen = predict_m_quad(fq_cv, te)
        sq["M_quad"].append((te["y"].values - pq_tot) ** 2)
        pen_oos_quad[mask_te] = pq_pen
        sq["M_asym_diag"].append((te["y"].values - predict_m_asym(fit_m_asym(tr, count_col, diagonal=True, loss=loss), te)[0]) ** 2)
        fa_cv = fit_m_asym(tr, count_col, diagonal=False, loss=loss)
        pa_tot, _, pa_pen = predict_m_asym(fa_cv, te)
        sq["M_asym"].append((te["y"].values - pa_tot) ** 2)
        pen_oos_asym[mask_te] = pa_pen

    lowo_rmse = {k: math.sqrt(float(np.mean(np.concatenate(v)))) for k, v in sq.items()}

    def pct(base_v: float, new_v: float) -> float:
        return 100.0 * (base_v - new_v) / max(base_v, 1e-12)

    return dict(
        count_col=count_col,
        loss=loss,
        full_fits=dict(M_base=fb_full, M_quad=fq_full, M_asym_diag=fad_full, M_asym=fa_full),
        tiny_rmse=tiny_rmse,
        large_rmse=large_rmse,
        lowo_rmse=lowo_rmse,
        pct_vs_base=dict(
            tiny_quad=pct(tiny_rmse["M_base"], tiny_rmse["M_quad"]),
            tiny_asym=pct(tiny_rmse["M_base"], tiny_rmse["M_asym"]),
            large_quad=pct(large_rmse["M_base"], large_rmse["M_quad"]),
            large_asym=pct(large_rmse["M_base"], large_rmse["M_asym"]),
            lowo_quad=pct(lowo_rmse["M_base"], lowo_rmse["M_quad"]),
            lowo_asym=pct(lowo_rmse["M_base"], lowo_rmse["M_asym"]),
        ),
        pct_asym_vs_quad=dict(
            tiny=pct(tiny_rmse["M_quad"], tiny_rmse["M_asym"]),
            large=pct(large_rmse["M_quad"], large_rmse["M_asym"]),
            lowo=pct(lowo_rmse["M_quad"], lowo_rmse["M_asym"]),
        ),
        _pen_oos_quad=pen_oos_quad,
        _pen_oos_asym=pen_oos_asym,
    )


def run_controls(T: pd.DataFrame) -> dict[str, Any]:
    """Run preregistered synthetic controls G27-1 (asymmetric) and G27-2 (symmetric) BEFORE real fits."""
    rng = np.random.default_rng(20261227)
    N = T["N_nonemb"].values / 1e6
    logN = np.log(N)
    u = np.log(T["lr"].values) - (-4.0 - 0.35 * logN)
    v = np.log(T["bs"].values) - (3.0 + 0.42 * logN)
    is_b95 = (np.isclose(T["beta2"].values, 0.95)).astype(float)
    base = 1.9 + 3.0 * (N ** (-0.22)) + 0.015 * is_b95

    # G27-1: Asymmetric planted (high-LR cliff d_lr=+0.18, large-BS cliff d_bs=+0.08)
    y_asym = base + eval_q_asym(u, v, 0.16, -0.06, 0.14, 0.18, 0.08) + rng.normal(0.0, 0.015, size=len(T))
    res_g1 = eval_splits(T, "N_nonemb", "linear", y=y_asym)
    fa1 = res_g1["full_fits"]["M_asym"]
    g1_pass = (
        fa1["d_lr"] > 0.0
        and fa1["d_bs"] > 0.0
        and res_g1["tiny_rmse"]["M_asym"] < res_g1["tiny_rmse"]["M_quad"]
        and res_g1["large_rmse"]["M_asym"] < res_g1["large_rmse"]["M_quad"]
        and res_g1["lowo_rmse"]["M_asym"] < res_g1["lowo_rmse"]["M_quad"]
    )

    # G27-2: Symmetric planted (d_lr=0, d_bs=0)
    y_sym = base + eval_q_asym(u, v, 0.22, -0.07, 0.18, 0.0, 0.0) + rng.normal(0.0, 0.015, size=len(T))
    res_g2 = eval_splits(T, "N_nonemb", "linear", y=y_sym)
    fa2 = res_g2["full_fits"]["M_asym"]
    lowo_degrad_pct = 100.0 * (res_g2["lowo_rmse"]["M_asym"] - res_g2["lowo_rmse"]["M_quad"]) / res_g2["lowo_rmse"]["M_quad"]
    g2_pass = (abs(fa2["d_lr"]) < 0.05 and abs(fa2["d_bs"]) < 0.05 and lowo_degrad_pct <= 5.0)

    return dict(
        G27_1=dict(
            passed=bool(g1_pass),
            d_lr_hat=fa1["d_lr"],
            d_bs_hat=fa1["d_bs"],
            tiny_quad=res_g1["tiny_rmse"]["M_quad"],
            tiny_asym=res_g1["tiny_rmse"]["M_asym"],
            large_quad=res_g1["large_rmse"]["M_quad"],
            large_asym=res_g1["large_rmse"]["M_asym"],
            lowo_quad=res_g1["lowo_rmse"]["M_quad"],
            lowo_asym=res_g1["lowo_rmse"]["M_asym"],
        ),
        G27_2=dict(
            passed=bool(g2_pass),
            d_lr_hat=fa2["d_lr"],
            d_bs_hat=fa2["d_bs"],
            lowo_quad=res_g2["lowo_rmse"]["M_quad"],
            lowo_asym=res_g2["lowo_rmse"]["M_asym"],
            lowo_degrad_pct=lowo_degrad_pct,
        ),
    )


def main() -> None:
    T, sd, _ = load_sweep_and_meta()
    tuned_by_w, sw_ids, ts_ids = load_disjoint_tuned_baseline(T)
    assert len(sw_ids & ts_ids) == 0

    print("=== Running Exp 27 Synthetic Controls (BEFORE real fits) ===")
    controls = run_controls(T)
    print(json.dumps(controls, indent=2))
    assert controls["G27_1"]["passed"], "G27-1 FAILED!"
    assert controls["G27_2"]["passed"], "G27-2 FAILED!"

    print(f"=== Running Exp 27 Real Fits on Porian rw sweep (n={len(T)}) ===")
    real_results: dict[str, Any] = {}
    for count_col in COUNTS:
        for loss in ("linear", "huber"):
            key = f"{count_col}__{loss}"
            ev = eval_splits(T, count_col, loss)
            pen_oos_q = ev.pop("_pen_oos_quad")
            pen_oos_a = ev.pop("_pen_oos_asym")
            # Strictly out-of-sample (LOWO-CV) non-circular recovery against disjoint tuned/short/const baseline
            noncirc_quad = evaluate_noncircular_recovery_oos(T, tuned_by_w, pen_oos_q)
            noncirc_asym = evaluate_noncircular_recovery_oos(T, tuned_by_w, pen_oos_a)
            ev["noncircular_tuned_recovery_oos"] = dict(M_quad=noncirc_quad, M_asym=noncirc_asym)

            # Strictly out-of-sample (LOWO-CV) JS-calibrated sweep envelope recovery
            rng = np.random.default_rng(20261227)
            js_raw = js_envelope_analysis(T, T["y"].values, sd, rng, B=1000)
            js_adj = js_envelope_analysis(T, T["y"].values - pen_oos_a, sd, np.random.default_rng(20261227), B=1000)
            ev["js_envelope_recovery_M_asym_oos"] = {
                v: dict(
                    delta_raw=js_raw["deltas"][f"{v}__all_w96_w128"]["delta_small"],
                    delta_adj=js_adj["deltas"][f"{v}__all_w96_w128"]["delta_small"],
                    frac_removed=1.0 - abs(js_adj["deltas"][f"{v}__all_w96_w128"]["delta_small"])
                    / max(abs(js_raw["deltas"][f"{v}__all_w96_w128"]["delta_small"]), 1e-12),
                )
                for v in ("fixed_b64_lr3e3_b95", "fixed_b128_lr3e3_b99")
            }
            real_results[key] = ev
            print(
                f"{key:18s} | tiny: base={ev['tiny_rmse']['M_base']:.4f} quad={ev['tiny_rmse']['M_quad']:.4f} "
                f"asym={ev['tiny_rmse']['M_asym']:.4f} ({ev['pct_vs_base']['tiny_asym']:+.1f}%) | "
                f"large: base={ev['large_rmse']['M_base']:.4f} quad={ev['large_rmse']['M_quad']:.4f} "
                f"asym={ev['large_rmse']['M_asym']:.4f} ({ev['pct_vs_base']['large_asym']:+.1f}%) | "
                f"LOWO: base={ev['lowo_rmse']['M_base']:.4f} quad={ev['lowo_rmse']['M_quad']:.4f} "
                f"asym={ev['lowo_rmse']['M_asym']:.4f} ({ev['pct_vs_base']['lowo_asym']:+.1f}%)"
            )

    summary = dict(
        controls=controls,
        n_sweep=len(T),
        n_disjoint_tuned=len(tuned_by_w),
        overlap_count=len(sw_ids & ts_ids),
        real=real_results,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
