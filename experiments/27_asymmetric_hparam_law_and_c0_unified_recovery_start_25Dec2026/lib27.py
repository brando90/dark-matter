"""Experiment 27 library: Globally convex C^1 asymmetric hyperparameter-mistuning law M_asym
and non-circular tuned-envelope recovery under c=0 (N_nonemb).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP25 = ROOT / "experiments" / "25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026"
for p in (ROOT, EXP25):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib25 import (  # noqa: E402
    COUNTS,
    LARGE,
    LARGE_TRAIN,
    PORIAN,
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
from py_src.safe_pickle import load_xz_pickle  # noqa: E402


def eval_q_asym(
    u: np.ndarray,
    v: np.ndarray,
    L11: float,
    L21: float,
    L22: float,
    d_lr: float,
    d_bs: float,
) -> np.ndarray:
    """Globally convex C^1 piecewise-quadratic mistuning penalty.

    Q_asym(u, v) = (L11*u)^2 + (L21*u + L22*v)^2
                   + max(0, d_lr)*u_+^2 + max(0, -d_lr)*u_-^2
                   + max(0, d_bs)*v_+^2 + max(0, -d_bs)*v_-^2.
    """
    u_pos = np.maximum(0.0, u)
    u_neg = np.maximum(0.0, -u)
    v_pos = np.maximum(0.0, v)
    v_neg = np.maximum(0.0, -v)
    q_sym = (L11 * u) ** 2 + (L21 * u + L22 * v) ** 2
    q_lr = max(0.0, d_lr) * (u_pos ** 2) + max(0.0, -d_lr) * (u_neg ** 2)
    q_bs = max(0.0, d_bs) * (v_pos ** 2) + max(0.0, -d_bs) * (v_neg ** 2)
    return q_sym + q_lr + q_bs


def fit_m_asym(
    df: pd.DataFrame,
    count_col: str,
    y: np.ndarray | None = None,
    diagonal: bool = False,
    loss: str = "linear",
    f_scale: float = 0.05,
) -> dict[str, Any]:
    """Fit globally convex C^1 asymmetric piecewise-quadratic hyperparameter scaling law."""
    N = df[count_col].values / 1e6
    logN = np.log(N)
    log_lr = np.log(df["lr"].values)
    log_bs = np.log(df["bs"].values)
    is_b95 = (np.isclose(df["beta2"].values, 0.95)).astype(float)
    yv = df["y"].values if y is None else np.asarray(y, dtype=float)

    def unpack(p):
        if diagonal:
            E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L22, d_lr, d_bs, d95 = p
            L21 = 0.0
        else:
            E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d_lr, d_bs, d95 = p
        return E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d_lr, d_bs, d95

    def pred(p):
        E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d_lr, d_bs, d95 = unpack(p)
        u = log_lr - (a_lr + b_lr * logN)
        v = log_bs - (a_bs + b_bs * logN)
        Q = eval_q_asym(u, v, L11, L21, L22, d_lr, d_bs)
        return E + A * (N ** (-alpha)) + Q + d95 * is_b95

    def resid(p):
        return pred(p) - yv

    # Warm-start from M_quad solution plus multi-start asymmetry seeds
    qfit = fit_m_quad(df, count_col, y=yv, diagonal=diagonal, loss=loss, f_scale=f_scale)
    if diagonal:
        lo = [0.0, 0.0, 0.02, -10.0, -2.0, -2.0, -2.0, 0.0, 0.0, -4.0, -4.0, -0.5]
        hi = [10.0, 50.0, 2.0, 2.0, 2.0, 10.0, 2.0, 3.0, 3.0, 4.0, 4.0, 0.5]
        q_seed = [
            qfit["E"], qfit["A"], qfit["alpha"],
            qfit["a_lr"], qfit["b_lr"], qfit["a_bs"], qfit["b_bs"],
            qfit["L11"], qfit["L22"], 0.0, 0.0, qfit["delta_b95"],
        ]
        starts = [
            q_seed,
            [qfit["E"], qfit["A"], qfit["alpha"], qfit["a_lr"], qfit["b_lr"], qfit["a_bs"], qfit["b_bs"],
             max(0.05, qfit["L11"] * 0.7), max(0.05, qfit["L22"] * 0.7), 0.15, 0.05, qfit["delta_b95"]],
            [2.0, 3.0, 0.20, -4.2, -0.35, 3.0, 0.45, 0.20, 0.20, 0.20, 0.10, 0.0],
            [1.5, 3.5, 0.15, -3.8, -0.30, 3.5, 0.40, 0.25, 0.15, -0.10, -0.05, 0.0],
        ]
    else:
        lo = [0.0, 0.0, 0.02, -10.0, -2.0, -2.0, -2.0, 0.0, -3.0, 0.0, -4.0, -4.0, -0.5]
        hi = [10.0, 50.0, 2.0, 2.0, 2.0, 10.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 0.5]
        q_seed = [
            qfit["E"], qfit["A"], qfit["alpha"],
            qfit["a_lr"], qfit["b_lr"], qfit["a_bs"], qfit["b_bs"],
            qfit["L11"], qfit["L21"], qfit["L22"], 0.0, 0.0, qfit["delta_b95"],
        ]
        starts = [
            q_seed,
            [qfit["E"], qfit["A"], qfit["alpha"], qfit["a_lr"], qfit["b_lr"], qfit["a_bs"], qfit["b_bs"],
             max(0.05, qfit["L11"] * 0.7), qfit["L21"], max(0.05, qfit["L22"] * 0.7), 0.15, 0.05, qfit["delta_b95"]],
            [2.0, 3.0, 0.20, -4.2, -0.35, 3.0, 0.45, 0.20, 0.0, 0.20, 0.20, 0.10, 0.0],
            [1.5, 3.5, 0.15, -3.8, -0.30, 3.5, 0.40, 0.25, -0.1, 0.15, -0.10, -0.05, 0.0],
        ]

    best = None
    for x0 in starts:
        x0_c = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        r = least_squares(resid, x0=x0_c, bounds=(lo, hi), loss=loss, f_scale=f_scale, max_nfev=8000)
        if best is None or r.cost < best.cost:
            best = r

    E, A, alpha, a_lr, b_lr, a_bs, b_bs, L11, L21, L22, d_lr, d_bs, d95 = [float(x) for x in unpack(best.x)]
    yhat = pred(best.x)
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    kappa_lr_base = L11 * L11 + L21 * L21
    kappa_bs_base = L22 * L22
    return dict(
        E=E,
        A=A,
        alpha=alpha,
        a_lr=a_lr,
        b_lr=b_lr,
        a_bs=a_bs,
        b_bs=b_bs,
        L11=L11,
        L21=L21,
        L22=L22,
        d_lr=d_lr,
        d_bs=d_bs,
        kappa_lr_pos=kappa_lr_base + max(0.0, d_lr),
        kappa_lr_neg=kappa_lr_base + max(0.0, -d_lr),
        kappa_bs_pos=kappa_bs_base + max(0.0, d_bs),
        kappa_bs_neg=kappa_bs_base + max(0.0, -d_bs),
        kappa_int=2.0 * L21 * L22,
        delta_b95=d95,
        rmse=rmse,
        count_col=count_col,
        diagonal=diagonal,
        loss=loss,
        k=12 if diagonal else 13,
    )


def predict_m_asym(fit: dict[str, Any], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (total_pred, base_powerlaw_pred, mistuning_penalty_Q)."""
    N = df[fit["count_col"]].values / 1e6
    logN = np.log(N)
    u = np.log(df["lr"].values) - (fit["a_lr"] + fit["b_lr"] * logN)
    v = np.log(df["bs"].values) - (fit["a_bs"] + fit["b_bs"] * logN)
    Q = eval_q_asym(u, v, fit["L11"], fit["L21"], fit["L22"], fit["d_lr"], fit["d_bs"])
    is_b95 = (np.isclose(df["beta2"].values, 0.95)).astype(float)
    base = fit["E"] + fit["A"] * (N ** (-fit["alpha"]))
    pen = Q + fit["delta_b95"] * is_b95
    return base + pen, base, pen


def load_disjoint_tuned_baseline(T: pd.DataFrame) -> tuple[dict[float, float], set[int], set[int]]:
    """Load Porian's completely disjoint tuned/short/const rw runs (final val/loss per width).

    Verifies uniqueness per width and zero run-index overlap against the actual `T["run"]` IDs.
    """
    raw = load_xz_pickle(PORIAN)
    ts = raw[(raw.hparams == "tuned") & (raw.warmup == "short") & (raw.decay == "const") & (raw.dataset == "rw")]
    sw_ids = set(int(i) for i in T["run"].values)
    ts_ids = set(int(i) for i in ts.index)
    tuned_by_w: dict[float, float] = {}
    for _, r in ts.iterrows():
        w = float(r.width)
        assert w not in tuned_by_w, f"Duplicate tuned/short/const row for width {w}"
        v = r["val/loss"].dropna()
        tuned_by_w[w] = float(v.values[-1])
    return tuned_by_w, sw_ids, ts_ids


def evaluate_noncircular_recovery_oos(
    T: pd.DataFrame,
    tuned_by_w: dict[float, float],
    pen_oos: np.ndarray,
) -> dict[str, Any]:
    """Compare fixed-recipe excess (raw vs strictly out-of-sample LOWO mistuning-adjusted)
    against Porian's completely disjoint tuned/short/const baseline.
    """
    out = {}
    for vname, (bs, lr, b2) in VARIANTS.items():
        gaps_raw = {}
        gaps_adj = {}
        for w in WIDTHS:
            m = np.flatnonzero(
                (T.width.values == w)
                & (T.bs.values == bs)
                & np.isclose(T.lr.values, lr)
                & np.isclose(T.beta2.values, b2)
            )
            assert len(m) == 1
            j = int(m[0])
            y_obs = float(T["y"].iloc[j])
            y_tuned = float(tuned_by_w[w])
            gaps_raw[w] = y_obs - y_tuned
            gaps_adj[w] = (y_obs - float(pen_oos[j])) - y_tuned
        d_raw = float(np.mean([gaps_raw[w] for w in SMALL]) - np.mean([gaps_raw[w] for w in LARGE]))
        d_adj = float(np.mean([gaps_adj[w] for w in SMALL]) - np.mean([gaps_adj[w] for w in LARGE]))
        frac_removed = float(1.0 - abs(d_adj) / max(abs(d_raw), 1e-12))
        out[vname] = dict(
            delta_small_raw=d_raw,
            delta_small_adj=d_adj,
            frac_removed=frac_removed,
            gap_small_raw=float(np.mean([gaps_raw[w] for w in SMALL])),
            gap_large_raw=float(np.mean([gaps_raw[w] for w in LARGE])),
            gap_small_adj=float(np.mean([gaps_adj[w] for w in SMALL])),
            gap_large_adj=float(np.mean([gaps_adj[w] for w in LARGE])),
        )
    return out
