"""Experiment 32:
- Part 32A: Exact unanchored Neyman-Pearson test-inversion equivalence bounds Delta_inv,95(delta)
  across delta in {0.35, 0.50, 0.67, 1.00} with NO null-derived alpha_1 anchor and NO boundary percentile bootstrap.
- Part 32B: Untruncated continuous c in [0, 1] DOF-scaled bootstrap 95% CIs (B=1000) for M_AV(c) vs M1(c).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar, nnls

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP24 = ROOT / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
EXP29 = ROOT / "experiments" / "29_matched_dn_causal_gpu_ladder_start_25Dec2026"
for p in (ROOT, EXP24, EXP26, EXP29):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib24 import D_SCALE, N_SCALE, load_e5_evals  # noqa: E402
from part_b_crosscorpus import CHINCHILLA_CSV, PORIAN, load_porian_ts  # noqa: E402
from py_src.safe_pickle import load_xz_pickle  # noqa: E402
from run_exp29 import load_raw_runs as load_exp29_raw  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------- 1D Exact Constrained & Free Fitters (Unanchored alpha in [0.02, 1.5]) ----------------

def fit_1d_constrained(N: np.ndarray, y: np.ndarray, delta: float, delta0: float, E_min: float = 0.0) -> dict[str, Any]:
    """Fit L = E + A*(N/N_min)^(-alpha) + delta0*(N/N_min)^(-(alpha+delta)) with E >= E_min, A >= 0, alpha in [0.02, 1.5]."""
    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    def obj(al: float) -> float:
        fast = delta0 * (Nr ** (-(al + delta)))
        X = np.column_stack([ones, Nr ** (-al)])
        _, rn = nnls(X, yv - E_min - fast)
        return float(rn * rn)

    r = minimize_scalar(obj, bounds=(0.02, 1.5), method="bounded", options={"xatol": 1e-3})
    al = float(r.x)
    fast = delta0 * (Nr ** (-(al + delta)))
    X = np.column_stack([ones, Nr ** (-al)])
    coef, rn = nnls(X, yv - E_min - fast)
    yhat = E_min + fast + X @ coef
    return dict(alpha=al, E=E_min + float(coef[0]), A=float(coef[1]), delta0=delta0, rss=float(rn * rn), yhat=yhat)


def fit_1d_free(N: np.ndarray, y: np.ndarray, delta: float, E_min: float = 0.0) -> dict[str, Any]:
    """Fit L = E + A*(N/N_min)^(-alpha) + Delta*(N/N_min)^(-(alpha+delta)) with E >= E_min, A, Delta >= 0, alpha in [0.02, 1.5]."""
    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    def obj(al: float) -> float:
        X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta))])
        _, rn = nnls(X, yv - E_min)
        return float(rn * rn)

    r = minimize_scalar(obj, bounds=(0.02, 1.5), method="bounded", options={"xatol": 1e-3})
    al = float(r.x)
    X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta))])
    coef, rn = nnls(X, yv - E_min)
    yhat = E_min + X @ coef
    return dict(alpha=al, E=E_min + float(coef[0]), A=float(coef[1]), delta_hat=float(coef[2]), rss=float(rn * rn), yhat=yhat)


def test_h0_1d(N: np.ndarray, y: np.ndarray, delta: float, delta0: float, B: int = 250, seed: int = 32, E_min: float = 0.0) -> dict[str, float]:
    """Exact one-sided test of H0: Delta_L_fast(N_min) = delta0 vs H1: < delta0 via wild bootstrap under H0(delta0)."""
    f0 = fit_1d_constrained(N, y, delta=delta, delta0=delta0, E_min=E_min)
    ff = fit_1d_free(N, y, delta=delta, E_min=E_min)
    n = len(y)
    t_obs = float(n * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < delta0 else 0.0
    t_obs = max(0.0, t_obs)

    # Use UNRESTRICTED residuals (y - ff["yhat"]) around restricted mean f0["yhat"]:
    # consistent under H0(delta0) and avoids inflating bootstrap noise with misspecification bias under H1!
    res_free = y - ff["yhat"]
    scale = math.sqrt(n / max(n - 4, 1))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=n)
        yb = f0["yhat"] + res_free * scale * w
        b0 = fit_1d_constrained(N, yb, delta=delta, delta0=delta0, E_min=E_min)
        bf = fit_1d_free(N, yb, delta=delta, E_min=E_min)
        tb = float(n * math.log(max(b0["rss"], 1e-15) / max(bf["rss"], 1e-15))) if bf["delta_hat"] < delta0 else 0.0
        if tb >= t_obs - 1e-12:
            ge += 1
    p_val = float((ge + 1) / (B + 1))
    return dict(delta0=delta0, delta_hat=ff["delta_hat"], t_obs=t_obs, p_val=p_val, reject_h0=bool(p_val < 0.05))


# ---------------- Joint (N, D) Exact Constrained & Free Fitters (Unanchored) ----------------

def fit_joint_constrained(N: np.ndarray, D: np.ndarray, y: np.ndarray, delta: float, delta0: float, E_min: float = 1.0, fast: bool = False) -> dict[str, Any]:
    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    Dr = np.asarray(D, dtype=float) / D_SCALE
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    best = (1e18, 0.25, 0.35)
    for al in np.linspace(0.04, 0.65, 5 if fast else 8):
        ca = Nr ** (-al)
        fast_col = delta0 * (Nr ** (-(al + delta)))
        y_adj = yv - E_min - fast_col
        for gm in np.linspace(0.08, 0.65, 5 if fast else 8):
            X = np.column_stack([ones, ca, Dr ** (-gm)])
            _, rn = nnls(X, y_adj)
            if rn * rn < best[0]:
                best = (float(rn * rn), float(al), float(gm))

    def obj(p):
        al, gm = float(p[0]), float(p[1])
        if al < 0.02 or al > 1.5 or gm < 0.02 or gm > 1.5:
            return 1e18
        y_adj = yv - E_min - delta0 * (Nr ** (-(al + delta)))
        X = np.column_stack([ones, Nr ** (-al), Dr ** (-gm)])
        _, rn = nnls(X, y_adj)
        return float(rn * rn)

    r = minimize(obj, [best[1], best[2]], method="Nelder-Mead",
                 options={"xatol": 5e-4 if fast else 2e-4, "fatol": 1e-7, "maxiter": 45 if fast else 120})
    al, gm = float(np.clip(r.x[0], 0.02, 1.5)), float(np.clip(r.x[1], 0.02, 1.5))
    fast_col = delta0 * (Nr ** (-(al + delta)))
    X = np.column_stack([ones, Nr ** (-al), Dr ** (-gm)])
    coef, rn = nnls(X, yv - E_min - fast_col)
    yhat = E_min + fast_col + X @ coef
    return dict(alpha=al, gamma=gm, E=E_min + float(coef[0]), A=float(coef[1]), G=float(coef[2]), delta0=delta0, rss=float(rn * rn), yhat=yhat)


def fit_joint_free(N: np.ndarray, D: np.ndarray, y: np.ndarray, delta: float, E_min: float = 1.0, warm: tuple[float, float] | None = None, fast: bool = False) -> dict[str, Any]:
    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    Dr = np.asarray(D, dtype=float) / D_SCALE
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    if warm is not None:
        al0, gm0 = warm
        best = (1e18, al0, gm0)
        for al in np.linspace(max(0.03, al0 - 0.12), min(1.2, al0 + 0.12), 3):
            ca, cb = Nr ** (-al), Nr ** (-(al + delta))
            for gm in np.linspace(max(0.04, gm0 - 0.10), min(1.2, gm0 + 0.10), 3):
                X = np.column_stack([ones, ca, cb, Dr ** (-gm)])
                _, rn = nnls(X, yv - E_min)
                if rn * rn < best[0]:
                    best = (float(rn * rn), float(al), float(gm))
    else:
        best = (1e18, 0.25, 0.35)
        for al in np.linspace(0.04, 0.65, 5 if fast else 8):
            ca, cb = Nr ** (-al), Nr ** (-(al + delta))
            for gm in np.linspace(0.08, 0.65, 5 if fast else 8):
                X = np.column_stack([ones, ca, cb, Dr ** (-gm)])
                _, rn = nnls(X, yv - E_min)
                if rn * rn < best[0]:
                    best = (float(rn * rn), float(al), float(gm))

    def obj(p):
        al, gm = float(p[0]), float(p[1])
        if al < 0.02 or al > 1.5 or gm < 0.02 or gm > 1.5:
            return 1e18
        X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta)), Dr ** (-gm)])
        _, rn = nnls(X, yv - E_min)
        return float(rn * rn)

    r = minimize(obj, [best[1], best[2]], method="Nelder-Mead",
                 options={"xatol": 5e-4 if fast else 2e-4, "fatol": 1e-7, "maxiter": 45 if fast else 120})
    al, gm = float(np.clip(r.x[0], 0.02, 1.5)), float(np.clip(r.x[1], 0.02, 1.5))
    X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta)), Dr ** (-gm)])
    coef, rn = nnls(X, yv - E_min)
    yhat = E_min + X @ coef
    return dict(alpha=al, gamma=gm, E=E_min + float(coef[0]), A=float(coef[1]), delta_hat=float(coef[2]), G=float(coef[3]), rss=float(rn * rn), yhat=yhat)


def test_h0_joint(N: np.ndarray, D: np.ndarray, y: np.ndarray, clusters: np.ndarray | None, delta: float, delta0: float, B: int = 250, seed: int = 32, E_min: float = 1.0) -> dict[str, float]:
    f0 = fit_joint_constrained(N, D, y, delta=delta, delta0=delta0, E_min=E_min, fast=False)
    ff = fit_joint_free(N, D, y, delta=delta, E_min=E_min, warm=(f0["alpha"], f0["gamma"]), fast=False)
    n = len(y)
    t_obs = float(n * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < delta0 else 0.0
    t_obs = max(0.0, t_obs)

    res_free = y - ff["yhat"]
    rng = np.random.default_rng(seed)
    ge = 0
    if clusters is not None:
        uniq = np.unique(clusters)
        G_cl = len(uniq)
        scale = math.sqrt(G_cl / max(G_cl - 4, 1))
        for _ in range(B):
            weights = np.ones(n, dtype=float)
            for cl in uniq:
                weights[clusters == cl] = rng.choice([-1.0, 1.0])
            yb = f0["yhat"] + res_free * scale * weights
            b0 = fit_joint_constrained(N, D, yb, delta=delta, delta0=delta0, E_min=E_min, fast=True)
            bf = fit_joint_free(N, D, yb, delta=delta, E_min=E_min, warm=(b0["alpha"], b0["gamma"]), fast=True)
            tb = float(n * math.log(max(b0["rss"], 1e-15) / max(bf["rss"], 1e-15))) if bf["delta_hat"] < delta0 else 0.0
            if tb >= t_obs - 1e-12:
                ge += 1
    else:
        scale = math.sqrt(n / max(n - 6, 1))
        for _ in range(B):
            w = rng.choice([-1.0, 1.0], size=n)
            yb = f0["yhat"] + res_free * scale * w
            b0 = fit_joint_constrained(N, D, yb, delta=delta, delta0=delta0, E_min=E_min, fast=True)
            bf = fit_joint_free(N, D, yb, delta=delta, E_min=E_min, warm=(b0["alpha"], b0["gamma"]), fast=True)
            tb = float(n * math.log(max(b0["rss"], 1e-15) / max(bf["rss"], 1e-15))) if bf["delta_hat"] < delta0 else 0.0
            if tb >= t_obs - 1e-12:
                ge += 1
    p_val = float((ge + 1) / (B + 1))
    return dict(delta0=delta0, delta_hat=ff["delta_hat"], t_obs=t_obs, p_val=p_val, reject_h0=bool(p_val < 0.05))


def invert_test_upper_bound(test_fn, grid: list[float]) -> dict[str, Any]:
    """Binary search on sorted grid to find smallest delta0 where H0(delta0) is rejected (p < 0.05)."""
    # First check upper end
    hi_res = test_fn(grid[-1])
    if not hi_res["reject_h0"]:
        return dict(delta_inv95=float("nan"), gt_grid_max=grid[-1], p_at_max=hi_res["p_val"], delta_hat=hi_res["delta_hat"])
    lo, hi = 0, len(grid) - 1
    best_res = hi_res
    while lo < hi:
        mid = (lo + hi) // 2
        res = test_fn(grid[mid])
        if res["reject_h0"]:
            hi = mid
            best_res = res
        else:
            lo = mid + 1
    return dict(delta_inv95=float(grid[hi]), p_at_bound=best_res["p_val"], delta_hat=best_res["delta_hat"])


# ---------------- Non-tautological Control Gate G32-1 (AT THE EXACT MARGIN 0.05) ----------------

def run_control_g32_1(df_porian_rw: pd.DataFrame) -> dict[str, Any]:
    N10 = np.array([1.05, 1.74, 4.30, 7.96, 12.53, 17.69, 33.18, 55.74, 76.19, 113.54]) * 1e6
    Nr = N10 / float(np.min(N10))
    y_base = 1.8 + 3.2 * (Nr ** (-0.25))
    delta = 0.67
    fast_unit = Nr ** (-(0.25 + delta))
    rng = np.random.default_rng(20261232)
    n_reps = 30

    # Collinearity absorption diagnostic: fraction of a noiseless +0.05 nat fast term absorbed by free 1-term (E,A,alpha)
    y_005_noiseless = y_base + 0.05 * fast_unit
    f1_1d = fit_1d_constrained(N10, y_005_noiseless, delta=delta, delta0=0.0, E_min=0.0)
    orth_rms_1d = math.sqrt(f1_1d["rss"] / len(N10))
    fast_rms_1d = math.sqrt(float(np.mean((0.05 * fast_unit) ** 2)))
    absorption_frac_1d = 1.0 - (orth_rms_1d / fast_rms_1d)

    # Same collinearity diagnostic on 65-point Porian rw joint (N, D) grid
    Np = df_porian_rw["N_nonemb"].values
    Dp = df_porian_rw["D"].values
    Npr = Np / float(np.min(Np))
    y_joint_base = 1.8 + 2.5 * (Npr ** (-0.25)) + 0.8 * ((Dp / D_SCALE) ** (-0.30))
    fast_unit_j = Npr ** (-(0.25 + delta))
    y_joint_005 = y_joint_base + 0.05 * fast_unit_j
    f1_j = fit_joint_constrained(Np, Dp, y_joint_005, delta=delta, delta0=0.0, E_min=1.0, fast=False)
    orth_rms_j = math.sqrt(f1_j["rss"] / len(Np))
    fast_rms_j = math.sqrt(float(np.mean((0.05 * fast_unit_j) ** 2)))
    absorption_frac_joint65 = 1.0 - (orth_rms_j / fast_rms_j)

    # 1. Exact-margin Type-I error at SD=0.015 (Delta_true = 0.05)
    t1_015 = 0
    for r in range(n_reps):
        y = y_base + 0.05 * fast_unit + rng.normal(0, 0.015, size=len(N10))
        if test_h0_1d(N10, y, delta=delta, delta0=0.05, B=150, seed=100 + r)["reject_h0"]:
            t1_015 += 1

    # 2. Exact-margin Type-I error at real E5 SD=0.0377 (Delta_true = 0.05)
    t1_0377 = 0
    for r in range(n_reps):
        y = y_base + 0.05 * fast_unit + rng.normal(0, 0.0377, size=len(N10))
        if test_h0_1d(N10, y, delta=delta, delta0=0.05, B=150, seed=200 + r)["reject_h0"]:
            t1_0377 += 1

    # 3. Planted coverage at Delta_true = 0.08, SD=0.015 (should NOT reject H0(0.08))
    cov_008 = 0
    for r in range(n_reps):
        y = y_base + 0.08 * fast_unit + rng.normal(0, 0.015, size=len(N10))
        if not test_h0_1d(N10, y, delta=delta, delta0=0.08, B=150, seed=300 + r)["reject_h0"]:
            cov_008 += 1

    # 4. Realistic unanchored 1D power (Delta_0 = 0.25 at E5's seed SD=0.005 when Delta_true = 0.00)
    pow_1d_025_sd005 = 0
    for r in range(n_reps):
        y = y_base + rng.normal(0, 0.005, size=len(N10))
        if test_h0_1d(N10, y, delta=delta, delta0=0.25, B=150, seed=400 + r)["reject_h0"]:
            pow_1d_025_sd005 += 1

    # 5. Realistic unanchored 65-point joint (N, D) power (Delta_0 = 0.15 at SD=0.015 when Delta_true = 0.00)
    pow_joint65_015_sd015 = 0
    for r in range(n_reps):
        yj = y_joint_base + rng.normal(0, 0.015, size=len(Np))
        if test_h0_joint(Np, Dp, yj, clusters=None, delta=delta, delta0=0.15, B=99, seed=500 + r, E_min=1.0)["reject_h0"]:
            pow_joint65_015_sd015 += 1

    passed = bool(
        t1_015 <= 4
        and t1_0377 <= 4
        and cov_008 >= 26
        and pow_1d_025_sd005 >= 24
        and pow_joint65_015_sd015 >= 24
    )
    return dict(
        n_reps=n_reps,
        collinearity_absorption_frac_1d=absorption_frac_1d,
        collinearity_absorption_frac_joint65=absorption_frac_joint65,
        orth_rms_1d_at_005=orth_rms_1d,
        orth_rms_joint65_at_005=orth_rms_j,
        type1_at_margin_005_sd015=t1_015,
        type1_at_margin_005_sd0377=t1_0377,
        coverage_at_008_sd015=cov_008,
        power_1d_025_sd005=pow_1d_025_sd005,
        power_joint65_015_sd015=pow_joint65_015_sd015,
        passed=passed,
    )


# ---------------- Part 32B: Continuous Untruncated DOF-Scaled Bootstrap 95% CIs on c (B=1000) ----------------

def fit_c_continuous(nonemb: np.ndarray, emb: np.ndarray, Vs: np.ndarray, y: np.ndarray, per_vocab_A: bool) -> dict[str, Any]:
    uV = sorted(np.unique(Vs).tolist())
    n = len(y)
    ne = nonemb / N_SCALE
    em = emb / N_SCALE

    def build_X(Nc: np.ndarray, al: float) -> np.ndarray:
        if per_vocab_A:
            X = np.zeros((n, 2 * len(uV)))
            for j, v in enumerate(uV):
                m = Vs == v
                X[m, j] = 1.0
                X[m, len(uV) + j] = Nc[m] ** (-al)
        else:
            X = np.zeros((n, len(uV) + 1))
            for j, v in enumerate(uV):
                X[Vs == v, j] = 1.0
            X[:, len(uV)] = Nc ** (-al)
        return X

    def rss_for_c(c_val: float) -> float:
        Nc = ne + c_val * em
        r = minimize_scalar(lambda al: float(nnls(build_X(Nc, al), y)[1] ** 2),
                            bounds=(0.01, 1.0), method="bounded", options={"xatol": 2e-3})
        return float(r.fun)

    # Check exact c=0 boundary explicitly alongside continuous Brent over [0.0, 1.0]
    r0 = rss_for_c(0.0)
    rc = minimize_scalar(rss_for_c, bounds=(0.0, 1.0), method="bounded", options={"xatol": 5e-4})
    c_hat = 0.0 if r0 <= rc.fun + 1e-12 else float(rc.x)
    Nc = ne + c_hat * em
    ra = minimize_scalar(lambda al: float(nnls(build_X(Nc, al), y)[1] ** 2),
                         bounds=(0.01, 1.0), method="bounded", options={"xatol": 1e-4})
    X = build_X(Nc, float(ra.x))
    coef, rn = nnls(X, y)
    k = (2 * len(uV) + 2) if per_vocab_A else (len(uV) + 3)
    return dict(c_hat=c_hat, rss=float(rn * rn), yhat=X @ coef, k=k)


def bootstrap_c_continuous_ci(nonemb: np.ndarray, emb: np.ndarray, Vs: np.ndarray, y: np.ndarray, per_vocab_A: bool, B: int = 1000, seed: int = 320) -> dict[str, Any]:
    base = fit_c_continuous(nonemb, emb, Vs, y, per_vocab_A=per_vocab_A)
    n = len(y)
    dof_scale = math.sqrt(n / max(n - base["k"], 1))
    res = (y - base["yhat"]) * dof_scale
    rng = np.random.default_rng(seed)
    cs = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        yb = base["yhat"] + res[idx]
        cs[b] = fit_c_continuous(nonemb, emb, Vs, yb, per_vocab_A=per_vocab_A)["c_hat"]
    lo, hi = np.percentile(cs, [2.5, 97.5])
    return dict(
        c_hat=float(base["c_hat"]),
        ci95=[float(lo), float(hi)],
        includes_zero=bool(lo <= 1e-4),
        frac_zero=float(np.mean(cs <= 1e-4)),
        max_boot_c=float(np.max(cs)),
        B=B,
        dof_scale=dof_scale,
    )


def main() -> None:
    raw_porian = load_xz_pickle(PORIAN)
    df_porian_rw = load_porian_ts(raw_porian, "rw")
    print("=== Running Exp 32 Control Gate G32-1 (EXACT MARGIN 0.05, BEFORE real data) ===", flush=True)
    g1 = run_control_g32_1(df_porian_rw)
    print(json.dumps(g1, indent=2), flush=True)
    assert g1["passed"], f"Gate G32-1 FAILED: {g1}"

    print("=== Part 32A: Exact Unanchored Test-Inversion Bounds Delta_inv,95(delta) at c=0 ===", flush=True)
    grid = [round(x, 2) for x in list(np.arange(0.01, 0.255, 0.01)) + [0.30, 0.35, 0.40, 0.50]]
    deltas = [0.35, 0.50, 0.67, 1.00]
    part_a: dict[str, Any] = {}

    # 1 & 2. Porian rw & owt2 TS (whole-width wild-cluster, E >= 1.0)
    for idx_ds, ds in enumerate(("rw", "owt2")):
        dfp = load_porian_ts(raw_porian, ds)
        part_a[f"porian_{ds}_ts_c0"] = {}
        for j, dl in enumerate(deltas):
            res = invert_test_upper_bound(
                lambda d0: test_h0_joint(dfp["N_nonemb"].values, dfp["D"].values, dfp["y"].values,
                                         clusters=dfp["width"].values, delta=dl, delta0=d0, B=250, seed=3210 + 10 * idx_ds + j, E_min=1.0),
                grid,
            )
            part_a[f"porian_{ds}_ts_c0"][f"delta_{dl:.2f}"] = res
        print(f"Porian {ds} TS:", {k: v["delta_inv95"] for k, v in part_a[f"porian_{ds}_ts_c0"].items()}, flush=True)

    # 3. Cleaned Chinchilla (n=234, D/N >= 1, E >= 1.0)
    ch_all = pd.read_csv(CHINCHILLA_CSV)[["num_params", "tokens_seen", "loss"]].dropna().copy()
    ch = ch_all[(ch_all["tokens_seen"] / ch_all["num_params"]) >= 1.0].reset_index(drop=True)
    part_a["chinchilla_clean_234"] = {}
    for j, dl in enumerate(deltas):
        res = invert_test_upper_bound(
            lambda d0: test_h0_joint(ch["num_params"].values, ch["tokens_seen"].values, ch["loss"].values,
                                     clusters=None, delta=dl, delta0=d0, B=250, seed=3230 + j, E_min=1.0),
            grid,
        )
        part_a["chinchilla_clean_234"][f"delta_{dl:.2f}"] = res
    print("Chinchilla clean (234):", {k: v["delta_inv95"] for k, v in part_a["chinchilla_clean_234"].items()}, flush=True)

    # 4. E5 single-arm 10-width ladders (cool@20, c=0)
    df_e5 = pd.DataFrame(load_e5_evals())
    e5_c = df_e5[df_e5["kind"] == "cool@20"]
    for idx_a, (name, V, tie) in enumerate([("e5_untied50k_c0", 50432, "untied"), ("e5_tied8k_c0", 8192, "tied")]):
        g = e5_c[(e5_c["V"] == V) & (e5_c["tie"] == tie)].groupby("width", as_index=False)[["nonemb", "y"]].mean().sort_values("width")
        part_a[name] = {}
        for j, dl in enumerate(deltas):
            res = invert_test_upper_bound(
                lambda d0: test_h0_1d(g["nonemb"].values, g["y"].values, delta=dl, delta0=d0, B=250, seed=3240 + 10 * idx_a + j, E_min=0.0),
                grid,
            )
            part_a[name][f"delta_{dl:.2f}"] = res
        print(f"{name}:", {k: v["delta_inv95"] for k, v in part_a[name].items()}, flush=True)

    # 5. Exp 29 matched-D/N_nonemb=20 (cool, c=0)
    df29 = load_exp29_raw()
    d29_c = df29[df29["kind"] == "cool"].groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y"]].mean()
    for idx_a, (name, V) in enumerate([("exp29_neox_c0", 50432), ("exp29_bpe8k_c0", 8192)]):
        g = d29_c[d29_c["V"] == V].sort_values("width")
        part_a[name] = {}
        for j, dl in enumerate(deltas):
            res = invert_test_upper_bound(
                lambda d0: test_h0_1d(g["nonemb"].values, g["y"].values, delta=dl, delta0=d0, B=250, seed=3260 + 10 * idx_a + j, E_min=0.0),
                grid,
            )
            part_a[name][f"delta_{dl:.2f}"] = res
        print(f"{name}:", {k: v["delta_inv95"] for k, v in part_a[name].items()}, flush=True)

    print("=== Part 32B: Untruncated Continuous DOF-Scaled Bootstrap 95% CIs on c (B=1000) ===", flush=True)
    part_b: dict[str, Any] = {}
    for idx_k, (kind_name, mask) in enumerate([("e5_cool20", df_e5["kind"] == "cool@20"),
                                               ("e5_const20", (df_e5["kind"] == "const") & np.isclose(df_e5["tpp"], 20.0))]):
        sub = df_e5[mask].groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y"]].mean()
        part_b[kind_name] = dict(
            M1_c=bootstrap_c_continuous_ci(sub["nonemb"].values, sub["emb"].values, sub["V"].values, sub["y"].values, per_vocab_A=False, B=1000, seed=3300 + 2 * idx_k),
            M_AV_c=bootstrap_c_continuous_ci(sub["nonemb"].values, sub["emb"].values, sub["V"].values, sub["y"].values, per_vocab_A=True, B=1000, seed=3301 + 2 * idx_k),
        )
        print(kind_name, part_b[kind_name], flush=True)

    part_b["exp29_cool"] = dict(
        M1_c=bootstrap_c_continuous_ci(d29_c["nonemb"].values, d29_c["emb"].values, d29_c["V"].values, d29_c["y"].values, per_vocab_A=False, B=1000, seed=3310),
        M_AV_c=bootstrap_c_continuous_ci(d29_c["nonemb"].values, d29_c["emb"].values, d29_c["V"].values, d29_c["y"].values, per_vocab_A=True, B=1000, seed=3311),
    )
    print("exp29_cool", part_b["exp29_cool"], flush=True)

    summary = dict(controls=dict(G32_1=g1), part_a_test_inversion=part_a, part_b_continuous_c_cis=part_b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
