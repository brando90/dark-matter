"""Experiment 38: Smallest-Width Leverage Diagnosis and Restricted-Null
Wild-Cluster Trade-Off Audit of Profile-LRT Test-Inversion Undercoverage (12-30-2026).

Pre-registration frozen on origin/main at commit 78efc4b prior to execution.
Strictly $0.00 cost, local CPU only (OMP_NUM_THREADS=1), zero new neural training or LLM calls.
Includes KKT-exact interior fast path (checking condition number < 1e10 and non-negativity, falling
back to scipy.optimize.nnls otherwise) verified to < 1e-12 against unmodified run_exp32 fitters,
plus hash-pinned resumable JSONL checkpoints and explicit censoring flags for early-stopped draws.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize, nnls
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP20 = ROOT / "experiments" / "20_e5_count_joint_return_and_forecast_start_01Dec2026"
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
EXP32 = ROOT / "experiments" / "32_unanchored_test_inversion_equivalence_start_27Dec2026"
EXP35 = ROOT / "experiments" / "35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026"
EXP36 = ROOT / "experiments" / "36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026"
for p in (ROOT, EXP20, EXP26, EXP32, EXP36):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from e20lib import cloud_chinchilla  # noqa: E402
from part_b_crosscorpus import PORIAN, fit_joint1, load_porian_ts  # noqa: E402
from py_src.safe_pickle import load_xz_pickle  # noqa: E402
from run_exp32 import (  # noqa: E402
    D_SCALE,
    fit_joint_constrained as ref_fit_joint_constrained,
    fit_joint_free as ref_fit_joint_free,
    invert_test_upper_bound,
)
from run_exp36_part_a_b import HITCH, load_openlm_multi_corpus  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

RADEMACHER_2 = np.array([-1.0, 1.0], dtype=float)
WEBB_6 = np.array(
    [-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)],
    dtype=float,
)
GRID_51 = [round(0.01 * k, 2) for k in range(51)]
FROZEN_PREREG_COMMIT = "78efc4b"
FROZEN_PREREG_SHA256 = "cb3c438aeab86a50dd0b6841a7681034f5b6a814fbeb2851ae8720b51ccabb70"


def _nnls_kkt_exact(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Single consolidated KKT interior check for 3- or 4-column NNLS: if Gram matrix is
    well-conditioned (cond < 1e10) and unconstrained solution is non-negative, return it;
    otherwise fall back to Lawson-Hanson scipy.optimize.nnls."""
    XtX = X.T @ X
    if float(np.linalg.cond(XtX)) < 1e10:
        try:
            c = np.linalg.solve(XtX, X.T @ y)
            if np.all(c >= 0.0):
                r = y - X @ c
                rss = float(np.dot(r, r))
                if rss >= 0.0 and math.isfinite(rss):
                    return c, rss
        except np.linalg.LinAlgError:
            pass
    coef, rn = nnls(X, y)
    return coef, float(rn * rn)


def _nnls_rss_only(X: np.ndarray, y: np.ndarray) -> float:
    return _nnls_kkt_exact(X, y)[1]


class SurfaceCache:
    """Precomputes scale-normalized Nr, Dr, log vectors, and 5x5 / 8x8 grid columns for a fixed (N, D) design."""

    def __init__(self, N: np.ndarray, D: np.ndarray, delta: float = 0.67):
        self.Nr = np.asarray(N, dtype=float) / float(np.min(N))
        self.Dr = np.asarray(D, dtype=float) / D_SCALE
        self.log_Nr = np.log(self.Nr)
        self.log_Dr = np.log(self.Dr)
        self.n = len(self.Nr)
        self.ones = np.ones(self.n, dtype=float)
        self.delta = float(delta)
        self.X3_buf = np.ones((self.n, 3), dtype=float)
        self.X4_buf = np.ones((self.n, 4), dtype=float)
        self.al_grid = {True: np.linspace(0.04, 0.65, 5), False: np.linspace(0.04, 0.65, 8)}
        self.gm_grid = {True: np.linspace(0.08, 0.65, 5), False: np.linspace(0.08, 0.65, 8)}
        self.ca_cache = {f: [self.Nr ** (-float(a)) for a in self.al_grid[f]] for f in (True, False)}
        self.cf_cache = {f: [self.Nr ** (-(float(a) + self.delta)) for a in self.al_grid[f]] for f in (True, False)}
        self.cg_cache = {f: [self.Dr ** (-float(g)) for g in self.gm_grid[f]] for f in (True, False)}
        self.X3_grid: dict[bool, list[list[np.ndarray]]] = {True: [], False: []}
        for f in (True, False):
            for ca in self.ca_cache[f]:
                row = [np.column_stack([self.ones, ca, cg]) for cg in self.cg_cache[f]]
                self.X3_grid[f].append(row)


def fit_joint_constrained_fast(sc: SurfaceCache, y: np.ndarray, delta0: float, E_min: float = 1.0, fast: bool = True) -> dict[str, Any]:
    yv = np.asarray(y, dtype=float)
    al_g = sc.al_grid[fast]
    gm_g = sc.gm_grid[fast]
    best = (1e18, 0.25, 0.35)
    for i, al in enumerate(al_g):
        y_adj = yv - E_min - delta0 * sc.cf_cache[fast][i]
        row_X = sc.X3_grid[fast][i]
        for j, gm in enumerate(gm_g):
            rss = _nnls_rss_only(row_X[j], y_adj)
            if rss < best[0]:
                best = (rss, float(al), float(gm))

    log_Nr, log_Dr, delta = sc.log_Nr, sc.log_Dr, sc.delta
    X3 = sc.X3_buf
    y_base = yv - E_min

    def obj(p):
        al, gm = float(p[0]), float(p[1])
        if al < 0.02 or al > 1.5 or gm < 0.02 or gm > 1.5:
            return 1e18
        ca = np.exp(-al * log_Nr)
        X3[:, 1] = ca
        X3[:, 2] = np.exp(-gm * log_Dr)
        if delta0 == 0.0:
            return _nnls_rss_only(X3, y_base)
        y_adj = y_base - delta0 * np.exp(-(al + delta) * log_Nr)
        return _nnls_rss_only(X3, y_adj)

    r = minimize(
        obj, [best[1], best[2]], method="Nelder-Mead",
        options={"xatol": 5e-4 if fast else 2e-4, "fatol": 1e-7, "maxiter": 45 if fast else 120},
    )
    al, gm = float(np.clip(r.x[0], 0.02, 1.5)), float(np.clip(r.x[1], 0.02, 1.5))
    fast_col = delta0 * np.exp(-(al + delta) * log_Nr)
    X3[:, 1] = np.exp(-al * log_Nr)
    X3[:, 2] = np.exp(-gm * log_Dr)
    coef, rss = _nnls_kkt_exact(X3, y_base - fast_col)
    yhat = E_min + fast_col + X3 @ coef
    return dict(alpha=al, gamma=gm, E=E_min + float(coef[0]), A=float(coef[1]), G=float(coef[2]), delta0=delta0, rss=rss, yhat=yhat)


def fit_joint_free_fast(sc: SurfaceCache, y: np.ndarray, E_min: float = 1.0, warm: tuple[float, float] | None = None, fast: bool = True) -> dict[str, Any]:
    yv = np.asarray(y, dtype=float)
    y_shift = yv - E_min
    log_Nr, log_Dr, delta = sc.log_Nr, sc.log_Dr, sc.delta
    X4 = sc.X4_buf
    if warm is not None:
        al0, gm0 = warm
        best = (1e18, al0, gm0)
        al_list = np.linspace(max(0.03, al0 - 0.12), min(1.2, al0 + 0.12), 3)
        gm_list = np.linspace(max(0.04, gm0 - 0.10), min(1.2, gm0 + 0.10), 3)
        cg_list = [np.exp(-float(gm) * log_Dr) for gm in gm_list]
        for al in al_list:
            X4[:, 1] = np.exp(-float(al) * log_Nr)
            X4[:, 2] = np.exp(-(float(al) + delta) * log_Nr)
            for gm, cg in zip(gm_list, cg_list):
                X4[:, 3] = cg
                rss = _nnls_rss_only(X4, y_shift)
                if rss < best[0]:
                    best = (rss, float(al), float(gm))
    else:
        best = (1e18, 0.25, 0.35)
        for i, al in enumerate(sc.al_grid[fast]):
            X4[:, 1] = sc.ca_cache[fast][i]
            X4[:, 2] = sc.cf_cache[fast][i]
            for j, gm in enumerate(sc.gm_grid[fast]):
                X4[:, 3] = sc.cg_cache[fast][j]
                rss = _nnls_rss_only(X4, y_shift)
                if rss < best[0]:
                    best = (rss, float(al), float(gm))

    def obj(p):
        al, gm = float(p[0]), float(p[1])
        if al < 0.02 or al > 1.5 or gm < 0.02 or gm > 1.5:
            return 1e18
        X4[:, 1] = np.exp(-al * log_Nr)
        X4[:, 2] = np.exp(-(al + delta) * log_Nr)
        X4[:, 3] = np.exp(-gm * log_Dr)
        return _nnls_rss_only(X4, y_shift)

    r = minimize(
        obj, [best[1], best[2]], method="Nelder-Mead",
        options={"xatol": 5e-4 if fast else 2e-4, "fatol": 1e-7, "maxiter": 45 if fast else 120},
    )
    al, gm = float(np.clip(r.x[0], 0.02, 1.5)), float(np.clip(r.x[1], 0.02, 1.5))
    X4[:, 1] = np.exp(-al * log_Nr)
    X4[:, 2] = np.exp(-(al + delta) * log_Nr)
    X4[:, 3] = np.exp(-gm * log_Dr)
    coef, rss = _nnls_kkt_exact(X4, y_shift)
    yhat = E_min + X4 @ coef
    return dict(alpha=al, gamma=gm, E=E_min + float(coef[0]), A=float(coef[1]), delta_hat=float(coef[2]), G=float(coef[3]), rss=rss, yhat=yhat)


def verify_kkt_parity_against_exp32(N: np.ndarray, D: np.ndarray, mu_null: np.ndarray) -> float:
    """Verify exact numerical equivalence against unmodified run_exp32 fitters before running."""
    rng = np.random.default_rng(20261230)
    sc = SurfaceCache(N, D, delta=0.67)
    max_diff = 0.0
    for _ in range(15):
        y = mu_null + rng.normal(0.0, 0.03, size=len(N))
        for fast in (True, False):
            r_ref0 = ref_fit_joint_constrained(N, D, y, delta=0.67, delta0=0.05, E_min=1.0, fast=fast)
            r_fst0 = fit_joint_constrained_fast(sc, y, delta0=0.05, E_min=1.0, fast=fast)
            max_diff = max(max_diff, abs(r_ref0["rss"] - r_fst0["rss"]))
            r_reff = ref_fit_joint_free(N, D, y, delta=0.67, E_min=1.0, warm=(r_ref0["alpha"], r_ref0["gamma"]), fast=fast)
            r_fstf = fit_joint_free_fast(sc, y, E_min=1.0, warm=(r_fst0["alpha"], r_fst0["gamma"]), fast=fast)
            max_diff = max(max_diff, abs(r_reff["rss"] - r_fstf["rss"]))
    assert max_diff < 1e-12, f"KKT parity check failed: max_diff={max_diff}"
    return max_diff


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - rank_idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def mcnemar_exact_two_sided(b_only0: int, c_only3: int) -> float:
    disc = b_only0 + c_only3
    if disc == 0:
        return 1.0
    return float(binomtest(b_only0, disc, p=0.5, alternative="two-sided").pvalue)


def _bootstrap_from_fits(
    sc: SurfaceCache,
    uniq_cl: np.ndarray,
    cl_masks: list[np.ndarray],
    f0_yhat: np.ndarray,
    t_obs: float,
    scaled_resid: np.ndarray,
    weight_alphabet: np.ndarray,
    delta0: float,
    B: int,
    seed: int,
    E_min: float,
    early_stop_decision: bool = False,
) -> dict[str, Any]:
    if t_obs <= 0.0:
        return dict(t_obs=0.0, p_val=1.0, p_val_lower_bound=1.0, completed_draws=0, early_stopped_nonrej=False, reject_h0=False)
    rng = np.random.default_rng(seed)
    G_cl = len(uniq_cl)
    n = sc.n
    ge = 0
    # Decision-preserving monotone ceiling: reject_h0 is ((ge + 1) / (B + 1) < 0.05).
    # Once ge >= ceil(0.05 * (B + 1)), p_val >= 0.05 holds identically for all remaining draws.
    nonrej_ceiling = int(math.ceil(0.05 * (B + 1)))
    completed = 0
    stopped = False
    for b_idx in range(B):
        completed = b_idx + 1
        w_g = rng.choice(weight_alphabet, size=G_cl)
        yb = f0_yhat.copy()
        for j, mask in enumerate(cl_masks):
            yb[mask] += scaled_resid[mask] * w_g[j]
        b0 = fit_joint_constrained_fast(sc, yb, delta0=delta0, E_min=E_min, fast=True)
        bf = fit_joint_free_fast(sc, yb, E_min=E_min, warm=(b0["alpha"], b0["gamma"]), fast=True)
        tb = float(n * math.log(max(b0["rss"], 1e-15) / max(bf["rss"], 1e-15))) if bf["delta_hat"] < delta0 else 0.0
        if tb >= t_obs - 1e-12:
            ge += 1
            if early_stop_decision and ge >= nonrej_ceiling and completed < B:
                stopped = True
                break
    lb = float((ge + 1) / (B + 1))
    return dict(
        t_obs=float(t_obs),
        p_val=None if stopped else lb,
        p_val_lower_bound=lb,
        completed_draws=int(completed),
        early_stopped_nonrej=bool(stopped),
        reject_h0=bool(lb < 0.05),
    )


def eval_four_arms_on_surface(
    sc: SurfaceCache,
    N: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    delta0: float,
    B: int,
    rep: int,
    E_min: float = 1.0,
) -> dict[str, Any]:
    n = len(y)
    uniq_cl = np.unique(clusters)
    G_cl = len(uniq_cl)
    cl_masks = [clusters == g for g in uniq_cl]
    w_min_mask = np.isclose(N, np.min(N))

    f0_slow = fit_joint_constrained_fast(sc, y, delta0=delta0, E_min=E_min, fast=False)
    ff_slow = fit_joint_free_fast(sc, y, E_min=E_min, warm=(f0_slow["alpha"], f0_slow["gamma"]), fast=False)
    t_obs_slow = float(n * math.log(max(f0_slow["rss"], 1e-15) / max(ff_slow["rss"], 1e-15))) if ff_slow["delta_hat"] < delta0 else 0.0
    t_obs_slow = max(0.0, t_obs_slow)

    f0_fast = fit_joint_constrained_fast(sc, y, delta0=delta0, E_min=E_min, fast=True)
    ff_fast = fit_joint_free_fast(sc, y, E_min=E_min, warm=(f0_fast["alpha"], f0_fast["gamma"]), fast=True)
    t_obs_fast = float(n * math.log(max(f0_fast["rss"], 1e-15) / max(ff_fast["rss"], 1e-15))) if ff_fast["delta_hat"] < delta0 else 0.0
    t_obs_fast = max(0.0, t_obs_fast)

    res_free_slow = y - ff_slow["yhat"]
    res_0_slow = y - f0_slow["yhat"]
    res_free_fast = y - ff_fast["yhat"]
    res_0_fast = y - f0_fast["yhat"]

    scale_unres = math.sqrt(G_cl / max(G_cl - 4.0, 1.0))
    scale_res0 = math.sqrt(G_cl / max(G_cl - 3.0, 1.0))

    arm0 = _bootstrap_from_fits(
        sc, uniq_cl, cl_masks, f0_slow["yhat"], t_obs_slow,
        res_free_slow * scale_unres, RADEMACHER_2, delta0, B, 900000 + 17 * rep + 0, E_min, early_stop_decision=True,
    )
    arm1 = _bootstrap_from_fits(
        sc, uniq_cl, cl_masks, f0_fast["yhat"], t_obs_fast,
        res_free_fast * scale_unres, RADEMACHER_2, delta0, B, 900000 + 17 * rep + 1, E_min, early_stop_decision=True,
    )
    arm2 = _bootstrap_from_fits(
        sc, uniq_cl, cl_masks, f0_fast["yhat"], t_obs_fast,
        res_0_fast * scale_res0, RADEMACHER_2, delta0, B, 900000 + 17 * rep + 2, E_min, early_stop_decision=True,
    )
    arm3 = _bootstrap_from_fits(
        sc, uniq_cl, cl_masks, f0_fast["yhat"], t_obs_fast,
        res_0_fast * scale_res0, WEBB_6, delta0, B, 900000 + 17 * rep + 3, E_min, early_stop_decision=True,
    )

    return dict(
        active_slow=bool(t_obs_slow > 1e-12),
        active_fast=bool(t_obs_fast > 1e-12),
        t_obs_slow=t_obs_slow,
        t_obs_fast=t_obs_fast,
        rms_free_wmin=float(np.sqrt(np.mean(res_free_slow[w_min_mask] ** 2))),
        rms_res0_wmin=float(np.sqrt(np.mean(res_0_slow[w_min_mask] ** 2))),
        rms_free_fast_wmin=float(np.sqrt(np.mean(res_free_fast[w_min_mask] ** 2))),
        rms_res0_fast_wmin=float(np.sqrt(np.mean(res_0_fast[w_min_mask] ** 2))),
        arm0=arm0,
        arm1=arm1,
        arm2=arm2,
        arm3=arm3,
    )


def test_h0_restricted_webb_wc(
    sc: SurfaceCache,
    y: np.ndarray,
    clusters: np.ndarray,
    delta0: float,
    B: int = 250,
    seed: int = 202638900,
    E_min: float = 1.0,
) -> dict[str, Any]:
    n = len(y)
    uniq_cl = np.unique(clusters)
    G_cl = len(uniq_cl)
    cl_masks = [clusters == g for g in uniq_cl]
    f0 = fit_joint_constrained_fast(sc, y, delta0=delta0, E_min=E_min, fast=True)
    ff = fit_joint_free_fast(sc, y, E_min=E_min, warm=(f0["alpha"], f0["gamma"]), fast=True)
    t_obs = float(n * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < delta0 else 0.0
    t_obs = max(0.0, t_obs)
    res_0 = (y - f0["yhat"]) * math.sqrt(G_cl / max(G_cl - 3.0, 1.0))
    boot = _bootstrap_from_fits(
        sc, uniq_cl, cl_masks, f0["yhat"], t_obs,
        res_0, WEBB_6, delta0, B, seed, E_min,
    )
    return dict(delta0=float(delta0), delta_hat=float(ff["delta_hat"]), **boot)


def _worker_dgp35(args: tuple) -> dict[str, Any]:
    rep, N24, D24, w24, mu_null, fast_unit, cov_blocks = args
    sc = SurfaceCache(N24, D24, delta=0.67)
    rng = np.random.default_rng(202638100 + rep)
    eps = np.concatenate([rng.multivariate_normal(np.zeros(3), cov) for cov in cov_blocks])
    out: dict[str, Any] = dict(rep=rep)
    for tag, d0 in [("005", 0.05), ("020", 0.20), ("044", 0.44)]:
        yd = mu_null + d0 * fast_unit + eps
        out[tag] = eval_four_arms_on_surface(sc, N24, yd, w24, delta0=d0, B=199, rep=rep, E_min=1.0)
    return out


def _worker_porian(args: tuple) -> dict[str, Any]:
    rep, Np, Dp, wp, mu_null, fast_unit, sigma_by_w = args
    sc = SurfaceCache(Np, Dp, delta=0.67)
    rng = np.random.default_rng(202638500 + rep)
    rho = 0.7
    eps = np.zeros(len(Np), dtype=float)
    for w_val, sd_w in sigma_by_w:
        ii = np.flatnonzero(wp == w_val)
        z = rng.normal(0.0, 1.0, size=len(ii))
        x = np.zeros(len(ii), dtype=float)
        x[0] = z[0]
        for t in range(1, len(ii)):
            x[t] = rho * x[t - 1] + math.sqrt(1.0 - rho * rho) * z[t]
        eps[ii] = sd_w * x

    y005 = mu_null + 0.05 * fast_unit + eps
    cov005 = eval_four_arms_on_surface(sc, Np, y005, wp, delta0=0.05, B=199, rep=rep, E_min=1.0)

    y0 = mu_null + eps
    pow010 = eval_four_arms_on_surface(sc, Np, y0, wp, delta0=0.10, B=199, rep=rep, E_min=1.0)
    pow015 = eval_four_arms_on_surface(sc, Np, y0, wp, delta0=0.15, B=199, rep=rep, E_min=1.0)
    return dict(rep=rep, cov005=cov005, pow010=pow010, pow015=pow015)


def _worker_real_grid(args: tuple) -> dict[str, Any]:
    surf_idx, surf_name, N, D, y, clusters, k = args
    sc = SurfaceCache(N, D, delta=0.67)
    d0 = GRID_51[k]
    res = test_h0_restricted_webb_wc(sc, y, clusters, delta0=d0, B=250, seed=202638900 + surf_idx, E_min=1.0)
    return dict(surface=surf_name, grid_index=k, margin=d0, **res)


def summarize_coverage_rate(flags: list[bool]) -> dict[str, Any]:
    n_rep = len(flags)
    k = int(sum(flags))
    bt_one = binomtest(k, n_rep, p=0.05, alternative="greater")
    ci_one = bt_one.proportion_ci(confidence_level=0.95, method="exact")
    bt_two = binomtest(k, n_rep, p=0.05, alternative="two-sided")
    ci_two = bt_two.proportion_ci(confidence_level=0.95, method="exact")
    bt_acc = binomtest(n_rep - k, n_rep, p=0.95, alternative="two-sided")
    ci_acc = bt_acc.proportion_ci(confidence_level=0.95, method="exact")
    return dict(
        rejections=k,
        n_rep=n_rep,
        rate=float(k / n_rep),
        pointwise_acceptance_95=float(1.0 - k / n_rep),
        coverage_95=float(1.0 - k / n_rep),
        binom_lower95_one_sided=float(ci_one.low),
        binom_ci95_rej_two_sided=[float(ci_two.low), float(ci_two.high)],
        binom_ci95_acceptance_two_sided=[float(ci_acc.low), float(ci_acc.high)],
        p_binom=float(bt_one.pvalue),
        pass_le_0085=bool(k <= int(math.floor(0.085 * n_rep))),
    )


def summarize_power_rate(flags: list[bool]) -> dict[str, Any]:
    n_rep = len(flags)
    k = int(sum(flags))
    bt_one = binomtest(k, n_rep, p=0.50, alternative="greater")
    ci_one = bt_one.proportion_ci(confidence_level=0.95, method="exact")
    bt_two = binomtest(k, n_rep, p=0.50, alternative="two-sided")
    ci_two = bt_two.proportion_ci(confidence_level=0.95, method="exact")
    return dict(
        rejections=k,
        n_rep=n_rep,
        rate=float(k / n_rep),
        binom_lower95_one_sided=float(ci_one.low),
        binom_ci95_two_sided=[float(ci_two.low), float(ci_two.high)],
        p_binom=float(bt_one.pvalue),
    )


def build_dgps(raw_porian: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    rows35 = []
    for p in sorted((EXP35 / "raw").glob("*/result.json")):
        d = json.loads(p.read_text())
        j = d["job"]
        rows35.append(dict(
            w=int(j["w"]),
            seed=int(j["seed"]),
            N0=float(d["counts"]["N_nonemb"]),
            D12=float(d["D_r12"]),
            D24=float(d["D_r24"]),
            D36=float(d["D_r36"]),
            y12=float(d["evals"]["r12_cool"]),
            y24=float(d["evals"]["r24_cool"]),
            y36=float(d["evals"]["r36_cool"]),
        ))
    df35 = pd.DataFrame(rows35).sort_values(["w", "seed"])
    widths35 = sorted(df35["w"].unique().tolist())
    cov_blocks, N24_list, D24_list, w24_list = [], [], [], []
    for w in widths35:
        gw = df35[df35["w"] == w].sort_values("seed")
        Y = gw[["y12", "y24", "y36"]].to_numpy(dtype=float)
        S_w = np.cov(Y, rowvar=False, ddof=1)
        cov_blocks.append(S_w / 5.0 + 1e-10 * np.eye(3))
        n0 = float(gw["N0"].iloc[0])
        N24_list.extend([n0, n0, n0])
        D24_list.extend([float(gw["D12"].iloc[0]), float(gw["D24"].iloc[0]), float(gw["D36"].iloc[0])])
        w24_list.extend([w, w, w])
    N24 = np.array(N24_list, dtype=float)
    D24 = np.array(D24_list, dtype=float)
    w24 = np.array(w24_list, dtype=int)
    Nr24 = N24 / float(np.min(N24))
    mu_null_35 = 1.8 + 3.2 * (Nr24 ** (-0.25)) + 0.425 * ((D24 / 1e9) ** (-0.384))
    fast_35 = Nr24 ** (-(0.25 + 0.67))
    true_rms_wmin_35 = float(math.sqrt(np.trace(cov_blocks[0]) / 3.0))

    rw_ts = load_porian_ts(raw_porian, "rw")
    Np = rw_ts["N_nonemb"].to_numpy(dtype=float)
    Dp = rw_ts["D"].to_numpy(dtype=float)
    wp = rw_ts["width"].to_numpy(dtype=float)
    f1_rw = fit_joint1(Np, Dp, rw_ts["y"].to_numpy(dtype=float), E_min=1.0, fast=False)
    res_rw = rw_ts["y"].to_numpy(dtype=float) - f1_rw["yhat"]
    sigma_by_w = []
    for w_val in sorted(np.unique(wp).tolist()):
        rw_w = res_rw[wp == w_val]
        sigma_by_w.append((float(w_val), float(max(np.sqrt(np.mean(rw_w ** 2)), 0.004))))
    Npr = Np / float(np.min(Np))
    mu_null_p = f1_rw["yhat"].copy()
    fast_p = Npr ** (-(f1_rw["alpha"] + 0.67))
    true_rms_wmin_p = float(sigma_by_w[0][1])

    return (
        dict(N=N24, D=D24, w=w24, mu_null=mu_null_35, fast=fast_35, cov_blocks=cov_blocks, true_rms_wmin=true_rms_wmin_35),
        dict(N=Np, D=Dp, w=wp, mu_null=mu_null_p, fast=fast_p, sigma_by_w=sigma_by_w, true_rms_wmin=true_rms_wmin_p),
    )


def load_six_real_surfaces(raw_porian: pd.DataFrame) -> list[dict[str, Any]]:
    surfaces = []
    df_owt2 = load_porian_ts(raw_porian, "owt2")
    surfaces.append(dict(
        name="porian_owt2_ts_c0",
        N=df_owt2["N_nonemb"].to_numpy(float),
        D=df_owt2["D"].to_numpy(float),
        y=df_owt2["y"].to_numpy(float),
        clusters=df_owt2["width"].to_numpy(int),
    ))
    df_rw = load_porian_ts(raw_porian, "rw")
    surfaces.append(dict(
        name="porian_rw_ts_c0",
        N=df_rw["N_nonemb"].to_numpy(float),
        D=df_rw["D"].to_numpy(float),
        y=df_rw["y"].to_numpy(float),
        clusters=df_rw["width"].to_numpy(int),
    ))
    ch = cloud_chinchilla()
    surfaces.append(dict(
        name="chinchilla_clean_234_c0",
        N=ch["N_nonemb"].to_numpy(float),
        D=ch["D"].to_numpy(float),
        y=ch["y"].to_numpy(float),
        clusters=ch["size_id"].to_numpy(int),
    ))
    olm = load_openlm_multi_corpus()
    cl_olm = np.array([f"{c}_{int(w)}" for c, w in zip(olm["corpus"], olm["width"])])
    surfaces.append(dict(
        name="openlm_3corpora_c0",
        N=olm["N_nonemb"].to_numpy(float),
        D=olm["D"].to_numpy(float),
        y=olm["y"].to_numpy(float),
        clusters=cl_olm,
    ))
    sh = pd.read_csv(
        HITCH / "colpret_Striped_Hyena_1-11.csv.gz",
        usecols=["model_name", "num_params", "tokens_seen", "loss"],
        low_memory=False,
    ).dropna(subset=["num_params", "tokens_seen", "loss"])
    fin = sh.loc[sh.groupby("model_name")["tokens_seen"].idxmax()].copy().reset_index(drop=True)
    fin = fin[(fin["tokens_seen"] / fin["num_params"]) >= 1.0].copy()
    fin["scale_tag"] = fin["model_name"].apply(lambda s: s.split("_")[1])
    fin = fin.sort_values(["num_params", "tokens_seen"]).reset_index(drop=True)
    surfaces.append(dict(
        name="striped_hyena_26_rep",
        N=fin["num_params"].to_numpy(float),
        D=fin["tokens_seen"].to_numpy(float),
        y=fin["loss"].to_numpy(float),
        clusters=fin["scale_tag"].to_numpy(),
    ))
    records = [json.loads(p.read_text()) for p in sorted((EXP35 / "raw").glob("*/result.json"))]
    cells = []
    for width in sorted({d["job"]["w"] for d in records}):
        group = [d for d in records if d["job"]["w"] == width]
        for budget in (12, 24, 36):
            n0 = float(group[0]["counts"]["N_nonemb"])
            dtok = float(group[0][f"D_r{budget}"])
            ym = float(np.mean([d["evals"][f"r{budget}_cool"] for d in group]))
            cells.append((n0, dtok, ym, int(width)))
    arr = np.array(cells, dtype=float)
    surfaces.append(dict(
        name="exp35_joint_means_c0",
        N=arr[:, 0],
        D=arr[:, 1],
        y=arr[:, 2],
        clusters=arr[:, 3].astype(int),
    ))
    return surfaces


def _init_worker_qos() -> None:
    if sys.platform == "darwin":
        subprocess.run(["taskpolicy", "-B", "-p", str(os.getpid())], capture_output=True)


def _run_resumable_pool(ledger_path: Path, worker_fn, tasks: list[tuple], max_workers: int, label: str, t0: float) -> list[dict[str, Any]]:
    from concurrent.futures import as_completed
    existing = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    done_reps = {r["rep"] for r in existing}
    pending = [t for t in tasks if t[0] not in done_reps]
    if pending:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker_qos) as pool, ledger_path.open("a") as fh:
            futs = [pool.submit(worker_fn, t) for t in pending]
            for fut in as_completed(futs):
                row = fut.result()
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()
                existing.append(row)
                if len(existing) % 25 == 0 or len(existing) == len(tasks):
                    print(f"  [{label}] {len(existing)}/{len(tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)
    return sorted(existing, key=lambda r: r["rep"])


def _sanitize_early_stopped_record(rec: dict[str, Any], subkeys: tuple[str, ...]) -> dict[str, Any]:
    """Ensure early-stopped records at p=11/200=0.055 carry p_val=None + p_val_lower_bound rather than
    masquerading as exact uncensored p-values."""
    out = dict(rec)
    for sk in subkeys:
        cell = dict(out[sk])
        for ak in ("arm0", "arm1", "arm2", "arm3"):
            arm = dict(cell[ak])
            if "p_val_lower_bound" not in arm:
                pv = arm["p_val"]
                if pv is not None and abs(float(pv) - 0.055) < 1e-12 and float(arm["t_obs"]) > 0.0:
                    arm["p_val"] = None
                    arm["p_val_lower_bound"] = 0.055
                    arm["early_stopped_nonrej"] = True
                else:
                    arm["p_val_lower_bound"] = float(pv) if pv is not None else 0.055
                    arm["early_stopped_nonrej"] = False
            cell[ak] = arm
        out[sk] = cell
    return out


def _validate_complete_ledger(rows: list[dict[str, Any]], n_rep: int, label: str) -> list[dict[str, Any]]:
    reps = [int(r["rep"]) for r in rows]
    assert len(reps) == len(set(reps)) == n_rep, f"{label}: expected {n_rep} unique reps, got {len(reps)} ({len(set(reps))} unique)"
    assert set(reps) == set(range(n_rep)), f"{label}: rep IDs must equal 0..{n_rep - 1}"
    return sorted(rows, key=lambda r: int(r["rep"]))


def main(n_rep: int = 200, max_workers: int = 8) -> None:
    t0 = time.monotonic()
    prereg_bytes = (HERE / "PREREG.md").read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    assert prereg_sha == FROZEN_PREREG_SHA256, f"PREREG.md modified from frozen 78efc4b hash! got {prereg_sha}"
    exec_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()

    raw_porian = load_xz_pickle(PORIAN)
    d35, dp = build_dgps(raw_porian)
    dgp_input_sha256 = hashlib.sha256(
        d35["N"].tobytes() + d35["D"].tobytes() + d35["mu_null"].tobytes()
        + dp["N"].tobytes() + dp["D"].tobytes() + dp["mu_null"].tobytes()
    ).hexdigest()
    kkt_max_diff = verify_kkt_parity_against_exp32(d35["N"], d35["D"], d35["mu_null"])
    print(f"[Exp 38] KKT fast-path parity verified (max_diff={kkt_max_diff:.2e}). prereg={FROZEN_PREREG_COMMIT}, exec={exec_commit}...", flush=True)

    summarize_only = "--summarize-only" in sys.argv
    if summarize_only:
        res35 = [
            _sanitize_early_stopped_record(json.loads(line), ("005", "020", "044"))
            for line in (OUT / "dgp35_reps.jsonl").read_text().splitlines()
        ]
        resp = [
            _sanitize_early_stopped_record(json.loads(line), ("cov005", "pow010", "pow015"))
            for line in (OUT / "porian_reps.jsonl").read_text().splitlines()
        ]
        res35 = _validate_complete_ledger(res35, n_rep, "DGP-35")
        resp = _validate_complete_ledger(resp, n_rep, "DGP-Porian")
        (OUT / "dgp35_reps.jsonl").write_text("\n".join(json.dumps(r, allow_nan=False) for r in res35) + "\n")
        (OUT / "porian_reps.jsonl").write_text("\n".join(json.dumps(r, allow_nan=False) for r in resp) + "\n")
    else:
        tasks35 = [(r, d35["N"], d35["D"], d35["w"], d35["mu_null"], d35["fast"], d35["cov_blocks"]) for r in range(n_rep)]
        res35 = _validate_complete_ledger(
            _run_resumable_pool(OUT / "dgp35_reps.jsonl", _worker_dgp35, tasks35, max_workers, "DGP-35", t0),
            n_rep, "DGP-35",
        )
        tasksp = [(r, dp["N"], dp["D"], dp["w"], dp["mu_null"], dp["fast"], dp["sigma_by_w"]) for r in range(n_rep)]
        resp = _validate_complete_ledger(
            _run_resumable_pool(OUT / "porian_reps.jsonl", _worker_porian, tasksp, max_workers, "DGP-Porian", t0),
            n_rep, "DGP-Porian",
        )

    arm_names = {
        "arm0": "Baseline-Exp32 (asym_opt + unres_res + Rad)",
        "arm1": "OptMatch-Unrestricted (sym_opt + unres_res + Rad)",
        "arm2": "Restricted-Rad-WC (sym_opt + res0_null + Rad)",
        "arm3": "Restricted-Webb-WC (sym_opt + res0_null + Webb6)",
    }
    coverage_cells: dict[str, dict[str, Any]] = {}
    for cell_name, rows_src, subkey in [
        ("dgp_porian_d0_0.05", resp, "cov005"),
        ("dgp35_d0_0.05", res35, "005"),
        ("dgp35_d0_0.20", res35, "020"),
        ("dgp35_d0_0.44", res35, "044"),
    ]:
        coverage_cells[cell_name] = {
            ak: summarize_coverage_rate([bool(r[subkey][ak]["reject_h0"]) for r in rows_src])
            for ak in arm_names
        }

    power_cells: dict[str, dict[str, Any]] = {}
    for pcell, subkey in [("dgp_porian_null_vs_d0_0.10", "pow010"), ("dgp_porian_null_vs_d0_0.15", "pow015")]:
        power_cells[pcell] = {
            ak: summarize_power_rate([bool(r[subkey][ak]["reject_h0"]) for r in resp])
            for ak in arm_names
        }

    diffs_35 = [r["020"]["rms_free_wmin"] - r["020"]["rms_res0_wmin"] for r in res35 if r["020"]["active_slow"]]
    ratios_35 = [r["020"]["rms_free_wmin"] / max(r["020"]["rms_res0_wmin"], 1e-12) for r in res35 if r["020"]["active_slow"]]
    diffs_p = [r["cov005"]["rms_free_wmin"] - r["cov005"]["rms_res0_wmin"] for r in resp if r["cov005"]["active_slow"]]
    ratios_p = [r["cov005"]["rms_free_wmin"] / max(r["cov005"]["rms_res0_wmin"], 1e-12) for r in resp if r["cov005"]["active_slow"]]
    pooled_diffs = np.array(diffs_35 + diffs_p, dtype=float)
    w_stat, p_h38_1 = wilcoxon(pooled_diffs, alternative="two-sided")

    arm3_4cell_binom_p = {cn: coverage_cells[cn]["arm3"]["p_binom"] for cn in coverage_cells}
    arm3_4cell_holm = holm_adjust(arm3_4cell_binom_p)
    all4_le_0085 = all(coverage_cells[cn]["arm3"]["pass_le_0085"] for cn in coverage_cells)
    all4_holm_nonrej = all(pv >= 0.05 for pv in arm3_4cell_holm.values())
    pow015_arm3 = power_cells["dgp_porian_null_vs_d0_0.15"]["arm3"]
    power_ge_80 = bool(pow015_arm3["rejections"] >= int(0.80 * n_rep))
    p_h38_2_power = float(pow015_arm3["p_binom"])

    pairs_400 = (
        [(bool(r["cov005"]["arm0"]["reject_h0"]), bool(r["cov005"]["arm3"]["reject_h0"])) for r in resp]
        + [(bool(r["020"]["arm0"]["reject_h0"]), bool(r["020"]["arm3"]["reject_h0"])) for r in res35]
    )
    b_only_arm0 = sum(1 for a0, a3 in pairs_400 if a0 and not a3)
    c_only_arm3 = sum(1 for a0, a3 in pairs_400 if (not a0) and a3)
    both_rej = sum(1 for a0, a3 in pairs_400 if a0 and a3)
    neither_rej = sum(1 for a0, a3 in pairs_400 if (not a0) and (not a3))
    p_h38_3 = mcnemar_exact_two_sided(b_only_arm0, c_only_arm3)

    holm_m3 = holm_adjust({"H38_1": float(p_h38_1), "H38_2": p_h38_2_power, "H38_3": p_h38_3})
    h38_1_pass = bool(np.mean(pooled_diffs) < 0.0 and holm_m3["H38_1"] < 0.05)
    h38_2_pass = bool(all4_le_0085 and all4_holm_nonrej and power_ge_80 and holm_m3["H38_2"] < 0.05)
    h38_3_pass = bool(b_only_arm0 > c_only_arm3 and holm_m3["H38_3"] < 0.05)

    surfaces = load_six_real_surfaces(raw_porian)
    if summarize_only and (OUT / "real_margins_306.jsonl").exists():
        real_rows = [json.loads(line) for line in (OUT / "real_margins_306.jsonl").read_text().splitlines()]
        assert len(real_rows) == 306
    else:
        print(f"[Exp 38] Evaluating Arm 3 across 6 real surfaces x 51 margins = 306 grid cells ({time.monotonic() - t0:.1f}s)...", flush=True)
        real_tasks = [
            (s_idx, s["name"], s["N"], s["D"], s["y"], s["clusters"], k)
            for s_idx, s in enumerate(surfaces)
            for k in range(51)
        ]
        real_rows = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker_qos) as pool:
            for row in pool.map(_worker_real_grid, real_tasks):
                real_rows.append(row)

    real_summary: dict[str, Any] = {}
    for s in surfaces:
        sname = s["name"]
        rr = sorted([r for r in real_rows if r["surface"] == sname], key=lambda r: r["grid_index"])
        by_m = {r["margin"]: r for r in rr}
        binary = invert_test_upper_bound(lambda x, bm=by_m: bm[x], GRID_51)
        bound = binary["delta_inv95"]
        accepted = [r["margin"] for r in rr if not r["reject_h0"]]
        rejected = [r["margin"] for r in rr if r["reject_h0"]]
        reversals = [
            [rr[i - 1]["margin"], rr[i]["margin"]]
            for i in range(1, 51)
            if rr[i - 1]["reject_h0"] and not rr[i]["reject_h0"]
        ]
        real_summary[sname] = dict(
            n_obs=int(len(s["y"])),
            n_clusters=int(len(np.unique(s["clusters"]))),
            n_margins=51,
            binary_bound_cal=float(bound) if np.isfinite(bound) else None,
            gt_grid_max=0.50 if not np.isfinite(bound) else None,
            first_rejected=min(rejected) if rejected else None,
            largest_nonrejected=max(accepted) if accepted else None,
            reject_to_accept_transitions=reversals,
            monotone_decisions=bool(not reversals),
            p_at_000=float(by_m[0.00]["p_val"]),
            p_at_005=float(by_m[0.05]["p_val"]),
            p_at_010=float(by_m[0.10]["p_val"]),
        )

    (OUT / "real_margins_306.jsonl").write_text(
        "\n".join(json.dumps(r, allow_nan=False) for r in real_rows) + "\n"
    )

    summary = dict(
        experiment="38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026",
        prereg_commit=FROZEN_PREREG_COMMIT,
        execution_commit=exec_commit,
        prereg_sha256=prereg_sha,
        dgp_input_sha256=dgp_input_sha256,
        kkt_fast_path_max_rss_diff=kkt_max_diff,
        created_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=float(time.monotonic() - t0),
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            workers=max_workers,
        ),
        n_rep=n_rep,
        bootstrap_draws_sim=199,
        bootstrap_draws_real=250,
        arm_descriptions=arm_names,
        h38_1_leverage_shrinkage=dict(
            dgp35_d0_020_n_active=len(diffs_35),
            dgp35_true_rms_wmin=d35["true_rms_wmin"],
            dgp35_mean_rms_free_wmin=float(np.mean([r["020"]["rms_free_wmin"] for r in res35 if r["020"]["active_slow"]])),
            dgp35_mean_rms_res0_wmin=float(np.mean([r["020"]["rms_res0_wmin"] for r in res35 if r["020"]["active_slow"]])),
            dgp35_mean_ratio_free_over_res0=float(np.mean(ratios_35)),
            dgp35_median_ratio_free_over_res0=float(np.median(ratios_35)),
            porian_d0_005_n_active=len(diffs_p),
            porian_true_rms_wmin=dp["true_rms_wmin"],
            porian_mean_rms_free_wmin=float(np.mean([r["cov005"]["rms_free_wmin"] for r in resp if r["cov005"]["active_slow"]])),
            porian_mean_rms_res0_wmin=float(np.mean([r["cov005"]["rms_res0_wmin"] for r in resp if r["cov005"]["active_slow"]])),
            porian_mean_ratio_free_over_res0=float(np.mean(ratios_p)),
            porian_median_ratio_free_over_res0=float(np.median(ratios_p)),
            pooled_n_active=int(len(pooled_diffs)),
            pooled_mean_diff_free_minus_res0=float(np.mean(pooled_diffs)),
            pooled_frac_free_lt_res0=float(np.mean(pooled_diffs < 0.0)),
            wilcoxon_stat=float(w_stat),
            p_raw=float(p_h38_1),
            p_holm_m3=holm_m3["H38_1"],
            pass_gate=h38_1_pass,
        ),
        coverage_cells=coverage_cells,
        power_cells=power_cells,
        h38_2_calibration_gate=dict(
            all4_cells_le_0085=all4_le_0085,
            arm3_4cell_binom_p_gt_005=arm3_4cell_binom_p,
            arm3_4cell_holm_p=arm3_4cell_holm,
            all4_holm_nonrejecting=all4_holm_nonrej,
            power_d0_015_rate=pow015_arm3["rate"],
            power_d0_015_ge_080=power_ge_80,
            p_power_gt_050_raw=p_h38_2_power,
            p_power_holm_m3=holm_m3["H38_2"],
            pass_gate=h38_2_pass,
        ),
        h38_3_paired_mcnemar_400=dict(
            n_independent_surfaces=len(pairs_400),
            arm0_total_false_rej=int(both_rej + b_only_arm0),
            arm0_false_rej_rate=float((both_rej + b_only_arm0) / len(pairs_400)),
            arm3_total_false_rej=int(both_rej + c_only_arm3),
            arm3_false_rej_rate=float((both_rej + c_only_arm3) / len(pairs_400)),
            both_reject=int(both_rej),
            only_arm0_rejects=int(b_only_arm0),
            only_arm3_rejects=int(c_only_arm3),
            neither_rejects=int(neither_rej),
            p_mcnemar_raw=p_h38_3,
            p_holm_m3=holm_m3["H38_3"],
            pass_gate=h38_3_pass,
        ),
        holm_m3_adjusted_p=holm_m3,
        real_surfaces_restricted_webb_wc=real_summary,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"[Exp 38] COMPLETE in {summary['elapsed_seconds']:.1f}s -> {OUT / 'summary.json'}", flush=True)
    print(json.dumps({
        "H38_1_pass": h38_1_pass,
        "H38_2_pass": h38_2_pass,
        "H38_3_pass": h38_3_pass,
        "arm0_cov": {k: v["arm0"]["coverage_95"] for k, v in coverage_cells.items()},
        "arm1_cov": {k: v["arm1"]["coverage_95"] for k, v in coverage_cells.items()},
        "arm2_cov": {k: v["arm2"]["coverage_95"] for k, v in coverage_cells.items()},
        "arm3_cov": {k: v["arm3"]["coverage_95"] for k, v in coverage_cells.items()},
        "arm3_power_010_015": [
            power_cells["dgp_porian_null_vs_d0_0.10"]["arm3"]["rate"],
            power_cells["dgp_porian_null_vs_d0_0.15"]["arm3"]["rate"],
        ],
        "real_bounds_cal": {k: v["binary_bound_cal"] for k, v in real_summary.items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
