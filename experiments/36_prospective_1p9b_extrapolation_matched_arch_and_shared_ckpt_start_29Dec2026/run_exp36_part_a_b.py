"""Experiment 36 CPU Runner (Pillar 36A & Pillar 36B):
- Pillar 36A: Realistic n_rep=200 Monte Carlo calibration under (1) DGP-35 empirical 3x3
  within-width shared-trunk cross-budget covariance + width heteroskedasticity, and
  (2) DGP-Porian empirical per-width heteroskedastic AR(1) (rho=0.7) noise.
- Pillar 36B: Prospective unseen-scale extrapolation & calibrated LRT / test-inversion bounds:
  (36B-1) OpenLM cosine-cooled grids across 3 open corpora (RefinedWeb, C4, RedPajama)
          from 11M..411M to genuinely unseen 1.40B (open_lm_1b-1.0), comparing c=0 vs c=1.
  (36B-2) StripedHyena gated long-convolution hybrid IsoFLOP ladder (104M..1.90B, 26 runs,
          13 scales): wild-cluster LRT, unanchored bounds, and <=0.66B -> unseen 0.76B..1.90B extrapolation.
  (36B-3) Prospective unseen-scale extrapolation on E5 (Phase-1 w<=320 -> Phase-2 w in {384..704})
          and Porian (rw sweep w<=480 -> completely disjoint tuned w in {640, 832} up to ~901M).

Preregistration frozen on origin/main at commit 18b935f prior to execution.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP24 = ROOT / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
EXP25 = ROOT / "experiments" / "25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026"
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
EXP27 = ROOT / "experiments" / "27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026"
EXP32 = ROOT / "experiments" / "32_unanchored_test_inversion_equivalence_start_27Dec2026"
EXP35 = ROOT / "experiments" / "35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026"
for p in (ROOT, EXP24, EXP25, EXP26, EXP27, EXP32):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib24 import (  # noqa: E402
    PHASE1_WIDTHS,
    PHASE2_WIDTHS,
    N_SCALE,
    _nnls_solve,
    _unpack_cells,
    _vocab_onehot,
    aggregate_cells,
    fit_joint_m1,
    fit_joint_m2,
    fit_joint_m_av,
    fit_m1_1d,
    fit_m_av_1d,
    load_e5_evals,
    predict_joint_m1,
    predict_joint_m_av,
    predict_m1_1d,
    predict_m_av_1d,
    profile_m1_1d,
)
from lib27 import (  # noqa: E402
    fit_m_asym,
    fit_m_base,
    load_disjoint_tuned_baseline,
    load_sweep_and_meta,
    predict_m_asym,
    predict_m_base,
)
from part_b_crosscorpus import PORIAN, fit_joint1, fit_joint2, load_porian_ts, wild_cluster_lrt  # noqa: E402
from py_src.safe_pickle import load_xz_pickle  # noqa: E402
from run_exp32 import invert_test_upper_bound, test_h0_joint  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
HITCH = ROOT / "data" / "data_hitchhikers_guide"
OPENLM_VOCAB = 50432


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


def exact_sign_flip_p(diffs: np.ndarray, n_mc: int = 200_000, seed: int = 3600) -> float:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    obs = abs(float(np.mean(d)))
    if obs <= 1e-15:
        return 1.0
    if n <= 21:
        # Vectorized chunked exact enumeration over 2^n states
        total = 1 << n
        chunk = 1 << min(n, 16)
        ge = 0
        bits = np.arange(n, dtype=np.int64)
        for s in range(0, total, chunk):
            e = min(total, s + chunk)
            masks = np.arange(s, e, dtype=np.int64)[:, None]
            signs = np.where(((masks >> bits[None, :]) & 1) == 1, 1.0, -1.0)
            means = np.abs(signs @ d) / n
            ge += int(np.sum(means >= obs - 1e-12))
        return float(ge / total)
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(n_mc, n))
    ge = int(np.sum(np.abs(s @ d) / n >= obs - 1e-12))
    return float((ge + 1) / (n_mc + 1))


def iid_wild_lrt(N: np.ndarray, D: np.ndarray, y: np.ndarray, E_min: float = 1.0, B: int = 199, seed: int = 36) -> dict[str, Any]:
    """Unclustered i.i.d. Rademacher wild-bootstrap nested LRT (comparator to whole-width wild-cluster LRT)."""
    f1 = fit_joint1(N, D, y, E_min=E_min, fast=True)
    f2 = fit_joint2(N, D, y, f1, E_min=E_min, fast=True)
    npts = len(y)
    t_obs = npts * math.log(max(f1["rss"], 1e-30) / max(f2["rss"], 1e-30))
    if t_obs < 1e-6 and f2["B"] <= 1e-12:
        return dict(T_obs=0.0, p_val=1.0, detect=False)
    resid = (y - f1["yhat"]) * math.sqrt(npts / max(npts - 5.0, 1.0))
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=npts)
        yb = f1["yhat"] + resid * w
        b1 = fit_joint1(N, D, yb, E_min=E_min, fast=True)
        b2 = fit_joint2(N, D, yb, b1, E_min=E_min, fast=True)
        tb = npts * math.log(max(b1["rss"], 1e-30) / max(b2["rss"], 1e-30))
        if tb >= t_obs - 1e-9:
            k += 1
    p = (1 + k) / (B + 1)
    return dict(T_obs=float(t_obs), p_val=float(p), detect=bool(p <= 0.05))


def _worker_dgp35_rep(args: tuple) -> dict[str, bool]:
    rep, N24, D24, w24, mu_null, fast_unit, cov_blocks = args
    rng = np.random.default_rng(20263600 + rep)
    eps = np.concatenate([rng.multivariate_normal(np.zeros(3), cov) for cov in cov_blocks])

    # 1. Null LRT at Delta_true = 0
    y0 = mu_null + eps
    r_cl = wild_cluster_lrt(N24, D24, y0, w24, E_min=1.0, B=199, seed=10000 + rep)
    p_cl_tol = 1.0 if (r_cl["T_obs"] < 1e-6 and r_cl["f2"]["B"] <= 1e-12) else r_cl["p_val"]
    r_iid = iid_wild_lrt(N24, D24, y0, E_min=1.0, B=199, seed=20000 + rep)

    # 2. Exact-margin test inversion at Delta_0 in {0.05, 0.20, 0.44}
    out: dict[str, bool] = dict(
        null_lrt_cl_rej=bool(p_cl_tol <= 0.05),
        null_lrt_iid_rej=bool(r_iid["p_val"] <= 0.05),
    )
    for tag, d0 in [("005", 0.05), ("020", 0.20), ("044", 0.44)]:
        yd = mu_null + d0 * fast_unit + eps
        tc = test_h0_joint(N24, D24, yd, clusters=w24, delta=0.67, delta0=d0, B=199, seed=30000 + 3 * rep, E_min=1.0)
        ti = test_h0_joint(N24, D24, yd, clusters=None, delta=0.67, delta0=d0, B=199, seed=40000 + 3 * rep, E_min=1.0)
        out[f"inv_cl_rej_{tag}"] = bool(tc["reject_h0"])
        out[f"inv_iid_rej_{tag}"] = bool(ti["reject_h0"])
    return out


def _worker_porian_rep(args: tuple) -> dict[str, bool]:
    rep, Np, Dp, wp, mu_null, fast_unit, sigma_by_w = args
    rng = np.random.default_rng(20263800 + rep)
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

    y0 = mu_null + eps
    r_cl = wild_cluster_lrt(Np, Dp, y0, wp, E_min=1.0, B=199, seed=50000 + rep)
    p_cl_tol = 1.0 if (r_cl["T_obs"] < 1e-6 and r_cl["f2"]["B"] <= 1e-12) else r_cl["p_val"]
    r_iid = iid_wild_lrt(Np, Dp, y0, E_min=1.0, B=199, seed=60000 + rep)

    y005 = mu_null + 0.05 * fast_unit + eps
    tc = test_h0_joint(Np, Dp, y005, clusters=wp, delta=0.67, delta0=0.05, B=199, seed=70000 + rep, E_min=1.0)
    ti = test_h0_joint(Np, Dp, y005, clusters=None, delta=0.67, delta0=0.05, B=199, seed=80000 + rep, E_min=1.0)
    return dict(
        null_lrt_cl_rej=bool(p_cl_tol <= 0.05),
        null_lrt_iid_rej=bool(r_iid["p_val"] <= 0.05),
        inv005_cl_rej=bool(tc["reject_h0"]),
        inv005_iid_rej=bool(ti["reject_h0"]),
    )


def run_pillar_36a(raw_porian: pd.DataFrame, n_rep: int = 200, max_workers: int = 6) -> dict[str, Any]:
    from scipy.stats import binomtest

    # 1. Build empirical 3x3 per-width covariance Sigma_w from Exp 35 raw runs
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
    cov_blocks = []
    corr_offdiag = []
    N24_list, D24_list, w24_list = [], [], []
    for w in widths35:
        gw = df35[df35["w"] == w].sort_values("seed")
        Y = gw[["y12", "y24", "y36"]].to_numpy(dtype=float)  # (5, 3)
        S_w = np.cov(Y, rowvar=False, ddof=1)
        Sigma_mean_w = S_w / 5.0 + 1e-10 * np.eye(3)
        cov_blocks.append(Sigma_mean_w)
        cmat = np.corrcoef(Y, rowvar=False)
        corr_offdiag.extend([float(cmat[0, 1]), float(cmat[1, 2]), float(cmat[0, 2])])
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

    # 2. Build empirical heteroskedastic AR(1) DGP on Porian rw TS
    rw_ts = load_porian_ts(raw_porian, "rw")
    Np = rw_ts["N_nonemb"].values
    Dp = rw_ts["D"].values
    wp = rw_ts["width"].values
    f1_rw = fit_joint1(Np, Dp, rw_ts["y"].values, E_min=1.0, fast=False)
    res_rw = rw_ts["y"].values - f1_rw["yhat"]
    sigma_by_w = []
    for w_val in sorted(np.unique(wp).tolist()):
        rw_w = res_rw[wp == w_val]
        sd_w = float(max(np.sqrt(np.mean(rw_w ** 2)), 0.004))
        sigma_by_w.append((float(w_val), sd_w))
    Npr = Np / float(np.min(Np))
    mu_null_p = f1_rw["yhat"].copy()
    fast_p = Npr ** (-(f1_rw["alpha"] + 0.67))

    print(f"[Pillar 36A] Launching n_rep={n_rep} parallel calibration on DGP-35 & DGP-Porian (workers={max_workers})...", flush=True)
    res35, resp = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for i, r in enumerate(ex.map(_worker_dgp35_rep, [(r, N24, D24, w24, mu_null_35, fast_35, cov_blocks) for r in range(n_rep)]), 1):
            res35.append(r)
            if i % 40 == 0:
                print(f"  [36A DGP-35] {i}/{n_rep} done", flush=True)
        for i, r in enumerate(ex.map(_worker_porian_rep, [(r, Np, Dp, wp, mu_null_p, fast_p, sigma_by_w) for r in range(n_rep)]), 1):
            resp.append(r)
            if i % 40 == 0:
                print(f"  [36A DGP-Porian] {i}/{n_rep} done", flush=True)

    def summarize_rate(flags: list[bool]) -> dict[str, Any]:
        k = int(sum(flags))
        bt = binomtest(k, n_rep, p=0.05, alternative="greater")
        ci = bt.proportion_ci(confidence_level=0.95, method="exact")
        return dict(
            rejections=k,
            n_rep=n_rep,
            rate=float(k / n_rep),
            coverage_95=float(1.0 - k / n_rep),
            binom_ci95=[float(ci.low), float(ci.high)],
            p_one_sided_gt_005=float(bt.pvalue),
            pass_le_0085=bool(k <= int(math.floor(0.085 * n_rep))),
        )

    d35_summary = {
        k: summarize_rate([r[k] for r in res35])
        for k in ["null_lrt_cl_rej", "null_lrt_iid_rej", "inv_cl_rej_005", "inv_iid_rej_005", "inv_cl_rej_020", "inv_iid_rej_020", "inv_cl_rej_044", "inv_iid_rej_044"]
    }
    dp_summary = {
        k: summarize_rate([r[k] for r in resp])
        for k in ["null_lrt_cl_rej", "null_lrt_iid_rej", "inv005_cl_rej", "inv005_iid_rej"]
    }

    return dict(
        n_rep=n_rep,
        dgp35_mean_within_seed_cross_budget_corr=float(np.mean(corr_offdiag)),
        dgp35_min_max_cross_budget_corr=[float(np.min(corr_offdiag)), float(np.max(corr_offdiag))],
        dgp35=d35_summary,
        dgp_porian_rw_hetero_ar1_rho07=dp_summary,
        H36A_1_null_lrt_pass=bool(d35_summary["null_lrt_cl_rej"]["pass_le_0085"] and dp_summary["null_lrt_cl_rej"]["pass_le_0085"]),
        H36A_2_test_inv_pass=bool(
            dp_summary["inv005_cl_rej"]["pass_le_0085"]
            and d35_summary["inv_cl_rej_005"]["pass_le_0085"]
            and d35_summary["inv_cl_rej_020"]["pass_le_0085"]
            and d35_summary["inv_cl_rej_044"]["pass_le_0085"]
        ),
    )


def parse_openlm_arch(model_name: str, num_params_rep: float) -> dict[str, float]:
    if "open_lm_1b" in model_name:
        d, l = 2048, 24
    else:
        m = re.search(r"d=(\d+)_l=(\d+)", model_name)
        assert m is not None, f"Cannot parse OpenLM (d, l) from {model_name}"
        d, l = int(m.group(1)), int(m.group(2))
    h256 = 256 * ((int(8 * d / 3) + 255) // 256)
    n0 = float(l * (4 * d * d + 3 * d * h256))
    n_emb = float(2 * OPENLM_VOCAB * d)
    n1_exact = n0 + n_emb
    return dict(width=float(d), depth=float(l), N_nonemb=n0, N_emb=n_emb, N_total_exact=n1_exact, N_reported=float(num_params_rep))


def load_openlm_multi_corpus() -> pd.DataFrame:
    cols = ["model_name", "data", "num_params", "tokens_seen", "checkpoint", "openLM_loss"]
    frames = [pd.read_csv(HITCH / "colpret_overtrain.csv.gz", usecols=cols, low_memory=False)]
    for fn in ["colpret_overtrain-RefinedWeb.csv.gz", "colpret_overtrain-C4.csv.gz", "colpret_overtrain-RedPajama.csv.gz"]:
        frames.append(pd.read_csv(HITCH / fn, usecols=cols, low_memory=False))
    all_df = pd.concat(frames, ignore_index=True)
    ck = all_df[all_df["checkpoint"].notna() & all_df["openLM_loss"].notna()].copy()
    ck = ck.drop_duplicates(subset=["model_name"]).reset_index(drop=True)

    rows = []
    for _, r in ck.iterrows():
        mn = str(r["model_name"])
        if mn.startswith("rw_"):
            corpus = "RefinedWeb"
        elif mn.startswith("c4_"):
            corpus = "C4"
        elif mn.startswith("rpj-"):
            corpus = "RedPajama"
        else:
            corpus = str(r["data"])
        arch = parse_openlm_arch(mn, float(r["num_params"]))
        D = float(r["tokens_seen"])
        if D / arch["N_reported"] < 1.0:
            continue
        rows.append(dict(
            corpus=corpus,
            model_name=mn,
            D=D,
            y=float(r["openLM_loss"]),
            ratio_D_over_Nrep=float(D / arch["N_reported"]),
            ratio_D_over_N0=float(D / arch["N_nonemb"]),
            **arch,
        ))
    return pd.DataFrame(rows).sort_values(["corpus", "N_reported", "D"]).reset_index(drop=True)


def pred_joint1(f: dict[str, Any], N: np.ndarray, D: np.ndarray) -> np.ndarray:
    return f["E"] + f["A"] * ((N / 1e6) ** (-f["alpha"])) + f["G"] * ((D / 1e9) ** (-f["gamma"]))


def pred_joint2(f: dict[str, Any], N: np.ndarray, D: np.ndarray) -> np.ndarray:
    n = N / 1e6
    return f["E"] + f["A"] * (n ** (-f["alpha"])) + f["B"] * (n ** (-(f["alpha"] + f["delta"]))) + f["G"] * ((D / 1e9) ** (-f["gamma"]))


def _sanitize_inv(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    if "delta_inv95" in out and (out["delta_inv95"] is None or not math.isfinite(float(out["delta_inv95"]))):
        out["delta_inv95"] = None
    return out


def fit_m_base_huber(df: pd.DataFrame, count_col: str, f_scale: float = 0.05) -> dict[str, Any]:
    """Common-Huber 3-parameter M_base comparator matching M_asym's Huber loss (f_scale=0.05)."""
    from scipy.optimize import least_squares
    N = df[count_col].values / 1e6
    yv = df["y"].values.astype(float)

    def resid(p):
        E, A, alpha = p
        return (E + A * (N ** (-alpha))) - yv

    best = None
    for x0 in ([1.8, 3.0, 0.25], [2.2, 2.5, 0.15], [1.0, 4.0, 0.10]):
        r = least_squares(resid, x0=x0, bounds=([0.0, 0.0, 0.02], [10.0, 50.0, 2.0]), loss="huber", f_scale=f_scale, max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    E, A, alpha = [float(x) for x in best.x]
    yhat = E + A * (N ** (-alpha))
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    return dict(E=E, A=A, alpha=alpha, rmse=rmse, count_col=count_col, loss="huber", f_scale=f_scale, k=3)


def fit_m2_1d_e5(cells: list[dict[str, Any]], c: float = 1.0) -> dict[str, Any]:
    """1D two-term comparator M2(c): L = E_V + A * N_c^(-alpha) + B * N_c^(-(alpha+delta))."""
    from scipy.optimize import minimize
    nonemb, emb, _, Vs, _, y = _unpack_cells(cells)
    Vmat, uV = _vocab_onehot(Vs)
    N = (nonemb + c * emb) / N_SCALE

    def eval_ad(al: float, dl: float) -> float:
        if not (0.015 <= al <= 2.5 and 0.15 <= dl <= 4.0):
            return 1e18
        X = np.column_stack([Vmat, N ** (-al), N ** (-(al + dl))])
        _, rss, _ = _nnls_solve(X, y)
        return rss

    cand = sorted([(eval_ad(a, d), a, d) for a in (0.05, 0.15, 0.30, 0.55) for d in (0.35, 0.8, 1.8, 3.5)], key=lambda t: t[0])
    best_r, best_a, best_d = cand[0]
    for _, a0, d0 in cand[:3]:
        res = minimize(lambda p: eval_ad(float(p[0]), float(p[1])), [a0, d0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
        if res.fun < best_r:
            best_r, best_a, best_d = float(res.fun), float(res.x[0]), float(res.x[1])
    X = np.column_stack([Vmat, N ** (-best_a), N ** (-(best_a + best_d))])
    coef, rss, yhat = _nnls_solve(X, y)
    return dict(c=float(c), alpha=best_a, delta=best_d, beta=best_a + best_d, E={v: float(coef[i]) for i, v in enumerate(uV)}, A=float(coef[-2]), B=float(coef[-1]), rss=rss, rmse=math.sqrt(rss / len(y)), yhat=yhat)


def predict_m2_1d_e5(fit: dict[str, Any], cells: list[dict[str, Any]]) -> np.ndarray:
    nonemb, emb, _, Vs, _, _ = _unpack_cells(cells)
    N = (nonemb + fit["c"] * emb) / N_SCALE
    E = np.array([fit["E"][int(v)] for v in Vs])
    return E + fit["A"] * (N ** (-fit["alpha"])) + fit["B"] * (N ** (-fit["beta"]))


def eval_openlm_extrapolation(df_all: pd.DataFrame) -> dict[str, Any]:
    grid_inv = [round(0.01 * k, 2) for k in range(1, 51)]
    per_corpus: dict[str, Any] = {}
    split_a_err_c0, split_a_err_c1, split_a_err_c1_2t, split_a_err_rep = [], [], [], []
    split_b_err_c0, split_b_err_c1, split_b_err_c1_2t, split_b_err_rep = [], [], [], []

    for corpus in ("RefinedWeb", "C4", "RedPajama"):
        sub = df_all[df_all["corpus"] == corpus].sort_values(["N_reported", "D"]).reset_index(drop=True)
        # 1. Whole-scale wild-cluster LRT & unanchored test-inversion bound at c=0 vs c=1 (G=5 scales)
        lrt_c0 = wild_cluster_lrt(sub["N_nonemb"].values, sub["D"].values, sub["y"].values, sub["width"].values, E_min=1.0, B=299, seed=3610)
        lrt_c0["p_val_tol_guarded"] = 1.0 if (lrt_c0["T_obs"] < 1e-6 and lrt_c0["f2"]["B"] <= 1e-12) else lrt_c0["p_val"]
        lrt_c0_e0 = wild_cluster_lrt(sub["N_nonemb"].values, sub["D"].values, sub["y"].values, sub["width"].values, E_min=0.0, B=299, seed=3613)
        lrt_c0_e0["p_val_tol_guarded"] = 1.0 if (lrt_c0_e0["T_obs"] < 1e-6 and lrt_c0_e0["f2"]["B"] <= 1e-12) else lrt_c0_e0["p_val"]
        lrt_c1 = wild_cluster_lrt(sub["N_total_exact"].values, sub["D"].values, sub["y"].values, sub["width"].values, E_min=1.0, B=299, seed=3611)
        lrt_rep = wild_cluster_lrt(sub["N_reported"].values, sub["D"].values, sub["y"].values, sub["width"].values, E_min=1.0, B=299, seed=3612)
        inv_c0_cl = _sanitize_inv(invert_test_upper_bound(
            lambda d0, sub=sub: test_h0_joint(sub["N_nonemb"].values, sub["D"].values, sub["y"].values, clusters=sub["width"].values, delta=0.67, delta0=d0, B=250, seed=3615, E_min=1.0),
            grid_inv,
        ))
        inv_c0_iid = _sanitize_inv(invert_test_upper_bound(
            lambda d0, sub=sub: test_h0_joint(sub["N_nonemb"].values, sub["D"].values, sub["y"].values, clusters=None, delta=0.67, delta0=d0, B=250, seed=3616, E_min=1.0),
            grid_inv,
        ))

        # 2. Split A: Train <= 154M (11M, 79M, 154M) -> Predict Unseen 411M + 1.40B
        splits_out = {}
        for sname, max_train_rep in [("splitA_le154M_to_411M_1p4B", 160e6), ("splitB_le411M_to_1p4B", 420e6)]:
            tr = sub[sub["N_reported"] <= max_train_rep]
            te = sub[sub["N_reported"] > max_train_rep]
            f1_c0 = fit_joint1(tr["N_nonemb"].values, tr["D"].values, tr["y"].values, E_min=1.0, fast=False)
            f2_c0 = fit_joint2(tr["N_nonemb"].values, tr["D"].values, tr["y"].values, f1_c0, E_min=1.0, fast=False)
            f1_c1 = fit_joint1(tr["N_total_exact"].values, tr["D"].values, tr["y"].values, E_min=1.0, fast=False)
            f2_c1 = fit_joint2(tr["N_total_exact"].values, tr["D"].values, tr["y"].values, f1_c1, E_min=1.0, fast=False)
            f1_rep = fit_joint1(tr["N_reported"].values, tr["D"].values, tr["y"].values, E_min=1.0, fast=False)

            e_1c0 = te["y"].values - pred_joint1(f1_c0, te["N_nonemb"].values, te["D"].values)
            e_2c0 = te["y"].values - pred_joint2(f2_c0, te["N_nonemb"].values, te["D"].values)
            e_1c1 = te["y"].values - pred_joint1(f1_c1, te["N_total_exact"].values, te["D"].values)
            e_2c1 = te["y"].values - pred_joint2(f2_c1, te["N_total_exact"].values, te["D"].values)
            e_1rep = te["y"].values - pred_joint1(f1_rep, te["N_reported"].values, te["D"].values)

            if sname.startswith("splitA"):
                split_a_err_c0.extend(e_1c0.tolist())
                split_a_err_c1.extend(e_1c1.tolist())
                split_a_err_c1_2t.extend(e_2c1.tolist())
                split_a_err_rep.extend(e_1rep.tolist())
            else:
                split_b_err_c0.extend(e_1c0.tolist())
                split_b_err_c1.extend(e_1c1.tolist())
                split_b_err_c1_2t.extend(e_2c1.tolist())
                split_b_err_rep.extend(e_1rep.tolist())

            f1_c0_e0 = fit_joint1(tr["N_nonemb"].values, tr["D"].values, tr["y"].values, E_min=0.0, fast=False)
            f1_c1_e0 = fit_joint1(tr["N_total_exact"].values, tr["D"].values, tr["y"].values, E_min=0.0, fast=False)
            e_1c0_e0 = te["y"].values - pred_joint1(f1_c0_e0, te["N_nonemb"].values, te["D"].values)
            e_1c1_e0 = te["y"].values - pred_joint1(f1_c1_e0, te["N_total_exact"].values, te["D"].values)

            splits_out[sname] = dict(
                n_train=int(len(tr)),
                n_test=int(len(te)),
                rmse_1term_c0=math.sqrt(float(np.mean(e_1c0 ** 2))),
                rmse_2term_c0=math.sqrt(float(np.mean(e_2c0 ** 2))),
                rmse_1term_c1_exact=math.sqrt(float(np.mean(e_1c1 ** 2))),
                rmse_2term_c1_exact=math.sqrt(float(np.mean(e_2c1 ** 2))),
                rmse_1term_c1_reported=math.sqrt(float(np.mean(e_1rep ** 2))),
                rmse_1term_c0_Emin0=math.sqrt(float(np.mean(e_1c0_e0 ** 2))),
                rmse_1term_c1_exact_Emin0=math.sqrt(float(np.mean(e_1c1_e0 ** 2))),
                mean_bias_1term_c0=float(np.mean(e_1c0)),
                mean_bias_1term_c1_exact=float(np.mean(e_1c1)),
                ratio_c1_over_c0_rmse=math.sqrt(float(np.mean(e_1c1 ** 2))) / max(math.sqrt(float(np.mean(e_1c0 ** 2))), 1e-12),
            )

        per_corpus[corpus] = dict(
            n_checkpoints=int(len(sub)),
            n_scales=int(sub["width"].nunique()),
            lrt_c0=dict(T_obs=lrt_c0["T_obs"], p_raw=lrt_c0["p_val"], p_tol=lrt_c0["p_val_tol_guarded"], B2=lrt_c0["f2"]["B"]),
            lrt_c0_Emin0=dict(T_obs=lrt_c0_e0["T_obs"], p_raw=lrt_c0_e0["p_val"], p_tol=lrt_c0_e0["p_val_tol_guarded"], B2=lrt_c0_e0["f2"]["B"]),
            lrt_c1_exact=dict(T_obs=lrt_c1["T_obs"], p_val=lrt_c1["p_val"], B2=lrt_c1["f2"]["B"]),
            lrt_c1_reported=dict(T_obs=lrt_rep["T_obs"], p_val=lrt_rep["p_val"], B2=lrt_rep["f2"]["B"]),
            unanchored_bound_c0_delta067=dict(width_cluster=inv_c0_cl, iid=inv_c0_iid),
            prospective_splits=splits_out,
        )

    sa_c0, sa_c1, sa_2c1, sa_rep = map(np.array, (split_a_err_c0, split_a_err_c1, split_a_err_c1_2t, split_a_err_rep))
    sb_c0, sb_c1, sb_2c1, sb_rep = map(np.array, (split_b_err_c0, split_b_err_c1, split_b_err_c1_2t, split_b_err_rep))
    p_sa = exact_sign_flip_p((sa_c0 ** 2) - (sa_c1 ** 2))
    p_sb = exact_sign_flip_p((sb_c0 ** 2) - (sb_c1 ** 2))

    return dict(
        n_total_checkpoints=int(len(df_all)),
        N0_span=float(df_all["N_nonemb"].max() / df_all["N_nonemb"].min()),
        per_corpus=per_corpus,
        pooled_3corpora_splitA_le154M_to_411M_1p4B=dict(
            n_test=int(len(sa_c0)),
            rmse_1term_c0=math.sqrt(float(np.mean(sa_c0 ** 2))),
            rmse_1term_c1_exact=math.sqrt(float(np.mean(sa_c1 ** 2))),
            rmse_2term_c1_exact=math.sqrt(float(np.mean(sa_2c1 ** 2))),
            rmse_1term_c1_reported=math.sqrt(float(np.mean(sa_rep ** 2))),
            ratio_c1_over_c0=math.sqrt(float(np.mean(sa_c1 ** 2))) / max(math.sqrt(float(np.mean(sa_c0 ** 2))), 1e-12),
            n_c0_beats_c1_sqerr=int(np.sum((sa_c0 ** 2) < (sa_c1 ** 2))),
            p_signflip_sqerr_c0_vs_c1=p_sa,
        ),
        pooled_3corpora_splitB_le411M_to_1p4B=dict(
            n_test=int(len(sb_c0)),
            rmse_1term_c0=math.sqrt(float(np.mean(sb_c0 ** 2))),
            rmse_1term_c1_exact=math.sqrt(float(np.mean(sb_c1 ** 2))),
            rmse_2term_c1_exact=math.sqrt(float(np.mean(sb_2c1 ** 2))),
            rmse_1term_c1_reported=math.sqrt(float(np.mean(sb_rep ** 2))),
            ratio_c1_over_c0=math.sqrt(float(np.mean(sb_c1 ** 2))) / max(math.sqrt(float(np.mean(sb_c0 ** 2))), 1e-12),
            n_c0_beats_c1_sqerr=int(np.sum((sb_c0 ** 2) < (sb_c1 ** 2))),
            p_signflip_sqerr_c0_vs_c1=p_sb,
        ),
    )


def eval_striped_hyena() -> dict[str, Any]:
    sh = pd.read_csv(
        HITCH / "colpret_Striped_Hyena_1-11.csv.gz",
        usecols=["model_name", "num_params", "tokens_seen", "loss"],
        low_memory=False,
    )
    sh = sh.dropna(subset=["num_params", "tokens_seen", "loss"])
    idx = sh.groupby("model_name")["tokens_seen"].idxmax()
    fin = sh.loc[idx].copy().reset_index(drop=True)
    fin["ratio"] = fin["tokens_seen"] / fin["num_params"]
    fin = fin[fin["ratio"] >= 1.0].copy()
    fin["scale_tag"] = fin["model_name"].apply(lambda s: s.split("_")[1])
    fin = fin.sort_values(["num_params", "tokens_seen"]).reset_index(drop=True)

    N = fin["num_params"].values.astype(float)
    D = fin["tokens_seen"].values.astype(float)
    y = fin["loss"].values.astype(float)
    cl = fin["scale_tag"].values

    lrt_e1 = wild_cluster_lrt(N, D, y, cl, E_min=1.0, B=499, seed=3620)
    lrt_e1["p_val_tol_guarded"] = 1.0 if (lrt_e1["T_obs"] < 1e-6 and lrt_e1["f2"]["B"] <= 1e-12) else lrt_e1["p_val"]
    lrt_e0 = wild_cluster_lrt(N, D, y, cl, E_min=0.0, B=499, seed=3621)
    lrt_e0["p_val_tol_guarded"] = 1.0 if (lrt_e0["T_obs"] < 1e-6 and lrt_e0["f2"]["B"] <= 1e-12) else lrt_e0["p_val"]

    grid_inv = [round(0.01 * k, 2) for k in range(1, 51)]
    inv_cl = _sanitize_inv(invert_test_upper_bound(
        lambda d0: test_h0_joint(N, D, y, clusters=cl, delta=0.67, delta0=d0, B=250, seed=3622, E_min=1.0),
        grid_inv,
    ))
    inv_iid = _sanitize_inv(invert_test_upper_bound(
        lambda d0: test_h0_joint(N, D, y, clusters=None, delta=0.67, delta0=d0, B=250, seed=3623, E_min=1.0),
        grid_inv,
    ))
    inv_cl_e0 = _sanitize_inv(invert_test_upper_bound(
        lambda d0: test_h0_joint(N, D, y, clusters=cl, delta=0.67, delta0=d0, B=250, seed=3624, E_min=0.0),
        grid_inv,
    ))

    # Prospective small-to-billion extrapolation: Train <= 0.66B (18 runs, 9 scales) -> Test >= 0.75B (8 runs: 0.76B, 1.03B, 1.16B, 1.90B)
    tr = fin[fin["num_params"] <= 0.66e9]
    te = fin[fin["num_params"] > 0.66e9]
    f1_tr = fit_joint1(tr["num_params"].values, tr["tokens_seen"].values, tr["loss"].values, E_min=1.0, fast=False)
    f2_tr = fit_joint2(tr["num_params"].values, tr["tokens_seen"].values, tr["loss"].values, f1_tr, E_min=1.0, fast=False)
    e1 = te["loss"].values - pred_joint1(f1_tr, te["num_params"].values, te["tokens_seen"].values)
    e2 = te["loss"].values - pred_joint2(f2_tr, te["num_params"].values, te["tokens_seen"].values)
    p_1vs2 = exact_sign_flip_p((e1 ** 2) - (e2 ** 2))

    f1_tr_e0 = fit_joint1(tr["num_params"].values, tr["tokens_seen"].values, tr["loss"].values, E_min=0.0, fast=False)
    f2_tr_e0 = fit_joint2(tr["num_params"].values, tr["tokens_seen"].values, tr["loss"].values, f1_tr_e0, E_min=0.0, fast=False)
    e1_e0 = te["loss"].values - pred_joint1(f1_tr_e0, te["num_params"].values, te["tokens_seen"].values)
    e2_e0 = te["loss"].values - pred_joint2(f2_tr_e0, te["num_params"].values, te["tokens_seen"].values)

    return dict(
        n_runs=int(len(fin)),
        n_scales=int(fin["scale_tag"].nunique()),
        param_min_M=float(N.min() / 1e6),
        param_max_B=float(N.max() / 1e9),
        param_span=float(N.max() / N.min()),
        min_D_over_N=float(fin["ratio"].min()),
        wild_cluster_lrt_Emin1=dict(
            T_obs=lrt_e1["T_obs"], p_raw=lrt_e1["p_val"], p_tol=lrt_e1["p_val_tol_guarded"],
            alpha1=lrt_e1["f1"]["alpha"], gamma1=lrt_e1["f1"]["gamma"], E1=lrt_e1["f1"]["E"],
            rmse1=math.sqrt(lrt_e1["f1"]["rss"] / len(fin)), B2=lrt_e1["f2"]["B"],
        ),
        wild_cluster_lrt_Emin0=dict(
            T_obs=lrt_e0["T_obs"], p_raw=lrt_e0["p_val"], p_tol=lrt_e0["p_val_tol_guarded"], B2=lrt_e0["f2"]["B"]
        ),
        unanchored_bound_delta067_Emin1=dict(scale_cluster=inv_cl, iid=inv_iid),
        unanchored_bound_delta067_Emin0=dict(scale_cluster=inv_cl_e0),
        prospective_le066B_to_076B_190B=dict(
            n_train=int(len(tr)),
            n_test=int(len(te)),
            rmse_1term=math.sqrt(float(np.mean(e1 ** 2))),
            rmse_2term=math.sqrt(float(np.mean(e2 ** 2))),
            rmse_1term_Emin0=math.sqrt(float(np.mean(e1_e0 ** 2))),
            rmse_2term_Emin0=math.sqrt(float(np.mean(e2_e0 ** 2))),
            mean_bias_1term=float(np.mean(e1)),
            mean_bias_2term=float(np.mean(e2)),
            train_B2_hat=float(f2_tr["B"]),
            p_signflip_sqerr_1_vs_2=p_1vs2,
        ),
    )


def eval_e5_and_porian_prospective(raw_porian: pd.DataFrame) -> dict[str, Any]:
    # 1. E5 strictly prospective Phase-1 (w in 128..320) -> Phase-2 (w in 384..704, untied-50k & tied-8k)
    rows_e5 = load_e5_evals()
    e5_out: dict[str, Any] = {}
    for label, kinds, tpps in [("cool20", ["cool@20"], [20.0]), ("const20", ["const"], [20.0])]:
        # Registered 4-arm (V in {8192, 50432}, 20 -> 10 cells) + 1D 2-term M2(c=1) comparator
        tr_20 = aggregate_cells(rows_e5, kinds=kinds, tpps=tpps, widths=PHASE1_WIDTHS, vocabs=(8192, 50432))
        te_10 = aggregate_cells(rows_e5, kinds=kinds, tpps=tpps, widths=PHASE2_WIDTHS, vocabs=(8192, 50432))
        assert len(tr_20) == 20 and len(te_10) == 10, f"Expected 20->10 registered E5 cells, got {len(tr_20)}->{len(te_10)}"
        y_te10 = np.array([c["y"] for c in te_10], dtype=float)
        f20_mav = fit_m_av_1d(tr_20)
        f20_c0 = fit_m1_1d(tr_20, 0.0)
        f20_cp = profile_m1_1d(tr_20)
        f20_c1 = fit_m1_1d(tr_20, 1.0)
        f20_m2_c1 = fit_m2_1d_e5(tr_20, 1.0)

        # Exploratory 6-arm Phase-1 (all 3 vocabs, 30 -> 10 cells)
        tr_cells = aggregate_cells(rows_e5, kinds=kinds, tpps=tpps, widths=PHASE1_WIDTHS)
        te_cells = aggregate_cells(rows_e5, kinds=kinds, tpps=tpps, widths=PHASE2_WIDTHS)
        assert len(tr_cells) == 30 and len(te_cells) == 10
        y_te = np.array([c["y"] for c in te_cells], dtype=float)
        f_mav = fit_m_av_1d(tr_cells)
        f_m1_c0 = fit_m1_1d(tr_cells, 0.0)
        f_m1_cp = profile_m1_1d(tr_cells)
        f_m1_c1 = fit_m1_1d(tr_cells, 1.0)
        f_m2_c1 = fit_m2_1d_e5(tr_cells, 1.0)

        e5_out[label] = dict(
            registered_4arm_20_to_10=dict(
                n_train_cells=len(tr_20),
                n_test_cells=len(te_10),
                c_hat_phase1=float(f20_cp["c"]),
                rmse_M_AV_c0=math.sqrt(float(np.mean((y_te10 - predict_m_av_1d(f20_mav, te_10)) ** 2))),
                rmse_M1_c0=math.sqrt(float(np.mean((y_te10 - predict_m1_1d(f20_c0, te_10)) ** 2))),
                rmse_M1_c_phase1=math.sqrt(float(np.mean((y_te10 - predict_m1_1d(f20_cp, te_10)) ** 2))),
                rmse_M1_c1=math.sqrt(float(np.mean((y_te10 - predict_m1_1d(f20_c1, te_10)) ** 2))),
                rmse_M2_c1=math.sqrt(float(np.mean((y_te10 - predict_m2_1d_e5(f20_m2_c1, te_10)) ** 2))),
            ),
            exploratory_6arm_30_to_10=dict(
                n_train_cells=len(tr_cells),
                n_test_cells=len(te_cells),
                c_hat_phase1=float(f_m1_cp["c"]),
                rmse_M_AV_c0=math.sqrt(float(np.mean((y_te - predict_m_av_1d(f_mav, te_cells)) ** 2))),
                rmse_M1_c0=math.sqrt(float(np.mean((y_te - predict_m1_1d(f_m1_c0, te_cells)) ** 2))),
                rmse_M1_c_phase1=math.sqrt(float(np.mean((y_te - predict_m1_1d(f_m1_cp, te_cells)) ** 2))),
                rmse_M1_c1=math.sqrt(float(np.mean((y_te - predict_m1_1d(f_m1_c1, te_cells)) ** 2))),
                rmse_M2_c1=math.sqrt(float(np.mean((y_te - predict_m2_1d_e5(f_m2_c1, te_cells)) ** 2))),
            ),
        )

    # Joint multi-budget Phase-1 (cool@10 & cool@20 = 60 cells; cool@35 absent in E5) -> Phase-2 (20 cells across 10 models, 5 widths)
    tr_j = aggregate_cells(rows_e5, kinds=["cool@10", "cool@20"], widths=PHASE1_WIDTHS)
    te_j = aggregate_cells(rows_e5, kinds=["cool@10", "cool@20"], widths=PHASE2_WIDTHS)
    assert len(tr_j) == 60 and len(te_j) == 20, f"Expected 60->20 E5 cool@10,20 cells, got {len(tr_j)}->{len(te_j)}"
    yj_te = np.array([c["y"] for c in te_j], dtype=float)
    fj_mav = fit_joint_m_av(tr_j)
    fj_c0 = fit_joint_m1(tr_j, 0.0)
    fj_c1 = fit_joint_m1(tr_j, 1.0)
    fj_m2_c1 = fit_joint_m2(tr_j, 1.0, m1_fit=fj_c1)
    ej_mav = yj_te - predict_joint_m_av(fj_mav, te_j)
    ej_c0 = yj_te - predict_joint_m1(fj_c0, te_j)
    ej_c1 = yj_te - predict_joint_m1(fj_c1, te_j)
    ej_2c1 = yj_te - (
        np.array([fj_m2_c1["E"][int(c["V"])] for c in te_j])
        + fj_m2_c1["A"] * (((np.array([c["nonemb"] + c["emb"] for c in te_j]) / 1e6)) ** (-fj_m2_c1["alpha"]))
        + fj_m2_c1["B"] * (((np.array([c["nonemb"] + c["emb"] for c in te_j]) / 1e6)) ** (-fj_m2_c1["beta"]))
        + fj_m2_c1["G"] * ((np.array([c["D_ref"] for c in te_j]) / 1e9) ** (-fj_m2_c1["gamma"]))
    )
    df_ej = pd.DataFrame(dict(
        width=[int(c["width"]) for c in te_j],
        V=[int(c["V"]) for c in te_j],
        tie=[str(c["tie"]) for c in te_j],
        sq_diff=(ej_mav ** 2) - (ej_c1 ** 2),
    ))
    by_10models = df_ej.groupby(["width", "V", "tie"], as_index=False)["sq_diff"].mean()["sq_diff"].to_numpy(float)
    by_5widths = df_ej.groupby("width", as_index=False)["sq_diff"].mean()["sq_diff"].to_numpy(float)
    assert len(by_10models) == 10 and len(by_5widths) == 5
    e5_out["joint_cool10_20_P1_60_to_P2_20"] = dict(
        n_train_cells=len(tr_j),
        n_test_cells=len(te_j),
        n_test_models=10,
        n_test_widths=5,
        rmse_joint_M_AV_c0=math.sqrt(float(np.mean(ej_mav ** 2))),
        rmse_joint_M1_c0=math.sqrt(float(np.mean(ej_c0 ** 2))),
        rmse_joint_M1_c1=math.sqrt(float(np.mean(ej_c1 ** 2))),
        rmse_joint_M2_c1=math.sqrt(float(np.mean(ej_2c1 ** 2))),
        p_signflip_10models_MAVc0_vs_M1c1=exact_sign_flip_p(by_10models),
        p_signflip_5widths_MAVc0_vs_M1c1=exact_sign_flip_p(by_5widths),
        p_signflip_unclustered_20cells=exact_sign_flip_p((ej_mav ** 2) - (ej_c1 ** 2)),
    )

    # 2. Porian rw sweep (w <= 480, 359 sweep runs):
    #    (a) Registered H36B-3: disjoint tuned w in {640, 832} (n=2 runs) with common Huber loss!
    #    (b) Exploratory: all 8 disjoint tuned w > 480 (576..1504) + 207 large sweep runs
    T_sw, _, _ = load_sweep_and_meta()
    tuned_by_w, sw_ids, ts_ids = load_disjoint_tuned_baseline(T_sw)
    assert len(sw_ids & ts_ids) == 0
    tr_sw = T_sw[T_sw["width"] <= 480].reset_index(drop=True)
    te_sw = T_sw[T_sw["width"] > 480].reset_index(drop=True)  # 207 runs at w in {640, 832}

    fa_c0 = fit_m_asym(tr_sw, "N_nonemb", diagonal=False, loss="huber")
    fb_c0_huber = fit_m_base_huber(tr_sw, "N_nonemb", f_scale=0.05)
    fb_c1_huber = fit_m_base_huber(tr_sw, "N_tied", f_scale=0.05)
    fb_c0_l2 = fit_m_base(tr_sw, "N_nonemb")
    fb_c1_l2 = fit_m_base(tr_sw, "N_tied")

    ea_sw = te_sw["y"].values - predict_m_asym(fa_c0, te_sw)[0]
    eb0_sw_huber = te_sw["y"].values - predict_m_base(fb_c0_huber, te_sw)
    eb0_sw = te_sw["y"].values - predict_m_base(fb_c0_l2, te_sw)
    eb1_sw = te_sw["y"].values - predict_m_base(fb_c1_l2, te_sw)

    ts_rw_full = raw_porian[
        (raw_porian.hparams == "tuned") & (raw_porian.warmup == "short") & (raw_porian.decay == "const") & (raw_porian.dataset == "rw")
    ].copy()
    from part_b_crosscorpus import VOCAB, porian_counts
    ts_rows = []
    for _, r in ts_rw_full.iterrows():
        w_val = float(r.width)
        if w_val <= 480:
            continue
        ne, nemb = porian_counts(w_val, float(r.depth))
        v = r["val/loss"].dropna()
        ts_rows.append(dict(
            width=w_val,
            N_nonemb=ne,
            N_tied=ne + VOCAB * w_val,
            N_untied=ne + nemb,
            lr=float(r.lr),
            bs=float(r.bs),
            beta2=float(r.beta2),
            y=float(v.values[-1]),
        ))
    df_ts_large = pd.DataFrame(ts_rows).sort_values("width").reset_index(drop=True)
    df_ts_640_832 = df_ts_large[df_ts_large["width"].isin([640.0, 832.0])].reset_index(drop=True)
    assert len(df_ts_640_832) == 2

    # Registered 2-width {640, 832} common-Huber evaluation
    p2_asym_hp, p2_asym_opt, _ = predict_m_asym(fa_c0, df_ts_640_832)
    e2_asym_hp = df_ts_640_832["y"].values - p2_asym_hp
    e2_asym_opt = df_ts_640_832["y"].values - p2_asym_opt
    e2_b0_huber = df_ts_640_832["y"].values - predict_m_base(fb_c0_huber, df_ts_640_832)
    e2_b1_huber = df_ts_640_832["y"].values - predict_m_base(fb_c1_huber, df_ts_640_832)
    p_h36b3_registered_hp = exact_sign_flip_p((e2_asym_hp ** 2) - (e2_b0_huber ** 2))
    p_h36b3_registered_opt = exact_sign_flip_p((e2_asym_opt ** 2) - (e2_b0_huber ** 2))

    # Exploratory 8-width (576..1504) evaluation
    pred_asym_at_hparams, pred_asym_opt_curve, _ = predict_m_asym(fa_c0, df_ts_large)
    e_ts_asym_hp = df_ts_large["y"].values - pred_asym_at_hparams
    e_ts_asym_opt = df_ts_large["y"].values - pred_asym_opt_curve
    e_ts_b0_huber = df_ts_large["y"].values - predict_m_base(fb_c0_huber, df_ts_large)
    e_ts_b1_huber = df_ts_large["y"].values - predict_m_base(fb_c1_huber, df_ts_large)
    e_ts_b0 = df_ts_large["y"].values - predict_m_base(fb_c0_l2, df_ts_large)
    e_ts_b1 = df_ts_large["y"].values - predict_m_base(fb_c1_l2, df_ts_large)

    # Exploratory Porian TS (owt2 & rw) 2D joint prospective small/med (w <= 384) -> unseen large (w > 384: 74 budget obs across 18 trajectories, 9 widths)
    porian_ts_2d = {}
    ts2d_rows = []
    train_n0_min, train_n0_max = 1e18, 0.0
    test_ntied_max, test_nuntied_max = 0.0, 0.0
    for ds in ("rw", "owt2"):
        dfp = load_porian_ts(raw_porian, ds)
        tr_p = dfp[dfp["width"] <= 384].reset_index(drop=True)
        te_p = dfp[dfp["width"] > 384].reset_index(drop=True)
        train_n0_min = min(train_n0_min, float(tr_p["N_nonemb"].min()))
        train_n0_max = max(train_n0_max, float(tr_p["N_nonemb"].max()))
        test_ntied_max = max(test_ntied_max, float((te_p["N_nonemb"] + 0.5 * te_p["N_emb"]).max()))
        test_nuntied_max = max(test_nuntied_max, float((te_p["N_nonemb"] + te_p["N_emb"]).max()))
        f1_0 = fit_joint1(tr_p["N_nonemb"].values, tr_p["D"].values, tr_p["y"].values, E_min=1.0, fast=False)
        f1_1 = fit_joint1((tr_p["N_nonemb"] + tr_p["N_emb"]).values, tr_p["D"].values, tr_p["y"].values, E_min=1.0, fast=False)
        f2_1 = fit_joint2((tr_p["N_nonemb"] + tr_p["N_emb"]).values, tr_p["D"].values, tr_p["y"].values, f1_1, E_min=1.0, fast=False)
        e0 = te_p["y"].values - pred_joint1(f1_0, te_p["N_nonemb"].values, te_p["D"].values)
        e1 = te_p["y"].values - pred_joint1(f1_1, (te_p["N_nonemb"] + te_p["N_emb"]).values, te_p["D"].values)
        e21 = te_p["y"].values - pred_joint2(f2_1, (te_p["N_nonemb"] + te_p["N_emb"]).values, te_p["D"].values)
        for wv, ee0, ee1, ee21 in zip(te_p["width"].values, e0, e1, e21):
            ts2d_rows.append(dict(dataset=ds, width=float(wv), e0=float(ee0), e1=float(ee1), e21=float(ee21), sq_diff=float(ee0 ** 2 - ee1 ** 2)))
        porian_ts_2d[ds] = dict(
            n_train=int(len(tr_p)),
            n_test=int(len(te_p)),
            n_test_trajectories=int(te_p["width"].nunique()),
            test_widths=sorted(te_p["width"].unique().tolist()),
            rmse_1term_c0=math.sqrt(float(np.mean(e0 ** 2))),
            rmse_1term_c1=math.sqrt(float(np.mean(e1 ** 2))),
            rmse_2term_c1=math.sqrt(float(np.mean(e21 ** 2))),
        )

    df_ts2d = pd.DataFrame(ts2d_rows)
    by_18traj = df_ts2d.groupby(["dataset", "width"], as_index=False)["sq_diff"].mean()["sq_diff"].to_numpy(float)
    by_9widths = df_ts2d.groupby("width", as_index=False)["sq_diff"].mean()["sq_diff"].to_numpy(float)
    assert len(by_18traj) == 18 and len(by_9widths) == 9
    p_porian_sw = exact_sign_flip_p((ea_sw ** 2) - (eb0_sw ** 2))

    return dict(
        e5_phase1_to_phase2=e5_out,
        registered_H36B3_porian_disjoint_tuned_w640_832_huber=dict(
            n_train_sweep=int(len(tr_sw)),
            n_test_disjoint_tuned=2,
            test_widths=[640.0, 832.0],
            rmse_M_asym_c0_at_hparams=math.sqrt(float(np.mean(e2_asym_hp ** 2))),
            rmse_M_asym_c0_opt_envelope=math.sqrt(float(np.mean(e2_asym_opt ** 2))),
            rmse_M_base_c0_huber=math.sqrt(float(np.mean(e2_b0_huber ** 2))),
            rmse_M_base_c1_tied_huber=math.sqrt(float(np.mean(e2_b1_huber ** 2))),
            p_signflip_2runs_at_hparams_vs_Mbase_c0_huber=p_h36b3_registered_hp,
            p_signflip_2runs_opt_env_vs_Mbase_c0_huber=p_h36b3_registered_opt,
        ),
        porian_sweep_w_le_480_to_unseen_large=dict(
            n_train_sweep=int(len(tr_sw)),
            n_test_sweep_w640_832=int(len(te_sw)),
            sweep_large_rmse_M_asym_c0_huber=math.sqrt(float(np.mean(ea_sw ** 2))),
            sweep_large_rmse_M_base_c0_huber=math.sqrt(float(np.mean(eb0_sw_huber ** 2))),
            sweep_large_rmse_M_base_c0=math.sqrt(float(np.mean(eb0_sw ** 2))),
            sweep_large_rmse_M_base_c1_tied=math.sqrt(float(np.mean(eb1_sw ** 2))),
            p_signflip_sqerr_Masym_vs_Mbase_c0_on_207_large_sweep=p_porian_sw,
            disjoint_tuned_large_widths=df_ts_large["width"].tolist(),
            n_disjoint_tuned_large=int(len(df_ts_large)),
            disjoint_tuned_large_rmse_M_asym_at_hparams=math.sqrt(float(np.mean(e_ts_asym_hp ** 2))),
            disjoint_tuned_large_rmse_M_asym_opt_envelope=math.sqrt(float(np.mean(e_ts_asym_opt ** 2))),
            disjoint_tuned_large_rmse_M_base_c0_huber=math.sqrt(float(np.mean(e_ts_b0_huber ** 2))),
            disjoint_tuned_large_rmse_M_base_c1_huber=math.sqrt(float(np.mean(e_ts_b1_huber ** 2))),
            disjoint_tuned_large_rmse_uncalibrated_M_base_c0=math.sqrt(float(np.mean(e_ts_b0 ** 2))),
            disjoint_tuned_large_rmse_uncalibrated_M_base_c1=math.sqrt(float(np.mean(e_ts_b1 ** 2))),
        ),
        porian_ts_2d_w_le_384_to_w_gt_384=dict(
            exploratory=True,
            train_N_nonemb_min=train_n0_min,
            train_N_nonemb_max=train_n0_max,
            test_N_tied_max=test_ntied_max,
            test_N_untied_max=test_nuntied_max,
            per_dataset=porian_ts_2d,
            pooled_n_test_budget_obs=int(len(df_ts2d)),
            pooled_n_test_trajectories=18,
            pooled_n_test_widths=9,
            pooled_rmse_1term_c0=math.sqrt(float(np.mean(df_ts2d["e0"].values ** 2))),
            pooled_rmse_1term_c1=math.sqrt(float(np.mean(df_ts2d["e1"].values ** 2))),
            pooled_rmse_2term_c1=math.sqrt(float(np.mean(df_ts2d["e21"].values ** 2))),
            p_signflip_18trajectories_c0_vs_c1=exact_sign_flip_p(by_18traj),
            p_signflip_9widths_c0_vs_c1=exact_sign_flip_p(by_9widths),
            p_signflip_unclustered_74obs_c0_vs_c1=exact_sign_flip_p(df_ts2d["sq_diff"].values),
        ),
    )


def main() -> None:
    t0 = time.time()
    n_workers = int(os.environ.get("EXP36_WORKERS", "4"))
    raw_porian = load_xz_pickle(PORIAN)

    if "--recompute-36b-only" in sys.argv and (OUT / "part_a_b.json").exists():
        p36a = json.loads((OUT / "part_a_b.json").read_text())["pillar_36A"]
        print("[Pillar 36A] Reusing saved n_rep=200 Monte Carlo results (--recompute-36b-only).", flush=True)
    else:
        p36a = run_pillar_36a(raw_porian, n_rep=200, max_workers=n_workers)
        print("[Pillar 36A DONE]", json.dumps(p36a, indent=2), flush=True)

    print("[Pillar 36B-1] Evaluating OpenLM 11M->1.40B across RefinedWeb, C4, RedPajama...", flush=True)
    df_openlm = load_openlm_multi_corpus()
    b1 = eval_openlm_extrapolation(df_openlm)

    print("[Pillar 36B-2] Evaluating StripedHyena 104M->1.90B IsoFLOP ladder...", flush=True)
    b2 = eval_striped_hyena()

    print("[Pillar 36B-3] Evaluating E5 Phase1->Phase2 & Porian small->large prospective extrapolation...", flush=True)
    b3 = eval_e5_and_porian_prospective(raw_porian)

    # Frozen 4-test Holm-Bonferroni family from PREREG.md (OpenLM Split A, OpenLM Split B, StripedHyena, Porian H36B-3 w in {640,832} Huber)
    raw_p_36b = dict(
        openlm_splitA_c0_vs_c1=b1["pooled_3corpora_splitA_le154M_to_411M_1p4B"]["p_signflip_sqerr_c0_vs_c1"],
        openlm_splitB_c0_vs_c1=b1["pooled_3corpora_splitB_le411M_to_1p4B"]["p_signflip_sqerr_c0_vs_c1"],
        striped_hyena_1term_vs_2term=b2["prospective_le066B_to_076B_190B"]["p_signflip_sqerr_1_vs_2"],
        porian_H36B3_disjoint_tuned_w640_832_huber=b3["registered_H36B3_porian_disjoint_tuned_w640_832_huber"]["p_signflip_2runs_at_hparams_vs_Mbase_c0_huber"],
    )
    holm_p_36b = holm_adjust(raw_p_36b)

    out = dict(
        prereg_commit="18b935f",
        elapsed_sec=round(time.time() - t0, 2),
        pillar_36A=p36a,
        pillar_36B=dict(
            openlm_3corpora_1p4B=b1,
            striped_hyena_1p9B=b2,
            e5_and_porian_prospective=b3,
            primary_pvals_raw=raw_p_36b,
            primary_pvals_holm=holm_p_36b,
        ),
    )
    (OUT / "part_a_b.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"=== PILLARS 36A & 36B COMPLETE in {time.time() - t0:.1f}s -> {OUT / 'part_a_b.json'} ===", flush=True)


if __name__ == "__main__":
    main()
