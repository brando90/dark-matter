"""Experiment 26B: Phase-2 c sensitivity, whole-width wild-cluster bootstrap, and E >= E_min floor."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from py_src.safe_pickle import load_xz_pickle  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PORIAN = ROOT / "data" / "data_resolving_discrepancies" / "experiment_results.pickle.xz"
CHINCHILLA_CSV = ROOT / "data" / "data_hitchhikers_guide" / "colpret_chinchilla.csv.gz"
VOCAB = 50432
C_GRID = [0.0, 0.0166, 0.0387, 0.0607, 1.0]


def porian_counts(w: float, depth: float) -> tuple[float, float]:
    h = 256 * ((int(2 * 4 * w / 3) + 255) // 256)
    nonemb = depth * (4 * w * w + 3 * w * h)
    return float(nonemb), float(2 * VOCAB * w)  # untied N_emb = 2*V*w


def load_porian_ts(raw: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Porian TS (tuned/short/const) 5 D/N slices per width (same 65-point grid as Exps 19 & 21)."""
    ts = raw[(raw.hparams == "tuned") & (raw.warmup == "short") & (raw.decay == "const") & (raw.dataset == dataset)]
    rows = []
    ratios = [5.0, 10.0, 15.0, 20.0, 30.0]
    for _, r in ts.iterrows():
        ne, nemb = porian_counts(float(r.width), float(r.depth))
        ntied = ne + VOCAB * float(r.width)
        v = r["val/loss"].dropna()
        steps = v.index.values.astype(float)
        losses = v.values.astype(float)
        toks = steps * float(r.bs) * float(r.seq_len)
        o = np.argsort(toks)
        toks, losses = toks[o], losses[o]
        for rat in ratios:
            D_target = rat * ntied
            if toks[0] <= D_target <= toks[-1]:
                y_interp = float(np.interp(np.log(D_target), np.log(toks), losses))
                rows.append(dict(width=float(r.width), N_nonemb=ne, N_emb=nemb, D=D_target, y=y_interp))
    return pd.DataFrame(rows).sort_values(["width", "D"]).reset_index(drop=True)


def _nnls_floor(X_no_E: np.ndarray, y: np.ndarray, E_min: float = 0.0):
    """Solve min_{E >= E_min, coef >= 0} || E + X_no_E @ coef - y ||^2 via NNLS on shifted y - E_min."""
    y_shift = y - E_min
    X = np.column_stack([np.ones(len(y)), X_no_E])
    norms = np.linalg.norm(X, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    cs, _ = nnls(X / norms, y_shift)
    coef = cs / norms
    E = float(E_min + coef[0])
    yhat = E + X_no_E @ coef[1:]
    resid = y - yhat
    return E, coef[1:], float(np.dot(resid, resid)), yhat


def fit_joint1(N: np.ndarray, D: np.ndarray, y: np.ndarray, E_min: float = 0.0, fast: bool = False):
    n = N / 1e6
    d = D / 1e9

    def obj(a, g):
        if not (0.02 <= a <= 2.0 and 0.02 <= g <= 2.0):
            return 1e18
        X = np.column_stack([n ** (-a), d ** (-g)])
        _, _, rss, _ = _nnls_floor(X, y, E_min=E_min)
        return rss

    ag = [0.08, 0.20, 0.35, 0.60] if fast else [0.05, 0.15, 0.30, 0.50, 0.80]
    gg = [0.10, 0.25, 0.45, 0.75] if fast else [0.08, 0.20, 0.35, 0.55, 0.85]
    cand = sorted([(obj(a, g), a, g) for a in ag for g in gg], key=lambda t: t[0])
    best_r, best_a, best_g = cand[0]
    for _, a0, g0 in cand[: (1 if fast else 3)]:
        res = minimize(lambda p: obj(float(p[0]), float(p[1])), [a0, g0], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 250 if fast else 500})
        if res.fun < best_r:
            best_r, best_a, best_g = float(res.fun), float(res.x[0]), float(res.x[1])
    E, coef, rss, yhat = _nnls_floor(np.column_stack([n ** (-best_a), d ** (-best_g)]), y, E_min=E_min)
    return dict(E=E, A=float(coef[0]), G=float(coef[1]), alpha=best_a, gamma=best_g, rss=rss, yhat=yhat)


def fit_joint2(N: np.ndarray, D: np.ndarray, y: np.ndarray, f1: dict, E_min: float = 0.0, fast: bool = False):
    n = N / 1e6
    d = D / 1e9

    def obj(a, g, dl):
        if not (0.02 <= a <= 2.0 and 0.02 <= g <= 2.0 and 0.15 <= dl <= 4.0):
            return 1e18
        X = np.column_stack([n ** (-a), n ** (-(a + dl)), d ** (-g)])
        _, _, rss, _ = _nnls_floor(X, y, E_min=E_min)
        return rss

    a0, g0 = f1["alpha"], f1["gamma"]
    d_starts = [0.5, 1.5, 3.5] if fast else [0.3, 0.8, 1.5, 2.5, 4.0]
    cand = sorted([(obj(a0, g0, dl), a0, g0, dl) for dl in d_starts], key=lambda t: t[0])
    best_r, best_p = f1["rss"], (a0, g0, 4.0)
    for r0, sa, sg, sd in cand[: (1 if fast else 2)]:
        if r0 < best_r:
            best_r, best_p = r0, (sa, sg, sd)
        res = minimize(lambda p: obj(float(p[0]), float(p[1]), float(p[2])), [sa, sg, sd], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 250 if fast else 500})
        if res.fun < best_r:
            best_r, best_p = float(res.fun), (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    a, g, dl = best_p
    E, coef, rss, yhat = _nnls_floor(np.column_stack([n ** (-a), n ** (-(a + dl)), d ** (-g)]), y, E_min=E_min)
    if rss > f1["rss"]:
        return dict(E=f1["E"], A=f1["A"], B=0.0, G=f1["G"], alpha=f1["alpha"], gamma=f1["gamma"], delta=dl, rss=f1["rss"], yhat=f1["yhat"])
    return dict(E=E, A=float(coef[0]), B=float(coef[1]), G=float(coef[2]), alpha=a, gamma=g, delta=dl, rss=rss, yhat=yhat)


def wild_cluster_lrt(N: np.ndarray, D: np.ndarray, y: np.ndarray, clusters: np.ndarray, E_min: float = 0.0, B: int = 199, seed: int = 20261225):
    """Whole-width wild-cluster bootstrap LRT preserving arbitrary within-width trajectory correlation.

    Uses identical optimizer settings (fast=True) for both T_obs and bootstrap Tb to guarantee exact null calibration,
    and applies df cluster-leverage inflation sqrt(G / max(G - 3, 1)) to null residuals.
    """
    f1 = fit_joint1(N, D, y, E_min=E_min, fast=True)
    f2 = fit_joint2(N, D, y, f1, E_min=E_min, fast=True)
    npts = len(y)
    T_obs = npts * math.log(max(f1["rss"], 1e-30) / max(f2["rss"], 1e-30))
    if T_obs <= 1e-12:
        return dict(T_obs=0.0, p_val=1.0, detect=False, f1={k: v for k, v in f1.items() if k != "yhat"},
                    f2={k: v for k, v in f2.items() if k != "yhat"})
    u_cl = np.unique(clusters)
    G_cl = len(u_cl)
    resid = (y - f1["yhat"]) * math.sqrt(G_cl / max(G_cl - 3.0, 1.0))
    cl_idx = [np.flatnonzero(clusters == g) for g in u_cl]
    rng = np.random.default_rng(seed)
    k = 0
    for b in range(B):
        # Rademacher cluster weights (1 weight per width trajectory!)
        w_g = rng.choice([-1.0, 1.0], size=G_cl)
        yb = f1["yhat"].copy()
        for j, ii in enumerate(cl_idx):
            yb[ii] += resid[ii] * w_g[j]
        b1 = fit_joint1(N, D, yb, E_min=E_min, fast=True)
        b2 = fit_joint2(N, D, yb, b1, E_min=E_min, fast=True)
        Tb = npts * math.log(max(b1["rss"], 1e-30) / max(b2["rss"], 1e-30))
        if Tb >= T_obs - 1e-9:
            k += 1
    p = (1 + k) / (B + 1)
    return dict(
        T_obs=float(T_obs),
        p_val=float(p),
        detect=bool(p <= 0.05),
        f1={k: v for k, v in f1.items() if k != "yhat"},
        f2={k: v for k, v in f2.items() if k != "yhat"},
    )


def run_part_b() -> dict:
    t0 = time.time()
    raw = load_xz_pickle(PORIAN)
    owt2_ts = load_porian_ts(raw, "owt2")
    rw_ts = load_porian_ts(raw, "rw")

    # --- Control Gate G26-B: AR(1) rho=0.8 within-width correlated null & planted +0.30 nat ---
    rng = np.random.default_rng(2026122520)
    N_ctrl = owt2_ts["N_nonemb"].values + 0.0387 * owt2_ts["N_emb"].values
    D_ctrl = owt2_ts["D"].values
    W_ctrl = owt2_ts["width"].values
    n_min = N_ctrl.min() / 1e6
    mu_null = 1.8 + 2.5 * ((N_ctrl / 1e6) ** (-0.30)) + 0.8 * ((D_ctrl / 1e9) ** (-0.30))
    mu_plant = mu_null + 0.30 * (((N_ctrl / 1e6) / n_min) ** (-1.5))

    def gen_ar1_noise(widths, sd=0.015, rho=0.8):
        e = np.zeros(len(widths))
        for w in np.unique(widths):
            ii = np.flatnonzero(widths == w)
            z = rng.normal(0.0, 1.0, len(ii))
            x = np.zeros(len(ii))
            x[0] = z[0]
            for t in range(1, len(ii)):
                x[t] = rho * x[t - 1] + math.sqrt(1 - rho * rho) * z[t]
            e[ii] = sd * x
        return e

    ctrl_null_rej, ctrl_plant_det = 0, 0
    for rep in range(20):
        yn = mu_null + gen_ar1_noise(W_ctrl)
        if wild_cluster_lrt(N_ctrl, D_ctrl, yn, W_ctrl, E_min=0.0, B=99, seed=1000 + rep)["detect"]:
            ctrl_null_rej += 1
        yp = mu_plant + gen_ar1_noise(W_ctrl)
        if wild_cluster_lrt(N_ctrl, D_ctrl, yp, W_ctrl, E_min=0.0, B=99, seed=2000 + rep)["detect"]:
            ctrl_plant_det += 1
    g26b_pass = (ctrl_null_rej <= 4) and (ctrl_plant_det >= 16)

    # --- Real Data: Porian owt2 & rw TS across c grid and E_min in {0.0, 1.0} ---
    real_res = {}
    for name, df in [("porian_owt2_ts", owt2_ts), ("porian_rw_ts", rw_ts)]:
        real_res[name] = {}
        for E_min in (0.0, 1.0):
            ek = f"Emin_{E_min:.1f}"
            real_res[name][ek] = {}
            for c_val in C_GRID:
                N = df["N_nonemb"].values + c_val * df["N_emb"].values
                res = wild_cluster_lrt(N, df["D"].values, df["y"].values, df["width"].values, E_min=E_min, B=199, seed=20261225)
                real_res[name][ek][f"c_{c_val:.4f}"] = dict(
                    T_obs=res["T_obs"],
                    p_val=res["p_val"],
                    detect=res["detect"],
                    E1=res["f1"]["E"],
                    alpha1=res["f1"]["alpha"],
                    gamma1=res["f1"]["gamma"],
                    rmse1=math.sqrt(res["f1"]["rss"] / len(df)),
                    B2=res["f2"]["B"],
                    delta2=res["f2"]["delta"],
                )

    # --- Clean Chinchilla (234 runs with D/N >= 1) wild-cluster LRT (clustered by N) ---
    ch = pd.read_csv(CHINCHILLA_CSV)
    ch = ch[["num_params", "tokens_seen", "loss"]].dropna().copy()
    ch_clean = ch[(ch["tokens_seen"] / ch["num_params"]) >= 1.0].reset_index(drop=True)
    assert len(ch_clean) == 234, f"Expected 234 clean Chinchilla runs, got {len(ch_clean)}"
    ch_res = {}
    for E_min in (0.0, 1.0):
        res = wild_cluster_lrt(
            ch_clean["num_params"].values,
            ch_clean["tokens_seen"].values,
            ch_clean["loss"].values,
            np.round(np.log10(ch_clean["num_params"].values), 2),
            E_min=E_min,
            B=199,
            seed=20261225,
        )
        ch_res[f"Emin_{E_min:.1f}"] = dict(
            n=len(ch_clean),
            T_obs=res["T_obs"],
            p_val=res["p_val"],
            detect=res["detect"],
            E1=res["f1"]["E"],
            alpha1=res["f1"]["alpha"],
            gamma1=res["f1"]["gamma"],
            rmse1=math.sqrt(res["f1"]["rss"] / len(ch_clean)),
        )

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        G26_B=dict(
            ar1_rho=0.8,
            null_rejections=ctrl_null_rej,
            planted_detections=ctrl_plant_det,
            n_reps=20,
            passed=g26b_pass,
        ),
        porian=real_res,
        chinchilla_clean_234=ch_res,
    )
    (OUT_DIR / "part_b_crosscorpus.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_part_b()
