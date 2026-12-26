"""Experiment 30: Controls-first TOST equivalence bounds (95% UCLs in nats on Delta_L_fast(N_min))
across all 5 corpora at c=0, plus exact bootstrap 95% CIs on c under M_AV(c) vs M1(c).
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


# ---------------- Fast Variable-Projection NNLS Fitters ----------------

def fit_1d_baseline_alpha(N: np.ndarray, y: np.ndarray, E_min: float = 0.0) -> float:
    """Fit 1-term L = E + A*(N/1e6)^(-alpha) with E >= E_min to anchor identifiable slow slope alpha_1."""
    Nm = np.asarray(N, dtype=float) / N_SCALE
    yv = np.asarray(y, dtype=float)

    def obj(al: float) -> float:
        X = np.column_stack([np.ones_like(Nm), Nm ** (-al)])
        _, rn = nnls(X, yv - E_min)
        return float(rn * rn)

    r = minimize_scalar(obj, bounds=(0.02, 1.2), method="bounded", options={"xatol": 1e-3})
    return float(r.x)


def fit_joint_baseline_alpha(N: np.ndarray, D: np.ndarray, y: np.ndarray, E_min: float = 1.0) -> tuple[float, float]:
    """Fit 1-term joint L = E + A*(N/1e6)^(-alpha) + G*(D/1e9)^(-gamma) to anchor slow slope alpha_1."""
    Nm = np.asarray(N, dtype=float) / N_SCALE
    Dm = np.asarray(D, dtype=float) / D_SCALE
    yv = np.asarray(y, dtype=float)
    best = (1e18, 0.3, 0.35)
    for al in np.linspace(0.05, 0.65, 11):
        ca = Nm ** (-al)
        for gm in np.linspace(0.10, 0.65, 11):
            X = np.column_stack([np.ones_like(Nm), ca, Dm ** (-gm)])
            _, rn = nnls(X, yv - E_min)
            if rn * rn < best[0]:
                best = (float(rn * rn), float(al), float(gm))
    return best[1], best[2]


def fit_1d_two_term_effect(
    N: np.ndarray,
    y: np.ndarray,
    delta_bounds: tuple[float, float] = (0.40, 2.0),
    E_min: float = 0.0,
    alpha_min: float = 0.05,
    fast: bool = False,
) -> dict[str, float]:
    """Fit L = E + A*(N/1e6)^(-alpha) + B*(N/1e6)^(-(alpha+delta)) with E >= E_min, A, B >= 0,
    alpha >= alpha_min (preventing A=0 label-switching of the slow term into B),
    and return point estimate of Delta_L_fast(N_min) = B * (N_min/1e6)^(-(alpha+delta)).
    """
    Nm = np.asarray(N, dtype=float) / N_SCALE
    yv = np.asarray(y, dtype=float)
    n_min = float(np.min(Nm))

    # Grid search over (alpha, delta) + local refinement for speed & determinism
    alphas = np.linspace(max(alpha_min, 0.05), max(alpha_min + 0.50, 0.70), 7 if fast else 12)
    deltas = np.linspace(delta_bounds[0], delta_bounds[1], 5 if fast else 9)
    best = (1e18, float(alphas[0]), 0.67, np.zeros(3))

    for al in alphas:
        col_a = Nm ** (-al)
        for dl in deltas:
            col_b = Nm ** (-(al + dl))
            X = np.column_stack([np.ones_like(Nm), col_a, col_b])
            coef, rnorm = nnls(X, yv - E_min)
            rss = float(rnorm * rnorm)
            if rss < best[0]:
                best = (rss, float(al), float(dl), coef)

    def obj(p):
        al, dl = float(p[0]), float(p[1])
        if al < alpha_min or al > 1.5 or dl < delta_bounds[0] or dl > delta_bounds[1]:
            return 1e18
        X = np.column_stack([np.ones_like(Nm), Nm ** (-al), Nm ** (-(al + dl))])
        _, rnorm = nnls(X, yv - E_min)
        return float(rnorm * rnorm)

    r = minimize(obj, [best[1], best[2]], method="Nelder-Mead",
                 options={"xatol": 5e-4 if fast else 1e-4, "fatol": 1e-7 if fast else 1e-9, "maxiter": 40 if fast else 180})
    al_f = float(np.clip(r.x[0], alpha_min, 1.5))
    dl_f = float(np.clip(r.x[1], delta_bounds[0], delta_bounds[1]))
    X = np.column_stack([np.ones_like(Nm), Nm ** (-al_f), Nm ** (-(al_f + dl_f))])
    coef, rnorm = nnls(X, yv - E_min)
    E_hat = E_min + float(coef[0])
    A_hat, B_hat = float(coef[1]), float(coef[2])
    yhat = E_min + X @ coef
    dl_fast = float(B_hat * (n_min ** (-(al_f + dl_f))))
    return dict(E=E_hat, A=A_hat, B=B_hat, alpha=al_f, delta=dl_f, rss=float(rnorm * rnorm),
                delta_L_fast_Nmin=dl_fast, yhat=yhat)


def fit_joint_two_term_effect(
    N: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    delta_bounds: tuple[float, float] = (0.40, 2.0),
    E_min: float = 1.0,
    alpha_min: float = 0.05,
    fast: bool = False,
) -> dict[str, Any]:
    """Fit L = E + A*(N/1e6)^(-alpha) + B*(N/1e6)^(-(alpha+delta)) + G*(D/1e9)^(-gamma) with E >= E_min,
    alpha >= alpha_min (preventing A=0 label-switching of the slow term into B)."""
    Nm = np.asarray(N, dtype=float) / N_SCALE
    Dm = np.asarray(D, dtype=float) / D_SCALE
    yv = np.asarray(y, dtype=float)
    n_min = float(np.min(Nm))

    # Fast 1-term warm start over (alpha, gamma)
    best1 = (1e18, max(alpha_min, 0.3), 0.35)
    for al in np.linspace(alpha_min, max(alpha_min + 0.45, 0.65), 5 if fast else 9):
        ca = Nm ** (-al)
        for gm in np.linspace(0.10, 0.65, 5 if fast else 9):
            cg = Dm ** (-gm)
            X1 = np.column_stack([np.ones_like(Nm), ca, cg])
            _, rn = nnls(X1, yv - E_min)
            if rn * rn < best1[0]:
                best1 = (float(rn * rn), float(al), float(gm))

    # 2-term grid around warm start
    best2 = (1e18, best1[1], best1[2], 0.67)
    for al in np.linspace(max(alpha_min, best1[1] - 0.12), best1[1] + 0.15, 3 if fast else 5):
        ca = Nm ** (-al)
        for gm in np.linspace(max(0.05, best1[2] - 0.12), best1[2] + 0.12, 3 if fast else 5):
            cg = Dm ** (-gm)
            for dl in np.linspace(delta_bounds[0], delta_bounds[1], 4 if fast else 6):
                cb = Nm ** (-(al + dl))
                X2 = np.column_stack([np.ones_like(Nm), ca, cb, cg])
                _, rn = nnls(X2, yv - E_min)
                if rn * rn < best2[0]:
                    best2 = (float(rn * rn), float(al), float(gm), float(dl))

    def obj(p):
        al, gm, dl = float(p[0]), float(p[1]), float(p[2])
        if al < alpha_min or al > 1.5 or gm < 0.02 or gm > 1.5 or dl < delta_bounds[0] or dl > delta_bounds[1]:
            return 1e18
        X2 = np.column_stack([np.ones_like(Nm), Nm ** (-al), Nm ** (-(al + dl)), Dm ** (-gm)])
        _, rn = nnls(X2, yv - E_min)
        return float(rn * rn)

    r = minimize(obj, [best2[1], best2[2], best2[3]], method="Nelder-Mead",
                 options={"xatol": 5e-4 if fast else 1e-4, "fatol": 1e-7 if fast else 1e-9, "maxiter": 50 if fast else 200})
    al_f = float(np.clip(r.x[0], alpha_min, 1.5))
    gm_f = float(np.clip(r.x[1], 0.02, 1.5))
    dl_f = float(np.clip(r.x[2], delta_bounds[0], delta_bounds[1]))
    X2 = np.column_stack([np.ones_like(Nm), Nm ** (-al_f), Nm ** (-(al_f + dl_f)), Dm ** (-gm_f)])
    coef, rn = nnls(X2, yv - E_min)
    yhat = E_min + X2 @ coef
    dl_fast = float(coef[2] * (n_min ** (-(al_f + dl_f))))
    return dict(E=E_min + float(coef[0]), A=float(coef[1]), B=float(coef[2]), G=float(coef[3]),
                alpha=al_f, gamma=gm_f, delta=dl_f, rss=float(rn * rn),
                delta_L_fast_Nmin=dl_fast, yhat=yhat)


def bootstrap_ucl_1d(N: np.ndarray, y: np.ndarray, B: int = 400, seed: int = 30, E_min: float = 0.0) -> dict[str, float]:
    """Residual bootstrap 95% UCL on Delta_L_fast(N_min) for 1D N-only ladders (identifiable fast band)."""
    alpha_1 = fit_1d_baseline_alpha(N, y, E_min=E_min)
    alpha_min = max(0.05, 0.7 * alpha_1)
    fit = fit_1d_two_term_effect(N, y, E_min=E_min, alpha_min=alpha_min)
    res = y - fit["yhat"]
    dof_scale = math.sqrt(len(y) / max(len(y) - 3, 1))
    res_adj = res * dof_scale
    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=float)
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=len(y))
        yb = fit["yhat"] + res_adj * w
        boots[b] = fit_1d_two_term_effect(N, yb, E_min=E_min, alpha_min=alpha_min, fast=True)["delta_L_fast_Nmin"]
    return dict(
        alpha_1=alpha_1,
        alpha_min=alpha_min,
        point_est=float(fit["delta_L_fast_Nmin"]),
        ucl95=float(np.percentile(boots, 95)),
        ucl90=float(np.percentile(boots, 90)),
        median_boot=float(np.median(boots)),
        B=B,
    )


def bootstrap_ucl_joint_cluster(
    N: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray | None,
    B: int = 400,
    seed: int = 30,
    E_min: float = 1.0,
) -> dict[str, float]:
    """Whole-width Rademacher wild-cluster (or point-wise wild if clusters is None) 95% UCL on Delta_L_fast(N_min)."""
    alpha_1, _ = fit_joint_baseline_alpha(N, D, y, E_min=E_min)
    alpha_min = max(0.05, 0.7 * alpha_1)
    fit = fit_joint_two_term_effect(N, D, y, E_min=E_min, alpha_min=alpha_min)
    res = y - fit["yhat"]
    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=float)
    if clusters is not None:
        uniq = np.unique(clusters)
        G_cl = len(uniq)
        scale = math.sqrt(G_cl / max(G_cl - 3, 1))
        for b in range(B):
            weights = np.ones(len(y), dtype=float)
            for cl in uniq:
                weights[clusters == cl] = rng.choice([-1.0, 1.0])
            yb = fit["yhat"] + res * scale * weights
            boots[b] = fit_joint_two_term_effect(N, D, yb, E_min=E_min, alpha_min=alpha_min, fast=True)["delta_L_fast_Nmin"]
    else:
        scale = math.sqrt(len(y) / max(len(y) - 4, 1))
        for b in range(B):
            w = rng.choice([-1.0, 1.0], size=len(y))
            yb = fit["yhat"] + res * scale * w
            boots[b] = fit_joint_two_term_effect(N, D, yb, E_min=E_min, alpha_min=alpha_min, fast=True)["delta_L_fast_Nmin"]
    return dict(
        alpha_1=alpha_1,
        alpha_min=alpha_min,
        point_est=float(fit["delta_L_fast_Nmin"]),
        ucl95=float(np.percentile(boots, 95)),
        ucl90=float(np.percentile(boots, 90)),
        median_boot=float(np.median(boots)),
        B=B,
    )


# ---------------- Control Gate G30-1 ----------------

def run_control_g30_1() -> dict[str, Any]:
    """Verify >= 85% coverage of UCL95 on 40 null (B=0) and 40 planted (0.08 nat) synthetic 10-width ladders,
    plus >= 80% power to reject equivalence at margin 0.05 nats when true effect is 0.08 nats.
    """
    N10 = np.array([1.05, 1.74, 4.30, 7.96, 12.53, 17.69, 33.18, 55.74, 76.19, 113.54]) * 1e6
    Nm = N10 / 1e6
    n_min = float(Nm[0])
    y_null_true = 1.8 + 3.2 * (Nm ** (-0.25))
    # Planted 0.08 nats at N_min with delta = 0.67
    B_plant = 0.08 / (n_min ** (-(0.25 + 0.67)))
    y_plant_true = y_null_true + B_plant * (Nm ** (-(0.25 + 0.67)))

    rng = np.random.default_rng(20261230)
    sd = 0.015
    n_reps = 40
    null_cov = 0
    plant_cov = 0
    plant_reject_equiv = 0
    null_ucls, plant_ucls = [], []

    for r in range(n_reps):
        yn = y_null_true + rng.normal(0, sd, size=len(N10))
        rn = bootstrap_ucl_1d(N10, yn, B=150, seed=100 + r, E_min=0.0)
        null_ucls.append(rn["ucl95"])
        if rn["ucl95"] >= 0.0:
            null_cov += 1

        yp = y_plant_true + rng.normal(0, sd, size=len(N10))
        rp = bootstrap_ucl_1d(N10, yp, B=150, seed=500 + r, E_min=0.0)
        plant_ucls.append(rp["ucl95"])
        if rp["ucl95"] >= 0.08:
            plant_cov += 1
        if rp["ucl95"] >= 0.05:
            plant_reject_equiv += 1

    return dict(
        n_reps=n_reps,
        sd=sd,
        null_coverage=null_cov,
        null_median_ucl95=float(np.median(null_ucls)),
        planted_true_nats=0.08,
        planted_coverage=plant_cov,
        planted_median_ucl95=float(np.median(plant_ucls)),
        planted_reject_equiv_005=plant_reject_equiv,
        passed=bool(null_cov >= 34 and plant_cov >= 34 and plant_reject_equiv >= 32),
    )


# ---------------- Part 30B: Exact Bootstrap 95% CIs on c for M_AV(c) vs M1(c) ----------------

def fit_c_profile(nonemb: np.ndarray, emb: np.ndarray, Vs: np.ndarray, y: np.ndarray, per_vocab_A: bool) -> dict[str, Any]:
    uV = sorted(np.unique(Vs).tolist())
    n = len(y)
    ne = nonemb / N_SCALE
    em = emb / N_SCALE

    def best_rss_for_c(c_val: float) -> tuple[float, np.ndarray]:
        Nc = ne + c_val * em

        def build_X(al: float) -> np.ndarray:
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

        def obj(al: float) -> float:
            _, rn = nnls(build_X(al), y)
            return float(rn * rn)

        r = minimize_scalar(obj, bounds=(0.01, 1.0), method="bounded", options={"xatol": 1e-3})
        X = build_X(float(r.x))
        coef, rn = nnls(X, y)
        return float(rn * rn), X @ coef

    cgrid = np.linspace(0.0, 0.15, 31)
    rsss, yhats = [], []
    for cv in cgrid:
        r_v, yh_v = best_rss_for_c(float(cv))
        rsss.append(r_v)
        yhats.append(yh_v)
    bi = int(np.argmin(rsss))
    return dict(c_hat=float(cgrid[bi]), rss=float(rsss[bi]), yhat=yhats[bi])


def bootstrap_c_ci(nonemb: np.ndarray, emb: np.ndarray, Vs: np.ndarray, y: np.ndarray, per_vocab_A: bool, B: int = 200, seed: int = 30) -> dict[str, Any]:
    base = fit_c_profile(nonemb, emb, Vs, y, per_vocab_A=per_vocab_A)
    res = y - base["yhat"]
    rng = np.random.default_rng(seed)
    cs = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, len(y), size=len(y))
        yb = base["yhat"] + res[idx]
        cs[b] = fit_c_profile(nonemb, emb, Vs, yb, per_vocab_A=per_vocab_A)["c_hat"]
    lo, hi = np.percentile(cs, [2.5, 97.5])
    return dict(
        c_hat=base["c_hat"],
        ci95=[float(lo), float(hi)],
        includes_zero=bool(lo <= 1e-6),
        frac_zero=float(np.mean(cs <= 1e-6)),
        B=B,
    )


def main() -> None:
    print("=== Running Exp 30 Control Gate G30-1 (BEFORE real data) ===")
    g1 = run_control_g30_1()
    print(json.dumps(g1, indent=2))
    assert g1["passed"], "Gate G30-1 FAILED!"

    print("=== Part 30A: 95% UCL & TOST Equivalence Bounds in Nats at N_min (c=0) ===")
    part_a: dict[str, Any] = {}

    # 1. Clean Chinchilla (n=234)
    ch_all = pd.read_csv(CHINCHILLA_CSV)[["num_params", "tokens_seen", "loss"]].dropna().copy()
    ch = ch_all[(ch_all["tokens_seen"] / ch_all["num_params"]) >= 1.0].reset_index(drop=True)
    assert len(ch) == 234, f"Expected 234 clean Chinchilla runs, got {len(ch)}"
    part_a["chinchilla_clean_234"] = bootstrap_ucl_joint_cluster(
        ch["num_params"].values, ch["tokens_seen"].values, ch["loss"].values, clusters=None, B=400, seed=301, E_min=1.0
    )
    print("Chinchilla clean (n=234):", part_a["chinchilla_clean_234"])

    # 2 & 3. Porian owt2 & rw TS (c=0, E>=1.0, whole-width wild-cluster)
    raw_porian = load_xz_pickle(PORIAN)
    for ds in ("owt2", "rw"):
        dfp = load_porian_ts(raw_porian, ds)
        part_a[f"porian_{ds}_c0"] = bootstrap_ucl_joint_cluster(
            dfp["N_nonemb"].values, dfp["D"].values, dfp["y"].values,
            clusters=dfp["width"].values, B=400, seed=302 if ds == "owt2" else 303, E_min=1.0
        )
        print(f"Porian {ds} (c=0):", part_a[f"porian_{ds}_c0"])

    # 4. E5 single-arm 10-width ladders (cool@20, c=0)
    df_e5 = pd.DataFrame(load_e5_evals())
    e5_c = df_e5[df_e5["kind"] == "cool@20"]
    for name, V, tie in [("e5_untied50k_c0", 50432, "untied"), ("e5_tied8k_c0", 8192, "tied")]:
        g = e5_c[(e5_c["V"] == V) & (e5_c["tie"] == tie)].groupby("width", as_index=False)[["nonemb", "y"]].mean().sort_values("width")
        part_a[name] = bootstrap_ucl_1d(g["nonemb"].values, g["y"].values, B=400, seed=304, E_min=0.0)
        print(f"{name}:", part_a[name])

    # 5. Exp 29 matched-D/N_nonemb=20 (cool, c=0, 10 points per vocab = 5 widths x 2 ties)
    df29 = load_exp29_raw()
    d29_c = df29[df29["kind"] == "cool"].groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y"]].mean()
    for name, V in [("exp29_neox_c0", 50432), ("exp29_bpe8k_c0", 8192)]:
        g = d29_c[d29_c["V"] == V].sort_values("width")
        part_a[name] = bootstrap_ucl_1d(g["nonemb"].values, g["y"].values, B=400, seed=305, E_min=0.0)
        print(f"{name}:", part_a[name])

    print("=== Part 30B: Exact Bootstrap 95% CIs on c for M_AV(c) vs M1(c) ===")
    part_b: dict[str, Any] = {}
    for kind_name, mask in [("e5_cool20", df_e5["kind"] == "cool@20"), ("e5_const20", (df_e5["kind"] == "const") & np.isclose(df_e5["tpp"], 20.0))]:
        sub = df_e5[mask].groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y"]].mean()
        part_b[kind_name] = dict(
            M1_c=bootstrap_c_ci(sub["nonemb"].values, sub["emb"].values, sub["V"].values, sub["y"].values, per_vocab_A=False, B=200, seed=310),
            M_AV_c=bootstrap_c_ci(sub["nonemb"].values, sub["emb"].values, sub["V"].values, sub["y"].values, per_vocab_A=True, B=200, seed=311),
        )
        print(kind_name, part_b[kind_name])

    # Exp 29 M1(c) vs M_AV(c) CI on c
    part_b["exp29_cool"] = dict(
        M1_c=bootstrap_c_ci(d29_c["nonemb"].values, d29_c["emb"].values, d29_c["V"].values, d29_c["y"].values, per_vocab_A=False, B=200, seed=312),
        M_AV_c=bootstrap_c_ci(d29_c["nonemb"].values, d29_c["emb"].values, d29_c["V"].values, d29_c["y"].values, per_vocab_A=True, B=200, seed=313),
    )
    print("exp29_cool", part_b["exp29_cool"])

    summary = dict(controls=dict(G30_1=g1), part_a_equivalence_ucls=part_a, part_b_c_cis=part_b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
