"""Experiment 35 Analysis:
Deconfounded Matched-D/N_nonemb + Controlled-Steps Ladder (8 widths x 5 seeds x 3 budgets = 40 runs, 120 evals).
Runs:
1. Synthetic Control Gate G35-1 on the exact 8-width x 3-budget design (exact-margin Type-I error at Delta=0.05).
2. Seed-SD & budget fidelity audit (H35-1).
3. Whole-width wild-cluster nested LRT at c=0, c=0.04, c=1.0 (H35-2).
4. Exact unanchored bootstrap profile-LRT test-inversion bounds Delta_inv,95(delta) across delta in {0.35, 0.50, 0.67, 1.00}
   on BOTH 2D joint surface (n=24 cell means & n=120 runs, wild-cluster and iid) AND 1D r=24 constant-S=2208 slice (n=40 & n=8),
   plus unconstrained-sign B diagnostic (H35-3).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
EXP32 = ROOT / "experiments" / "32_unanchored_test_inversion_equivalence_start_27Dec2026"
for p in (ROOT, EXP26, EXP32):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from part_b_crosscorpus import wild_cluster_lrt  # noqa: E402
from run_exp32 import (  # noqa: E402
    fit_1d_constrained,
    fit_1d_free,
    fit_joint_free,
    invert_test_upper_bound,
    test_h0_1d,
    test_h0_joint,
)

RAW = HERE / "raw"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)


def unconstrained_B_sign_joint(N: np.ndarray, D: np.ndarray, y: np.ndarray, delta: float = 0.67, E_min: float = 1.0) -> dict[str, float]:
    """Check unconstrained sign of fast term B (allowing B < 0) to detect negative-curvature artifacts."""
    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    Dr = np.asarray(D, dtype=float) / 1e9
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    def solve_ols(al: float, gm: float):
        X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta)), Dr ** (-gm)])
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        if coef[0] < E_min:
            X2 = np.column_stack([Nr ** (-al), Nr ** (-(al + delta)), Dr ** (-gm)])
            c2, *_ = np.linalg.lstsq(X2, yv - E_min, rcond=None)
            coef = np.array([E_min, c2[0], c2[1], c2[2]])
        rss = float(np.sum((yv - X @ coef) ** 2))
        return rss, coef

    best = (1e18, 0.25, 0.35, None)
    for al in np.linspace(0.05, 0.65, 9):
        for gm in np.linspace(0.08, 0.65, 9):
            rss, coef = solve_ols(float(al), float(gm))
            if rss < best[0]:
                best = (rss, float(al), float(gm), coef)

    r = minimize(
        lambda p: solve_ols(float(p[0]), float(p[1]))[0] if (0.02 <= p[0] <= 1.5 and 0.02 <= p[1] <= 1.5) else 1e18,
        [best[1], best[2]],
        method="Nelder-Mead",
        options={"xatol": 2e-4, "maxiter": 150},
    )
    al, gm = float(np.clip(r.x[0], 0.02, 1.5)), float(np.clip(r.x[1], 0.02, 1.5))
    rss, coef = solve_ols(al, gm)
    return dict(
        alpha=al,
        gamma=gm,
        E=float(coef[0]),
        A=float(coef[1]),
        delta_fast_unconstrained=float(coef[2]),
        G=float(coef[3]),
        rss=rss,
    )


def test_h0_1d_cluster(
    N: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    delta: float,
    delta0: float,
    B: int = 250,
    seed: int = 35,
    E_min: float = 1.0,
) -> dict[str, float]:
    f0 = fit_1d_constrained(N, y, delta=delta, delta0=delta0, E_min=E_min)
    ff = fit_1d_free(N, y, delta=delta, E_min=E_min)
    n = len(y)
    t_obs = float(n * math.log(max(f0["rss"], 1e-15) / max(ff["rss"], 1e-15))) if ff["delta_hat"] < delta0 else 0.0
    t_obs = max(0.0, t_obs)
    res_free = y - ff["yhat"]
    uniq = np.unique(clusters)
    scale = math.sqrt(len(uniq) / max(len(uniq) - 4, 1))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(B):
        w = np.ones(n, dtype=float)
        for u in uniq:
            w[clusters == u] = rng.choice([-1.0, 1.0])
        yb = f0["yhat"] + res_free * scale * w
        b0 = fit_1d_constrained(N, yb, delta=delta, delta0=delta0, E_min=E_min)
        bf = fit_1d_free(N, yb, delta=delta, E_min=E_min)
        tb = float(n * math.log(max(b0["rss"], 1e-15) / max(bf["rss"], 1e-15))) if bf["delta_hat"] < delta0 else 0.0
        if tb >= t_obs - 1e-12:
            ge += 1
    p_val = float((ge + 1) / (B + 1))
    return dict(delta0=delta0, delta_hat=ff["delta_hat"], t_obs=t_obs, p_val=p_val, reject_h0=bool(p_val < 0.05))


def unconstrained_B_sign_1d(N: np.ndarray, y: np.ndarray, delta: float = 0.67, E_min: float = 1.0) -> dict[str, float]:
    from scipy.optimize import minimize_scalar

    Nr = np.asarray(N, dtype=float) / float(np.min(N))
    yv = np.asarray(y, dtype=float)
    ones = np.ones_like(Nr)

    def solve_ols(al: float):
        X = np.column_stack([ones, Nr ** (-al), Nr ** (-(al + delta))])
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        if coef[0] < E_min:
            X2 = np.column_stack([Nr ** (-al), Nr ** (-(al + delta))])
            c2, *_ = np.linalg.lstsq(X2, yv - E_min, rcond=None)
            coef = np.array([E_min, c2[0], c2[1]])
        return float(np.sum((yv - X @ coef) ** 2)), coef

    r = minimize_scalar(lambda al: solve_ols(float(al))[0], bounds=(0.02, 1.5), method="bounded")
    rss, coef = solve_ols(float(r.x))
    return dict(alpha=float(r.x), E=float(coef[0]), A=float(coef[1]), delta_fast_unconstrained=float(coef[2]), rmse=math.sqrt(rss / len(yv)))


def run_control_g35_1(N8: np.ndarray, sd_1d_real: float) -> dict[str, Any]:
    """Control Gate G35-1: Exact-margin Type-I error at Delta_true=0.05 on exact 8w x 3D joint & 1D n=40 designs."""
    N24 = np.repeat(N8, 3)
    D24 = np.concatenate([n * np.array([12.0, 24.0, 36.0]) for n in N8])
    Nr = N24 / float(np.min(N8))
    y_base = 1.8 + 3.2 * (Nr ** (-0.25)) + 0.425 * ((D24 / 1e9) ** (-0.384))
    delta = 0.67
    y_margin = y_base + 0.05 * (Nr ** (-(0.25 + delta)))

    N40 = np.repeat(N8, 5)
    Nr40 = N40 / float(np.min(N8))
    y_margin_40 = 1.8 + 3.2 * (Nr40 ** (-0.25)) + 0.05 * (Nr40 ** (-(0.25 + delta)))

    rng = np.random.default_rng(20261235)
    t1_iid, t1_cl, t1_1d40 = 0, 0, 0
    n_rep = 30
    se = 0.003
    for i in range(n_rep):
        y = y_margin + rng.normal(0.0, se, size=len(N24))
        r_iid = test_h0_joint(N24, D24, y, clusters=None, delta=delta, delta0=0.05, B=150, seed=1000 + i, E_min=1.0)
        r_cl = test_h0_joint(N24, D24, y, clusters=N24, delta=delta, delta0=0.05, B=150, seed=2000 + i, E_min=1.0)
        if r_iid["reject_h0"]:
            t1_iid += 1
        if r_cl["reject_h0"]:
            t1_cl += 1
        y40_sim = y_margin_40 + rng.normal(0.0, sd_1d_real, size=len(N40))
        r_40 = test_h0_1d(N40, y40_sim, delta=delta, delta0=0.05, B=150, seed=3000 + i, E_min=1.0)
        if r_40["reject_h0"]:
            t1_1d40 += 1
    # Synthetic null unanchored bound check at sd_seed=0.005 (se=0.005/sqrt(5)=0.00224) per PREREG G35-1
    grid_syn = [round(0.01 * k, 2) for k in range(1, 31)]
    y_null_syn = y_base + rng.normal(0.0, 0.005 / math.sqrt(5.0), size=len(N24))
    syn_b_iid = invert_test_upper_bound(
        lambda d0: test_h0_joint(N24, D24, y_null_syn, clusters=None, delta=delta, delta0=d0, B=150, seed=4001, E_min=1.0), grid_syn
    )
    syn_b_cl = invert_test_upper_bound(
        lambda d0: test_h0_joint(N24, D24, y_null_syn, clusters=N24, delta=delta, delta0=d0, B=150, seed=4002, E_min=1.0), grid_syn
    )
    return dict(
        n_rep=n_rep,
        margin_delta0=0.05,
        se=se,
        sd_1d_real=float(sd_1d_real),
        t1_iid=int(t1_iid),
        t1_width_cluster=int(t1_cl),
        t1_1d40_real_sd=int(t1_1d40),
        synthetic_null_bound_sd005_iid=syn_b_iid.get("delta_inv95"),
        synthetic_null_bound_sd005_cluster=syn_b_cl.get("delta_inv95"),
        pass_g35_1_iid=bool(t1_iid <= 4 and t1_1d40 <= 4 and (syn_b_iid.get("delta_inv95", 99) <= 0.05)),
        pass_g35_1_width_cluster=bool(t1_cl <= 4 and (syn_b_cl.get("delta_inv95", 99) <= 0.05)),
    )


def main() -> None:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        d = json.loads(p.read_text())
        j = d["job"]
        rows.append(dict(
            job_id=j["job_id"],
            w=int(j["w"]),
            d=int(j["d"]),
            h=int(j["h"]),
            bs=int(j["bs"]),
            lr=float(j["lr"]),
            seed=int(j["seed"]),
            N_nonemb=float(d["counts"]["N_nonemb"]),
            N_emb=float(d["counts"]["N_emb"]),
            D_r12=float(d["D_r12"]),
            D_r24=float(d["D_r24"]),
            D_r36=float(d["D_r36"]),
            ratio_r12=float(d["ratio_r12"]),
            ratio_r24=float(d["ratio_r24"]),
            ratio_r36=float(d["ratio_r36"]),
            y_r12_cool=float(d["evals"]["r12_cool"]),
            y_r24_cool=float(d["evals"]["r24_cool"]),
            y_r36_cool=float(d["evals"]["r36_cool"]),
            y_r12_const=float(d["evals"]["r12_const"]),
            y_r24_const=float(d["evals"]["r24_const"]),
            device=str(d["device"]),
            wall_s=float(d["wall_s"]),
        ))
    df = pd.DataFrame(rows).sort_values(["w", "seed"])
    assert len(df) == 40, f"Expected 40 Exp 35 runs, got {len(df)}"
    devices = sorted(df["device"].unique().tolist())
    assert len(devices) == 1, f"Expected single GPU type, got {devices}"

    widths = sorted(df["w"].unique().tolist())
    assert len(widths) == 8
    N8 = np.array([df[df["w"] == w]["N_nonemb"].iloc[0] for w in widths], dtype=float)

    # 1. Seed-SD & budget fidelity audit (needed to calibrate G35-1 at real SD)
    seed_audit = {}
    for col, rcol in [("y_r12_cool", "ratio_r12"), ("y_r24_cool", "ratio_r24"), ("y_r36_cool", "ratio_r36")]:
        sds = [float(df[df["w"] == w][col].std(ddof=1)) for w in widths]
        means = [float(df[df["w"] == w][col].mean()) for w in widths]
        seed_audit[col] = dict(
            per_width_mean={str(w): m for w, m in zip(widths, means)},
            per_width_sd={str(w): s for w, s in zip(widths, sds)},
            rms_sd=float(math.sqrt(np.mean(np.square(sds)))),
            mean_sd=float(np.mean(sds)),
            max_sd=float(np.max(sds)),
            ratio_min=float(df[rcol].min()),
            ratio_max=float(df[rcol].max()),
        )

    # 2. Control gate G35-1
    g35_1 = run_control_g35_1(N8, sd_1d_real=seed_audit["y_r24_cool"]["rms_sd"])

    # Build long-form 2D tables: n=120 individual runs AND n=24 cell means
    long_rows = []
    for _, r in df.iterrows():
        for tag, Dcol, ycol in [("r12", "D_r12", "y_r12_cool"), ("r24", "D_r24", "y_r24_cool"), ("r36", "D_r36", "y_r36_cool")]:
            long_rows.append(dict(
                w=int(r["w"]),
                seed=int(r["seed"]),
                budget=tag,
                N_nonemb=float(r["N_nonemb"]),
                N_emb=float(r["N_emb"]),
                D=float(r[Dcol]),
                y=float(r[ycol]),
            ))
    df120 = pd.DataFrame(long_rows)
    df24 = df120.groupby(["w", "budget"], as_index=False).agg(
        N_nonemb=("N_nonemb", "first"),
        N_emb=("N_emb", "first"),
        D=("D", "first"),
        y=("y", "mean"),
    ).sort_values(["w", "D"])

    # 3. Whole-width wild-cluster nested LRT at c in {0.0, 0.04, 1.0} on 2D surface (E >= 1.0)
    # Plus tolerance-guarded p_val (T_obs < 1e-6 with B==0 -> p=1.0) & LOWO joint RMSE (c=0 vs c=1)
    from part_b_crosscorpus import fit_joint1
    lrt_results = {}
    for c_val in (0.0, 0.04, 1.0):
        Nc24 = df24["N_nonemb"].values + c_val * df24["N_emb"].values
        lrt24 = wild_cluster_lrt(
            Nc24, df24["D"].values, df24["y"].values, df24["w"].values, E_min=1.0, B=199, seed=350 + int(100 * c_val)
        )
        lrt24["p_val_tol_guarded"] = 1.0 if (lrt24["T_obs"] < 1e-6 and lrt24["f2"]["B"] <= 1e-12) else lrt24["p_val"]
        Nc120 = df120["N_nonemb"].values + c_val * df120["N_emb"].values
        lrt120 = wild_cluster_lrt(
            Nc120, df120["D"].values, df120["y"].values, df120["w"].values, E_min=1.0, B=199, seed=450 + int(100 * c_val)
        )
        lrt120["p_val_tol_guarded"] = 1.0 if (lrt120["T_obs"] < 1e-6 and lrt120["f2"]["B"] <= 1e-12) else lrt120["p_val"]
        # LOWO-CV joint RMSE holding out all 3 budgets of each width together
        lowo_errs = []
        for w_out in widths:
            tr = df24[df24["w"] != w_out]
            te = df24[df24["w"] == w_out]
            f_tr = fit_joint1(tr["N_nonemb"].values + c_val * tr["N_emb"].values, tr["D"].values, tr["y"].values, E_min=1.0)
            Nc_te = (te["N_nonemb"].values + c_val * te["N_emb"].values) / 1e6
            D_te = te["D"].values / 1e9
            yhat_te = f_tr["E"] + f_tr["A"] * (Nc_te ** (-f_tr["alpha"])) + f_tr["G"] * (D_te ** (-f_tr["gamma"]))
            lowo_errs.extend((te["y"].values - yhat_te).tolist())
        lrt_results[f"c_{c_val:.2f}"] = dict(
            means_24=lrt24,
            runs_120=lrt120,
            lowo_joint_rmse=math.sqrt(float(np.mean(np.square(lowo_errs)))),
        )

    # 4. Exact Unanchored Bootstrap Profile-LRT Test-Inversion Bounds Delta_inv,95(delta) at c=0 (B=250)
    # Note: post-hoc 1D width-cluster bootstrap on n=40 was audited & REJECTED by controls-first gating
    # (23.3% synthetic Type-I error due to doubling within-width SS in denominator); only calibrated estimators kept.
    grid = [round(0.01 * k, 2) for k in range(1, 51)]
    deltas = [0.35, 0.50, 0.67, 1.00]
    inv_bounds = dict(
        joint24_width_cluster={},
        joint24_iid={},
        oned_r24_n40={},
        oned_r24_n40_Emin0={},
        oned_r24_n8={},
        oned_r24_n8_Emin0={},
    )

    N24 = df24["N_nonemb"].values
    D24 = df24["D"].values
    y24 = df24["y"].values
    w24 = df24["w"].values

    N40 = df["N_nonemb"].values
    y40 = df["y_r24_cool"].values
    df8 = df.groupby("w", as_index=False).agg(N_nonemb=("N_nonemb", "first"), y=("y_r24_cool", "mean")).sort_values("w")

    for dl in deltas:
        key = f"delta_{dl:.2f}"
        inv_bounds["joint24_width_cluster"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_joint(N24, D24, y24, clusters=w24, delta=dl, delta0=d0, B=250, seed=3501, E_min=1.0), grid
        )
        inv_bounds["joint24_iid"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_joint(N24, D24, y24, clusters=None, delta=dl, delta0=d0, B=250, seed=3502, E_min=1.0), grid
        )
        inv_bounds["oned_r24_n40"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_1d(N40, y40, delta=dl, delta0=d0, B=250, seed=3503, E_min=1.0), grid
        )
        inv_bounds["oned_r24_n40_Emin0"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_1d(N40, y40, delta=dl, delta0=d0, B=250, seed=3503, E_min=0.0), grid
        )
        inv_bounds["oned_r24_n8"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_1d(df8["N_nonemb"].values, df8["y"].values, delta=dl, delta0=d0, B=250, seed=3504, E_min=1.0), grid
        )
        inv_bounds["oned_r24_n8_Emin0"][key] = invert_test_upper_bound(
            lambda d0, dl=dl: test_h0_1d(df8["N_nonemb"].values, df8["y"].values, delta=dl, delta0=d0, B=250, seed=3504, E_min=0.0), grid
        )

    # Also check unconstrained-sign B diagnostic & c=0 vs c=1 1D/2D fit RMSE
    unconstrained_diag = dict(
        joint24={f"delta_{dl:.2f}": unconstrained_B_sign_joint(N24, D24, y24, delta=dl, E_min=1.0) for dl in deltas},
        oned40={f"delta_{dl:.2f}": unconstrained_B_sign_1d(N40, y40, delta=dl, E_min=1.0) for dl in deltas},
    )
    fit_c0_j24 = fit_joint_free(N24, D24, y24, delta=0.67, E_min=1.0)
    fit_c0_1d40 = fit_1d_free(N40, y40, delta=0.67, E_min=1.0)
    fit_c1_1d40 = fit_1d_free(N40 + df["N_emb"].values, y40, delta=0.67, E_min=1.0)

    b_j24_cl_67 = inv_bounds["joint24_width_cluster"]["delta_0.67"].get("delta_inv95", float("nan"))
    b_j24_iid_67 = inv_bounds["joint24_iid"]["delta_0.67"].get("delta_inv95", float("nan"))
    b_1d40_67 = inv_bounds["oned_r24_n40"]["delta_0.67"].get("delta_inv95", float("nan"))

    summary = dict(
        n_runs=int(len(df)),
        n_evals=int(len(df120)),
        widths=widths,
        N_nonemb_span=float(N8.max() / N8.min()),
        devices=devices,
        control_G35_1=g35_1,
        seed_audit=seed_audit,
        wild_cluster_lrt=lrt_results,
        unanchored_bounds_c0=inv_bounds,
        unconstrained_B_diag=unconstrained_diag,
        fit_summary_c0=dict(
            joint24_delta_hat=float(fit_c0_j24["delta_hat"]),
            joint24_rmse=math.sqrt(fit_c0_j24["rss"] / len(y24)),
            joint24_alpha=float(fit_c0_j24["alpha"]),
            joint24_gamma=float(fit_c0_j24["gamma"]),
            joint24_E=float(fit_c0_j24["E"]),
            oned40_delta_hat=float(fit_c0_1d40["delta_hat"]),
            oned40_rmse=math.sqrt(fit_c0_1d40["rss"] / len(y40)),
            oned40_c1_delta_hat=float(fit_c1_1d40["delta_hat"]),
            oned40_c1_rmse=math.sqrt(fit_c1_1d40["rss"] / len(y40)),
        ),
        hypotheses=dict(
            H35_1_rms_sd_r24_lt_0015=bool(seed_audit["y_r24_cool"]["rms_sd"] < 0.015),
            H35_2_c0_null_p_gt_005=bool(lrt_results["c_0.00"]["means_24"]["p_val_tol_guarded"] > 0.05),
            H35_2_c1_joint_rejects=bool(lrt_results["c_1.00"]["means_24"]["p_val"] < 0.05),
            H35_3_joint_cl_bound_le_005=bool(not math.isnan(b_j24_cl_67) and b_j24_cl_67 <= 0.05),
            H35_3_joint_iid_bound_le_005=bool(not math.isnan(b_j24_iid_67) and b_j24_iid_67 <= 0.05),
            H35_3_oned40_bound_le_005=bool(not math.isnan(b_1d40_67) and b_1d40_67 <= 0.05),
        ),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
