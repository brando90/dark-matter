"""Experiment 33 analysis:
- Part 33A: Causal 2x2 separation of Tokens D vs Gradient Steps S (8 runs, 2 seeds/cell)
  tested against preregistered quantitative rivals: Rival 1 (Pure Chinchilla Token Law, Theorem 3),
  Rival 2 (Pure Step Law), and Rival 3 (Additive Token + Step Variance Decomposition).
- Part 33B: Genuinely non-Attention SSM (NonAttentionSSMLM, 4 widths x tied/untied = 8 runs)
  testing c=0 vs c=0.04 (live alternative) vs c=1.0 on pooled (free-E & fixed-E=1.8) and
  strictly out-of-sample cross-tie RMSE.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

G_E5 = 0.425343
GAMMA_E5 = 0.384437


def fit_1d_free_E(N: np.ndarray, y: np.ndarray) -> dict[str, float]:
    Nm = np.asarray(N, dtype=float) / 1e6
    yv = np.asarray(y, dtype=float)

    def resid(p):
        E, A, alpha = p
        return (E + A * (Nm ** (-alpha))) - yv

    best = None
    for x0 in ([1.5, 3.5, 0.20], [2.0, 3.0, 0.12], [0.5, 4.5, 0.08]):
        r = least_squares(resid, x0=x0, bounds=([0.0, 0.0, 0.01], [10.0, 50.0, 2.0]), max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    E, A, alpha = [float(x) for x in best.x]
    yhat = E + A * (Nm ** (-alpha))
    return dict(E=E, A=A, alpha=alpha, rmse=math.sqrt(float(np.mean((yv - yhat) ** 2))))


def fit_1d_fixed_E(N: np.ndarray, y: np.ndarray, E_fixed: float = 1.8) -> dict[str, float]:
    Nm = np.asarray(N, dtype=float) / 1e6
    yv = np.asarray(y, dtype=float)

    def resid(p):
        A, alpha = p
        return (E_fixed + A * (Nm ** (-alpha))) - yv

    best = None
    for x0 in ([3.5, 0.20], [4.5, 0.12], [2.5, 0.30]):
        r = least_squares(resid, x0=x0, bounds=([0.0, 0.01], [50.0, 2.0]), max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    A, alpha = [float(x) for x in best.x]
    yhat = E_fixed + A * (Nm ** (-alpha))
    return dict(E=E_fixed, A=A, alpha=alpha, rmse=math.sqrt(float(np.mean((yv - yhat) ** 2))))


def cross_tie_oos_rmse(N_t: np.ndarray, y_t: np.ndarray, N_u: np.ndarray, y_u: np.ndarray, E_fixed: float = 1.8) -> float:
    ft = fit_1d_fixed_E(N_t, y_t, E_fixed=E_fixed)
    pred_u = E_fixed + ft["A"] * ((np.asarray(N_u, dtype=float) / 1e6) ** (-ft["alpha"]))
    fu = fit_1d_fixed_E(N_u, y_u, E_fixed=E_fixed)
    pred_t = E_fixed + fu["A"] * ((np.asarray(N_t, dtype=float) / 1e6) ** (-fu["alpha"]))
    return math.sqrt(float(np.mean(np.concatenate([y_u - pred_u, y_t - pred_t]) ** 2)))


def main() -> None:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        d = json.loads(p.read_text())
        j = d["job"]
        rows.append(dict(
            job_id=j["job_id"],
            part=j["part"],
            cell=j.get("cell", ""),
            arch=j["arch"],
            w=int(j["w"]),
            d=int(j["d"]),
            tie=j["tie"],
            steps=int(d["steps"]),
            bs=int(d["bs"]),
            seed=int(j["seed"]),
            N_nonemb=float(d["counts"]["N_nonemb"]),
            N_emb=float(d["counts"]["N_emb"]),
            D_tokens=float(d["D_tokens"]),
            D_ref_tokens=float(d["D_ref_tokens"]),
            y=float(d["val_y_ref_nats"]),
            device=str(d["device"]),
            wall_s=float(d["wall_s"]),
        ))
    df = pd.DataFrame(rows)
    assert len(df) == 16, f"Expected 16 Exp 33 runs, got {len(df)}"
    devices = sorted(df["device"].unique().tolist())
    assert len(devices) == 1, f"Expected single device, got {devices}"

    # --- Part 33A: Causal 2x2 Tokens D vs Steps S ---
    da = df[df["part"] == "33A"].copy()
    cell_stats = {}
    for cell, g in da.groupby("cell"):
        vals = g["y"].values
        cell_stats[cell] = dict(
            n=int(len(vals)),
            mean=float(np.mean(vals)),
            sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            se=float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
            D_ref_tokens=float(g["D_ref_tokens"].iloc[0]),
            steps=int(g["steps"].iloc[0]),
            bs=int(g["bs"].iloc[0]),
        )
    y00 = cell_stats["d12_s1024"]["mean"]
    y10 = cell_stats["d36_s1024"]["mean"]  # 3x tokens, SAME steps
    y01 = cell_stats["d12_s3072"]["mean"]  # SAME tokens, 3x steps
    y11 = cell_stats["d36_s3072"]["mean"]  # 3x tokens, 3x steps

    # Main effects & interaction
    delta_D_at_s1024 = y10 - y00
    delta_D_at_s3072 = y11 - y01
    main_D = 0.5 * (delta_D_at_s1024 + delta_D_at_s3072)

    delta_S_at_d12 = y01 - y00
    delta_S_at_d36 = y11 - y10
    main_S = 0.5 * (delta_S_at_d12 + delta_S_at_d36)

    interaction = (y11 - y10) - (y01 - y00)
    total_shift = y11 - y00

    # Quantitative rivals on the 3 non-baseline cell shifts relative to (d12, s1024):
    # obs_shifts = [y10 - y00, y01 - y00, y11 - y00]
    D_lo = cell_stats["d12_s1024"]["D_ref_tokens"] / 1e9
    D_hi = cell_stats["d36_s1024"]["D_ref_tokens"] / 1e9
    pred_thm3_D = float(G_E5 * ((D_hi ** (-GAMMA_E5)) - (D_lo ** (-GAMMA_E5))))

    obs_vec = np.array([y10 - y00, y01 - y00, y11 - y00])
    # Rival 1: Pure Chinchilla Token Law (Theorem 3) -> [pred_thm3_D, 0, pred_thm3_D]
    r1_vec = np.array([pred_thm3_D, 0.0, pred_thm3_D])
    # Rival 2: Pure Step Law (same magnitude along S instead of D) -> [0, pred_thm3_D, pred_thm3_D]
    r2_vec = np.array([0.0, pred_thm3_D, pred_thm3_D])
    # Rival 3: Equal 50/50 split -> [0.5*pred_thm3_D, 0.5*pred_thm3_D, pred_thm3_D]
    r3_vec = np.array([0.5 * pred_thm3_D, 0.5 * pred_thm3_D, pred_thm3_D])

    mae_r1_token = float(np.mean(np.abs(obs_vec - r1_vec)))
    mae_r2_step = float(np.mean(np.abs(obs_vec - r2_vec)))
    mae_r3_equal = float(np.mean(np.abs(obs_vec - r3_vec)))

    denom_main = abs(main_D) + abs(main_S)
    frac_tokens = abs(main_D) / max(denom_main, 1e-12)
    frac_steps = abs(main_S) / max(denom_main, 1e-12)

    part_a = dict(
        n_runs=int(len(da)),
        cells=cell_stats,
        delta_D_at_s1024=delta_D_at_s1024,
        delta_D_at_s3072=delta_D_at_s3072,
        main_effect_tokens_D=main_D,
        delta_S_at_d12=delta_S_at_d12,
        delta_S_at_d36=delta_S_at_d36,
        main_effect_steps_S=main_S,
        interaction_DxS=interaction,
        total_shift_d36s3072_minus_d12s1024=total_shift,
        frac_explained_by_tokens=frac_tokens,
        frac_explained_by_steps=frac_steps,
        pred_thm3_D=pred_thm3_D,
        mae_rival1_pure_token_thm3=mae_r1_token,
        mae_rival2_pure_step=mae_r2_step,
        mae_rival3_equal_split=mae_r3_equal,
        token_beats_step_rival=bool(mae_r1_token < mae_r2_step),
    )

    # --- Part 33B: Genuinely Non-Attention SSM (4 widths x tied/untied = 8 runs) ---
    db = df[df["part"] == "33B"].copy().sort_values(["w", "tie"])
    tie_diffs = []
    for w, g in db.groupby("w"):
        yt = float(g[g["tie"] == "tied"]["y"].iloc[0])
        yu = float(g[g["tie"] == "untied"]["y"].iloc[0])
        tie_diffs.append(dict(
            w=int(w),
            N_nonemb=float(g["N_nonemb"].iloc[0]),
            N_emb_tied=float(g[g["tie"] == "tied"]["N_emb"].iloc[0]),
            N_emb_untied=float(g[g["tie"] == "untied"]["N_emb"].iloc[0]),
            y_tied=yt,
            y_untied=yu,
            delta_untied_minus_tied=yu - yt,
        ))
    mean_tie = float(np.mean([x["delta_untied_minus_tied"] for x in tie_diffs]))

    dt = db[db["tie"] == "tied"].sort_values("w")
    du = db[db["tie"] == "untied"].sort_values("w")
    c_results = {}
    for c_val in (0.0, 0.04, 1.0):
        Nc = db["N_nonemb"].values + c_val * db["N_emb"].values
        Nt = dt["N_nonemb"].values + c_val * dt["N_emb"].values
        Nu = du["N_nonemb"].values + c_val * du["N_emb"].values
        f_free = fit_1d_free_E(Nc, db["y"].values)
        f_fix = fit_1d_fixed_E(Nc, db["y"].values, E_fixed=1.8)
        oos = cross_tie_oos_rmse(Nt, dt["y"].values, Nu, du["y"].values, E_fixed=1.8)
        c_results[f"c_{c_val:.2f}"] = dict(
            pooled_free_E_rmse=f_free["rmse"],
            pooled_fixed_E_rmse=f_fix["rmse"],
            oos_crosstie_rmse=oos,
        )

    part_b = dict(
        n_runs=int(len(db)),
        widths=sorted(db["w"].unique().tolist()),
        tie_diffs=tie_diffs,
        mean_delta_untied_minus_tied=mean_tie,
        c_comparison=c_results,
        ratio_c1_over_c0_oos=c_results["c_1.00"]["oos_crosstie_rmse"] / max(c_results["c_0.00"]["oos_crosstie_rmse"], 1e-12),
        ratio_c004_over_c0_oos=c_results["c_0.04"]["oos_crosstie_rmse"] / max(c_results["c_0.00"]["oos_crosstie_rmse"], 1e-12),
        c0_beats_c1_oos=bool(c_results["c_0.00"]["oos_crosstie_rmse"] < c_results["c_1.00"]["oos_crosstie_rmse"]),
        c0_beats_c004_oos=bool(c_results["c_0.00"]["oos_crosstie_rmse"] < c_results["c_0.04"]["oos_crosstie_rmse"]),
    )

    summary = dict(n_total_runs=int(len(df)), devices=devices, part_33A=part_a, part_33B=part_b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
