"""Experiment 31 analysis:
- Part 31A: Same-hardware randomized dual-D causal intervention (D = 20 vs 60 N_nonemb) on mercury2 GPU 9.
- Part 31B: Second architecture family — Sparse MoE Transformer (4 experts, top-2) untying invariance & c=0 vs c=1 RMSE.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RAW = HERE / "raw"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

# E5 joint (G, gamma) from Exp 28 / Exp 24 (D in billions, N in millions)
G_E5 = 0.425343
GAMMA_E5 = 0.384437


def fit_1d_powerlaw(N: np.ndarray, y: np.ndarray) -> dict[str, float]:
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
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    return dict(E=E, A=A, alpha=alpha, rmse=rmse)


def fit_1d_powerlaw_fixed_E(N: np.ndarray, y: np.ndarray, E_fixed: float = 1.8) -> dict[str, float]:
    """2-parameter (A, alpha) power law with fixed E=1.8 so 3-width MoE has >= 1 DOF on width means."""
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
    rmse = math.sqrt(float(np.mean((yv - yhat) ** 2)))
    return dict(E=E_fixed, A=A, alpha=alpha, rmse=rmse)


def cross_tie_oos_rmse(N_tied: np.ndarray, y_tied: np.ndarray, N_untied: np.ndarray, y_untied: np.ndarray, E_fixed: float = 1.8) -> float:
    """Strictly out-of-sample cross-tie RMSE: fit 2-param (A, alpha) on tied -> predict untied, and vice versa."""
    f_t = fit_1d_powerlaw_fixed_E(N_tied, y_tied, E_fixed=E_fixed)
    pred_u = E_fixed + f_t["A"] * ((np.asarray(N_untied, dtype=float) / 1e6) ** (-f_t["alpha"]))
    f_u = fit_1d_powerlaw_fixed_E(N_untied, y_untied, E_fixed=E_fixed)
    pred_t = E_fixed + f_u["A"] * ((np.asarray(N_tied, dtype=float) / 1e6) ** (-f_u["alpha"]))
    errs = np.concatenate([y_untied - pred_u, y_tied - pred_t])
    return math.sqrt(float(np.mean(errs ** 2)))


def load_runs() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        d = json.loads(p.read_text())
        m = d["meta"]
        e = d["evals"][0]
        job_id = p.parent.name
        rows.append(dict(
            job_id=job_id,
            part="31A" if job_id.startswith("p31a_") else "31B",
            arch=m["arch"],
            width=int(m["args"]["width"]),
            depth=int(m["args"]["depth"]),
            vocab_name=m["args"]["vocab_name"],
            V=int(m["V"]),
            tie=m["args"]["tie"],
            d_mult=float(m["d_mult"]),
            nonemb=float(m.get("nonemb", m.get("N_nonemb", m["N_nonemb_dense"]))),
            nonemb_active=float(m.get("nonemb_active", m.get("N_nonemb", m.get("nonemb", m["N_nonemb_dense"])))),
            nonemb_total=float(m.get("nonemb_total", m.get("N_nonemb_total", m.get("nonemb", m["N_nonemb_dense"])))),
            emb=float(m.get("emb", m.get("N_emb"))),
            N_nonemb_dense=float(m["N_nonemb_dense"]),
            D_ref=float(m["D_bytes"]) / float(m["bpt_ref"]),
            total_steps=int(m["total_steps"]),
            warmup_steps=int(m["warmup_steps"]),
            device=m["device"],
            wall_s=float(m["wall_s"]),
            y=float(e["y"]),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    df = load_runs()
    assert len(df) == 12, f"Expected 12 runs, got {len(df)}"
    devices = sorted(df["device"].unique().tolist())
    assert len(devices) == 1, f"Expected single GPU device, got {devices}"

    # --- Part 31A: Same-hardware randomized dual-D intervention ---
    d_a = df[df["part"] == "31A"].copy()
    pairs = []
    for (w, vname), g in d_a.groupby(["width", "vocab_name"]):
        r20 = g[np.isclose(g["d_mult"], 20.0)].iloc[0]
        r60 = g[np.isclose(g["d_mult"], 60.0)].iloc[0]
        obs_shift = float(r60["y"] - r20["y"])
        pred_shift = float(G_E5 * (((r60["D_ref"] / 1e9) ** (-GAMMA_E5)) - ((r20["D_ref"] / 1e9) ** (-GAMMA_E5))))
        pairs.append(dict(
            width=int(w),
            vocab_name=str(vname),
            N_nonemb=float(r20["nonemb"]),
            D_ref_20=float(r20["D_ref"]),
            D_ref_60=float(r60["D_ref"]),
            y_d20=float(r20["y"]),
            y_d60=float(r60["y"]),
            obs_shift_d60_minus_d20=obs_shift,
            pred_thm3_shift=pred_shift,
            abs_err_thm3=abs(obs_shift - pred_shift),
            abs_err_zero_rival=abs(obs_shift),
        ))
    n_neg = sum(1 for p in pairs if p["obs_shift_d60_minus_d20"] < 0)
    mae_thm3 = float(np.mean([p["abs_err_thm3"] for p in pairs]))
    mae_zero = float(np.mean([p["abs_err_zero_rival"] for p in pairs]))
    part_a = dict(
        n_runs=int(len(d_a)),
        devices=sorted(d_a["device"].unique().tolist()),
        pairs=pairs,
        n_negative_shifts=n_neg,
        mae_thm3=mae_thm3,
        mae_zero_rival=mae_zero,
        h31_a_pass=bool(n_neg == 3 and mae_thm3 < mae_zero),
    )

    # --- Part 31B: Second architecture family — Sparse MoE (4 experts, top-2) ---
    d_b = df[df["part"] == "31B"].copy().sort_values(["width", "tie"])
    tie_diffs = []
    for w, g in d_b.groupby("width"):
        yt = float(g[g["tie"] == "tied"]["y"].iloc[0])
        yu = float(g[g["tie"] == "untied"]["y"].iloc[0])
        tie_diffs.append(dict(
            width=int(w),
            nonemb_active=float(g["nonemb_active"].iloc[0]),
            nonemb_total=float(g["nonemb_total"].iloc[0]),
            emb_tied=float(g[g["tie"] == "tied"]["emb"].iloc[0]),
            emb_untied=float(g[g["tie"] == "untied"]["emb"].iloc[0]),
            y_tied=yt,
            y_untied=yu,
            delta_untied_minus_tied=yu - yt,
        ))
    mean_tie_diff = float(np.mean([x["delta_untied_minus_tied"] for x in tie_diffs]))

    f_c0_act = fit_1d_powerlaw(d_b["nonemb_active"].values, d_b["y"].values)
    f_c1_act = fit_1d_powerlaw(d_b["nonemb_active"].values + d_b["emb"].values, d_b["y"].values)
    f_c0_tot = fit_1d_powerlaw(d_b["nonemb_total"].values, d_b["y"].values)
    f_c1_tot = fit_1d_powerlaw(d_b["nonemb_total"].values + d_b["emb"].values, d_b["y"].values)

    # Non-0-DOF checks (addressing 3-width 0-DOF interpolation bias under 3-param c=0):
    # (1) 2-param fixed-E=1.8 pooled RMSE (>=1 DOF on width means, 4 residual DOF)
    f2_c0_act = fit_1d_powerlaw_fixed_E(d_b["nonemb_active"].values, d_b["y"].values, E_fixed=1.8)
    f2_c1_act = fit_1d_powerlaw_fixed_E(d_b["nonemb_active"].values + d_b["emb"].values, d_b["y"].values, E_fixed=1.8)
    f2_c0_tot = fit_1d_powerlaw_fixed_E(d_b["nonemb_total"].values, d_b["y"].values, E_fixed=1.8)
    f2_c1_tot = fit_1d_powerlaw_fixed_E(d_b["nonemb_total"].values + d_b["emb"].values, d_b["y"].values, E_fixed=1.8)

    # (2) Strictly out-of-sample cross-tie RMSE: fit tied -> predict untied, and vice versa
    dt = d_b[d_b["tie"] == "tied"].sort_values("width")
    du = d_b[d_b["tie"] == "untied"].sort_values("width")
    oos_c0_act = cross_tie_oos_rmse(dt["nonemb_active"].values, dt["y"].values, du["nonemb_active"].values, du["y"].values)
    oos_c1_act = cross_tie_oos_rmse(dt["nonemb_active"].values + dt["emb"].values, dt["y"].values, du["nonemb_active"].values + du["emb"].values, du["y"].values)
    oos_c0_tot = cross_tie_oos_rmse(dt["nonemb_total"].values, dt["y"].values, du["nonemb_total"].values, du["y"].values)
    oos_c1_tot = cross_tie_oos_rmse(dt["nonemb_total"].values + dt["emb"].values, dt["y"].values, du["nonemb_total"].values + du["emb"].values, du["y"].values)

    part_b = dict(
        n_runs=int(len(d_b)),
        devices=sorted(d_b["device"].unique().tolist()),
        tie_diffs=tie_diffs,
        mean_delta_untied_minus_tied=mean_tie_diff,
        c0_active_rmse=f_c0_act["rmse"],
        c1_active_rmse=f_c1_act["rmse"],
        ratio_c1_over_c0_active=f_c1_act["rmse"] / max(f_c0_act["rmse"], 1e-12),
        c0_total_rmse=f_c0_tot["rmse"],
        c1_total_rmse=f_c1_tot["rmse"],
        ratio_c1_over_c0_total=f_c1_tot["rmse"] / max(f_c0_tot["rmse"], 1e-12),
        fixed_E_c0_active_rmse=f2_c0_act["rmse"],
        fixed_E_c1_active_rmse=f2_c1_act["rmse"],
        fixed_E_ratio_active=f2_c1_act["rmse"] / max(f2_c0_act["rmse"], 1e-12),
        fixed_E_c0_total_rmse=f2_c0_tot["rmse"],
        fixed_E_c1_total_rmse=f2_c1_tot["rmse"],
        fixed_E_ratio_total=f2_c1_tot["rmse"] / max(f2_c0_tot["rmse"], 1e-12),
        oos_crosstie_c0_active_rmse=oos_c0_act,
        oos_crosstie_c1_active_rmse=oos_c1_act,
        oos_crosstie_ratio_active=oos_c1_act / max(oos_c0_act, 1e-12),
        oos_crosstie_c0_total_rmse=oos_c0_tot,
        oos_crosstie_c1_total_rmse=oos_c1_tot,
        oos_crosstie_ratio_total=oos_c1_tot / max(oos_c0_tot, 1e-12),
        h31_b_pass=bool(
            abs(mean_tie_diff) < 0.10
            and f2_c0_act["rmse"] < f2_c1_act["rmse"]
            and f2_c0_tot["rmse"] < f2_c1_tot["rmse"]
            and oos_c0_act < oos_c1_act
            and oos_c0_tot < oos_c1_tot
        ),
    )

    summary = dict(n_total_runs=int(len(df)), devices=devices, part_31A=part_a, part_31B=part_b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
