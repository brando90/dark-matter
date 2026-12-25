"""Experiment 26C: Hypothesis 6 (RL scaling) / Anarres #122 Stage 1 CPU test on 32 Qwen3 Base trajectories.

Strictly READ-ONLY access to ~/anarres/experiments/mathematics/environment-utility/results/.
Trains ONLY on 1.7B, 4B, 8B; evaluates strictly held-out 14B RMSE, pairwise rank accuracy, and allocation regret.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ANARRES_G1 = Path("/Users/brandomiranda/anarres/experiments/mathematics/environment-utility/results/g1")
ANARRES_SCORES = Path("/Users/brandomiranda/anarres/experiments/mathematics/environment-utility/results/prospective/summary_scores.json")
SCALE_MAP = {"1p7": 1.7, "4b": 4.0, "8b": 8.0, "14b": 14.0}
CELLS = ("HH", "HL", "LH", "LL")


def load_rl_curves() -> pd.DataFrame:
    dfs = [
        pd.read_csv(ANARRES_G1 / "1p7b_4b_curves.csv"),
        pd.read_csv(ANARRES_G1 / "8b_curves.csv"),
        pd.read_csv(ANARRES_G1 / "14b_curves.csv"),
    ]
    df = pd.concat(dfs, ignore_index=True)
    df["N_B"] = df["scale"].map(SCALE_MAP).astype(float)
    df["err"] = 1.0 - df["mean_pass_at_1"].astype(float)
    return df


def _fit_rl_joint(df: pd.DataFrame, two_term_N: bool = False) -> dict:
    """Fit additive error law err(N, cell, step) = E_c + A_c * N^(-alpha) [+ B * N^(-beta)] + G_c * step^(-gamma)."""
    N = df["N_B"].values
    S = df["step"].values.astype(float) / 16.0
    y = df["err"].values
    C = np.column_stack([(df["cell_short"].values == c).astype(float) for c in CELLS])

    def build_X(alpha: float, gamma: float, delta: float | None = None):
        cols = [C, C * (N ** (-alpha))[:, None], C * (S ** (-gamma))[:, None]]
        if delta is not None:
            cols.append((N ** (-(alpha + delta)))[:, None])
        return np.column_stack(cols)

    def solve(X):
        norms = np.linalg.norm(X, axis=0)
        norms = np.where(norms > 0, norms, 1.0)
        cs, _ = nnls(X / norms, y)
        coef = cs / norms
        yhat = X @ coef
        return coef, float(np.sum((y - yhat) ** 2)), yhat

    if not two_term_N:
        def obj(p):
            a, g = float(p[0]), float(p[1])
            if not (0.05 <= a <= 2.5 and 0.05 <= g <= 2.5):
                return 1e18
            return solve(build_X(a, g))[1]

        best = (1e18, 0.5, 0.5)
        for a0 in (0.2, 0.5, 1.0):
            for g0 in (0.2, 0.6, 1.2):
                r = minimize(obj, [a0, g0], method="Nelder-Mead", options={"maxiter": 400})
                if r.fun < best[0]:
                    best = (float(r.fun), float(r.x[0]), float(r.x[1]))
        coef, rss, _ = solve(build_X(best[1], best[2]))
        return dict(alpha=best[1], gamma=best[2], delta=None, coef=coef.tolist(), rss=rss, rmse_pp=100.0 * math.sqrt(rss / len(y)))
    else:
        def obj2(p):
            a, g, d = float(p[0]), float(p[1]), float(p[2])
            if not (0.05 <= a <= 2.5 and 0.05 <= g <= 2.5 and 0.15 <= d <= 4.0):
                return 1e18
            return solve(build_X(a, g, d))[1]

        best = (1e18, 0.5, 0.5, 1.0)
        for a0 in (0.2, 0.6):
            for g0 in (0.3, 0.8):
                for d0 in (0.5, 1.5, 3.0):
                    r = minimize(obj2, [a0, g0, d0], method="Nelder-Mead", options={"maxiter": 500})
                    if r.fun < best[0]:
                        best = (float(r.fun), float(r.x[0]), float(r.x[1]), float(r.x[2]))
        coef, rss, _ = solve(build_X(best[1], best[2], best[3]))
        return dict(alpha=best[1], gamma=best[2], delta=best[3], coef=coef.tolist(), rss=rss, rmse_pp=100.0 * math.sqrt(rss / len(y)))


def _predict_rl_joint(fit: dict, df: pd.DataFrame) -> np.ndarray:
    N = df["N_B"].values
    S = df["step"].values.astype(float) / 16.0
    C = np.column_stack([(df["cell_short"].values == c).astype(float) for c in CELLS])
    cols = [C, C * (N ** (-fit["alpha"]))[:, None], C * (S ** (-fit["gamma"]))[:, None]]
    if fit["delta"] is not None:
        cols.append((N ** (-(fit["alpha"] + fit["delta"])))[:, None])
    X = np.column_stack(cols)
    err_pred = X @ np.array(fit["coef"])
    return 1.0 - err_pred  # predicted pass@1


def _eval_14b(df_14b: pd.DataFrame, pred_pass1: np.ndarray) -> dict:
    y_true = df_14b["mean_pass_at_1"].values
    rmse_pp = 100.0 * math.sqrt(float(np.mean((y_true - pred_pass1) ** 2)))
    # Pairwise rank accuracy & allocation regret across the 6 steps (comparing the 4 environments at each step)
    pw_correct, pw_total = 0, 0
    regrets = []
    for step in sorted(df_14b["step"].unique()):
        m = df_14b["step"].values == step
        yt = y_true[m]
        yp = pred_pass1[m]
        for i in range(len(yt)):
            for j in range(i + 1, len(yt)):
                if abs(yt[i] - yt[j]) > 1e-12:
                    pw_total += 1
                    if (yt[i] > yt[j]) == (yp[i] > yp[j]):
                        pw_correct += 1
        chosen = int(np.argmax(yp))
        regrets.append(100.0 * float(np.max(yt) - yt[chosen]))
    # Also final step=128
    m128 = df_14b["step"].values == 128
    rmse_128_pp = 100.0 * math.sqrt(float(np.mean((y_true[m128] - pred_pass1[m128]) ** 2)))
    return dict(
        curve_rmse_pp=rmse_pp,
        step128_rmse_pp=rmse_128_pp,
        pairwise_rank_accuracy_pct=100.0 * pw_correct / max(pw_total, 1),
        pairwise_correct=pw_correct,
        pairwise_total=pw_total,
        mean_allocation_regret_pp=float(np.mean(regrets)),
    )


def run_part_c() -> dict:
    t0 = time.time()
    df = load_rl_curves()
    anarres_baseline = json.loads(ANARRES_SCORES.read_text())

    tr = df[df["scale"].isin(["1p7", "4b", "8b"])].reset_index(drop=True)
    te = df[df["scale"] == "14b"].reset_index(drop=True)
    assert len(tr) == 72 and len(te) == 24, f"Unexpected counts: tr={len(tr)}, te={len(te)}"

    # Fit RL-1 (1-term N + step) and RL-2 (2-term N + step) on 1.7B, 4B, 8B ONLY
    f1 = _fit_rl_joint(tr, two_term_N=False)
    f2 = _fit_rl_joint(tr, two_term_N=True)
    p1 = _predict_rl_joint(f1, te)
    p2 = _predict_rl_joint(f2, te)

    # Also simple 1-term N-only (step-averaged / step-128) power law per cell (3 points -> 3 params, exact interpolation check)
    # and pooled delta_from_pi0 baseline (predict 14B gain = mean of 1.7B..8B gain)
    tr_gain = tr.groupby(["cell_short", "step"])["delta_from_pi0"].mean().to_dict()
    pi0_14b = float(np.mean(te["mean_pass_at_1"].values - te["delta_from_pi0"].values))
    p_const_gain = np.array([pi0_14b + tr_gain[(r.cell_short, r.step)] for r in te.itertuples()])

    eval_rl1 = _eval_14b(te, p1)
    eval_rl2 = _eval_14b(te, p2)
    eval_const_gain = _eval_14b(te, p_const_gain)

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        n_train_points=len(tr),
        n_test_14b_points=len(te),
        n_train_scales=3,
        identifiability_note="Training ladder has only 3 distinct model scales (1.7B, 4B, 8B); a 5-parameter 2-term N law is under-identified without pooling across environments/steps.",
        anarres_frozen_rho_H_14b=anarres_baseline["fourteen_b"],
        rl1_one_term_joint=dict(train_rmse_pp=f1["rmse_pp"], alpha=f1["alpha"], gamma=f1["gamma"], heldout_14b=eval_rl1),
        rl2_two_term_joint=dict(train_rmse_pp=f2["rmse_pp"], alpha=f2["alpha"], gamma=f2["gamma"], delta=f2["delta"], B_fast=f2["coef"][-1], heldout_14b=eval_rl2),
        const_gain_from_pi0_baseline=dict(pi0_14b=pi0_14b, heldout_14b=eval_const_gain),
        anarres_issue122_stage2_rfc_gate_met=bool(
            min(eval_rl1["curve_rmse_pp"], eval_rl2["curve_rmse_pp"]) <= anarres_baseline["fourteen_b"]["curve_rmse"]
            and min(eval_rl1["mean_allocation_regret_pp"], eval_rl2["mean_allocation_regret_pp"]) <= anarres_baseline["fourteen_b"]["mean_allocation_regret"]
        ),
    )
    (OUT_DIR / "part_c_rl_h6.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_part_c()
