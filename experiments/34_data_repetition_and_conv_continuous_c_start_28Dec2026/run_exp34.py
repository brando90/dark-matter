"""Experiment 34 Analysis:
- Part 34A: Multi-width, multi-seed GPU data-repetition arm at fixed (steps, bs, lr)
  (4 widths x 3 arms x 5 seeds = 60 runs).
- Part 34B: Continuous c in [0, 1] profiling and B=1000 DOF-scaled bootstrap 95% CIs on
  Non-Attention Gated Multi-Scale Causal-Conv Net (5 smooth widths x {tied, untied} x 3 seeds = 30 runs).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import least_squares, minimize_scalar

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)


def exact_sign_flip_p(diffs: np.ndarray, max_exact: int = 16, n_mc: int = 100_000, seed: int = 34) -> float:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    obs = abs(float(np.mean(d)))
    if n <= max_exact:
        # Exact enumeration over 2^n sign flips
        signs = np.array([[(1.0 if (m >> i) & 1 else -1.0) for i in range(n)] for m in range(1 << n)])
        means = np.abs(signs @ d) / n
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    ge = 0
    chunk = 10_000
    for _ in range(n_mc // chunk):
        s = rng.choice([-1.0, 1.0], size=(chunk, n))
        ge += int(np.sum(np.abs(s @ d) / n >= obs - 1e-12))
    return float((ge + 1) / (n_mc + 1))


def paired_summary(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    return dict(
        n=int(n),
        mean=mean,
        sd=sd,
        se=se,
        ci95=[mean - tcrit * se, mean + tcrit * se],
        n_neg=int(np.sum(d < 0.0)),
        p_signflip=exact_sign_flip_p(d),
    )


def fit_1d_free_E(N: np.ndarray, y: np.ndarray, E_min: float = 0.0) -> dict[str, Any]:
    Nm = np.asarray(N, dtype=float) / 1e6
    yv = np.asarray(y, dtype=float)

    def resid(p):
        E, A, alpha = p
        return (E + A * (Nm ** (-alpha))) - yv

    best = None
    for x0 in ([max(E_min + 0.5, 1.5), 3.5, 0.20], [max(E_min + 0.2, 2.0), 3.0, 0.12], [max(E_min + 0.1, 1.0), 4.5, 0.08]):
        r = least_squares(resid, x0=x0, bounds=([E_min, 0.0, 0.01], [10.0, 50.0, 2.0]), max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    E, A, alpha = [float(x) for x in best.x]
    yhat = E + A * (Nm ** (-alpha))
    rss = float(np.sum((yv - yhat) ** 2))
    return dict(E=E, A=A, alpha=alpha, rss=rss, rmse=math.sqrt(rss / len(yv)), yhat=yhat)


def fit_1d_fixed_E(N: np.ndarray, y: np.ndarray, E_fixed: float = 1.8) -> dict[str, Any]:
    Nm = np.asarray(N, dtype=float) / 1e6
    yv = np.asarray(y, dtype=float)

    def resid(p):
        A, alpha = p
        return (E_fixed + A * (Nm ** (-alpha))) - yv

    best = None
    for x0 in ([3.5, 0.20], [4.5, 0.12], [2.5, 0.30]):
        r = least_squares(resid, x0=x0, bounds=([0.0, 0.01], [50.0, 2.0]), max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    A, alpha = [float(x) for x in best.x]
    yhat = E_fixed + A * (Nm ** (-alpha))
    rss = float(np.sum((yv - yhat) ** 2))
    return dict(E=E_fixed, A=A, alpha=alpha, rss=rss, rmse=math.sqrt(rss / len(yv)), yhat=yhat)


def cross_tie_oos_rmse(
    Nt: np.ndarray, yt: np.ndarray, Nu: np.ndarray, yu: np.ndarray, free_E: bool = False, E_fixed: float = 1.8
) -> float:
    if free_E:
        ft = fit_1d_free_E(Nt, yt, E_min=1.0)
        pred_u = ft["E"] + ft["A"] * ((np.asarray(Nu, dtype=float) / 1e6) ** (-ft["alpha"]))
        fu = fit_1d_free_E(Nu, yu, E_min=1.0)
        pred_t = fu["E"] + fu["A"] * ((np.asarray(Nt, dtype=float) / 1e6) ** (-fu["alpha"]))
    else:
        ft = fit_1d_fixed_E(Nt, yt, E_fixed=E_fixed)
        pred_u = E_fixed + ft["A"] * ((np.asarray(Nu, dtype=float) / 1e6) ** (-ft["alpha"]))
        fu = fit_1d_fixed_E(Nu, yu, E_fixed=E_fixed)
        pred_t = E_fixed + fu["A"] * ((np.asarray(Nt, dtype=float) / 1e6) ** (-fu["alpha"]))
    return math.sqrt(float(np.mean(np.concatenate([yu - pred_u, yt - pred_t]) ** 2)))


def fit_continuous_c(N0: np.ndarray, Nemb: np.ndarray, y: np.ndarray, free_E: bool = True, E_min: float = 1.0, E_fixed: float = 1.8) -> dict[str, Any]:
    """Optimize continuous c in [0, 1] via coarse grid + bounded scalar refinement."""
    def obj(c: float) -> float:
        Nc = N0 + c * Nemb
        f = fit_1d_free_E(Nc, y, E_min=E_min) if free_E else fit_1d_fixed_E(Nc, y, E_fixed=E_fixed)
        return f["rss"]

    coarse = np.linspace(0.0, 1.0, 21)
    vals = [obj(float(c)) for c in coarse]
    idx = int(np.argmin(vals))
    lo = float(coarse[max(0, idx - 1)])
    hi = float(coarse[min(len(coarse) - 1, idx + 1)])
    r = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    c_hat = float(r.x)
    # Check exact boundary c=0 and c=1
    cand = [(c_hat, float(r.fun)), (0.0, obj(0.0)), (1.0, obj(1.0))]
    c_best, _ = min(cand, key=lambda x: x[1])
    Nc = N0 + c_best * Nemb
    f = fit_1d_free_E(Nc, y, E_min=E_min) if free_E else fit_1d_fixed_E(Nc, y, E_fixed=E_fixed)
    f["c_hat"] = float(c_best)
    return f


def bootstrap_continuous_c(
    N0: np.ndarray,
    Nemb: np.ndarray,
    y: np.ndarray,
    widths: np.ndarray | None = None,
    free_E: bool = True,
    B: int = 1000,
    seed: int = 340,
) -> dict[str, Any]:
    """Untruncated continuous c in [0, 1] DOF-scaled wild bootstrap (individual & width-clustered)."""
    base = fit_continuous_c(N0, Nemb, y, free_E=free_E, E_min=1.0, E_fixed=1.8)
    yhat = base["yhat"]
    resid = y - yhat
    n = len(y)
    k = 4 if free_E else 3
    rng = np.random.default_rng(seed)
    c_boots = np.empty(B, dtype=float)
    if widths is None:
        scale = math.sqrt(n / max(n - k, 1))
        for b in range(B):
            w = rng.choice([-1.0, 1.0], size=n)
            yb = yhat + resid * scale * w
            fb = fit_continuous_c(N0, Nemb, yb, free_E=free_E, E_min=1.0, E_fixed=1.8)
            c_boots[b] = fb["c_hat"]
    else:
        uniq = np.unique(widths)
        scale = math.sqrt(n / max(n - k, 1))
        for b in range(B):
            w = np.ones(n, dtype=float)
            for u in uniq:
                w[widths == u] = rng.choice([-1.0, 1.0])
            yb = yhat + resid * scale * w
            fb = fit_continuous_c(N0, Nemb, yb, free_E=free_E, E_min=1.0, E_fixed=1.8)
            c_boots[b] = fb["c_hat"]
    return dict(
        c_hat=float(base["c_hat"]),
        rmse=float(base["rmse"]),
        ci95=[float(np.percentile(c_boots, 2.5)), float(np.percentile(c_boots, 97.5))],
        frac_exact_zero=float(np.mean(c_boots <= 1e-4)),
        max_boot_c=float(np.max(c_boots)),
        median_boot_c=float(np.median(c_boots)),
        B=int(B),
    )


def nested_lowo_crosstie_rmse(db: pd.DataFrame, E_fixed: float = 1.8) -> dict[str, Any]:
    """Nested leave-one-width-out cross-tie RMSE (outer held-out width, inner c optimization) — zero selection leakage."""
    widths = sorted(db["w"].unique().tolist())
    errs = {"c_0.00": [], "c_0.04": [], "c_1.00": [], "c_nested_opt": []}
    inner_cs = []
    for w_out in widths:
        tr = db[db["w"] != w_out]
        te = db[db["w"] == w_out]
        tr_t = tr[tr["tie"] == "tied"].sort_values(["w", "seed"])
        tr_u = tr[tr["tie"] == "untied"].sort_values(["w", "seed"])
        te_t = te[te["tie"] == "tied"].sort_values("seed")
        te_u = te[te["tie"] == "untied"].sort_values("seed")

        # Inner optimization of c strictly on training widths != w_out
        r_in = minimize_scalar(
            lambda cv: cross_tie_oos_rmse(
                tr_t["N_nonemb"].values + cv * tr_t["N_emb"].values,
                tr_t["y"].values,
                tr_u["N_nonemb"].values + cv * tr_u["N_emb"].values,
                tr_u["y"].values,
                free_E=False,
                E_fixed=E_fixed,
            ),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-4},
        )
        c_in = float(r_in.x)
        inner_cs.append(c_in)

        for label, cv in [("c_0.00", 0.0), ("c_0.04", 0.04), ("c_1.00", 1.0), ("c_nested_opt", c_in)]:
            ft = fit_1d_fixed_E(tr_t["N_nonemb"].values + cv * tr_t["N_emb"].values, tr_t["y"].values, E_fixed=E_fixed)
            pred_u = E_fixed + ft["A"] * (((te_u["N_nonemb"].values + cv * te_u["N_emb"].values) / 1e6) ** (-ft["alpha"]))
            fu = fit_1d_fixed_E(tr_u["N_nonemb"].values + cv * tr_u["N_emb"].values, tr_u["y"].values, E_fixed=E_fixed)
            pred_t = E_fixed + fu["A"] * (((te_t["N_nonemb"].values + cv * te_t["N_emb"].values) / 1e6) ** (-fu["alpha"]))
            errs[label].extend((te_u["y"].values - pred_u).tolist())
            errs[label].extend((te_t["y"].values - pred_t).tolist())
    return dict(
        inner_c_hats=[float(x) for x in inner_cs],
        rmse={k: math.sqrt(float(np.mean(np.square(v)))) for k, v in errs.items()},
    )


def main() -> None:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        d = json.loads(p.read_text())
        j = d["job"]
        rows.append(dict(
            job_id=j["job_id"],
            part=j["part"],
            arm=j["arm"],
            arch=j["arch"],
            w=int(j["w"]),
            d=int(j["d"]),
            h=int(j["h"]),
            tie=j["tie"],
            steps=int(d["steps"]),
            bs=int(d["bs"]),
            lr=float(j["lr"]),
            seed=int(j["seed"]),
            N_nonemb=float(d["counts"]["N_nonemb"]),
            N_emb=float(d["counts"]["N_emb"]),
            D_seen=float(d["D_seen_tokens"]),
            U_unique=float(d["U_unique_tokens"]),
            D_over_N0=float(d["D_seen_over_N0"]),
            U_over_N0=float(d["U_unique_over_N0"]),
            y=float(d["val_y_ref_nats"]),
            y_pre_cool=float(d["val_y_const_pre_cool"]),
            device=str(d["device"]),
            wall_s=float(d["wall_s"]),
        ))
    df = pd.DataFrame(rows)
    assert len(df) == 90, f"Expected 90 Exp 34 runs, got {len(df)}"
    devices = sorted(df["device"].unique().tolist())
    assert len(devices) == 1, f"Expected single GPU type, got {devices}"

    # --- Part 34A: Multi-Width, Multi-Seed GPU Data-Repetition Arm (60 runs) ---
    da = df[df["part"] == "34A"].copy()
    assert len(da) == 60
    widths_a = sorted(da["w"].unique().tolist())
    per_width_a = {}
    all_d_steps, all_d_unique, all_d_total = [], [], []
    all_d_steps_pre, all_d_unique_pre = [], []
    max_cell_sd = 0.0

    for w in widths_a:
        gw = da[da["w"] == w]
        cells = {}
        for arm in ("A_short_1x", "B_rep_3x", "C_fresh_1x"):
            vals = gw[gw["arm"] == arm].sort_values("seed")["y"].values
            sd = float(np.std(vals, ddof=1))
            max_cell_sd = max(max_cell_sd, sd)
            cells[arm] = dict(
                n=int(len(vals)),
                mean=float(np.mean(vals)),
                sd=sd,
                se=float(sd / math.sqrt(len(vals))),
                steps=int(gw[gw["arm"] == arm]["steps"].iloc[0]),
                bs=int(gw[gw["arm"] == arm]["bs"].iloc[0]),
                lr=float(gw[gw["arm"] == arm]["lr"].iloc[0]),
            )
        p_a = gw[gw["arm"] == "A_short_1x"].sort_values("seed")
        p_b = gw[gw["arm"] == "B_rep_3x"].sort_values("seed")
        p_c = gw[gw["arm"] == "C_fresh_1x"].sort_values("seed")
        assert np.array_equal(p_a["seed"].values, p_b["seed"].values)
        assert np.array_equal(p_a["seed"].values, p_c["seed"].values)

        d_steps = p_b["y"].values - p_a["y"].values
        d_unique = p_c["y"].values - p_b["y"].values
        d_total = p_c["y"].values - p_a["y"].values
        assert np.allclose(d_steps + d_unique, d_total, atol=1e-12)

        all_d_steps.extend(d_steps.tolist())
        all_d_unique.extend(d_unique.tolist())
        all_d_total.extend(d_total.tolist())
        all_d_steps_pre.extend((p_b["y_pre_cool"].values - p_a["y_pre_cool"].values).tolist())
        all_d_unique_pre.extend((p_c["y_pre_cool"].values - p_b["y_pre_cool"].values).tolist())

        ms = float(np.mean(d_steps))
        mu = float(np.mean(d_unique))
        denom = abs(ms) + abs(mu)
        per_width_a[str(w)] = dict(
            N_nonemb=float(p_a["N_nonemb"].iloc[0]),
            cells=cells,
            delta_steps=paired_summary(d_steps),
            delta_unique=paired_summary(d_unique),
            delta_total=paired_summary(d_total),
            frac_steps=float(abs(ms) / max(denom, 1e-12)),
            frac_unique=float(abs(mu) / max(denom, 1e-12)),
        )

    pooled_steps = paired_summary(np.array(all_d_steps))
    pooled_unique = paired_summary(np.array(all_d_unique))
    pooled_total = paired_summary(np.array(all_d_total))
    pooled_denom = abs(pooled_steps["mean"]) + abs(pooled_unique["mean"])
    # Bootstrap 95% CI on pooled path-specific share (resampling the 20 width-seed pairs)
    rng_sh = np.random.default_rng(3410)
    ds_arr = np.array(all_d_steps)
    du_arr = np.array(all_d_unique)
    sh_steps_b, sh_uniq_b = [], []
    for _ in range(2000):
        idx = rng_sh.integers(0, len(ds_arr), size=len(ds_arr))
        ms_b = abs(float(np.mean(ds_arr[idx])))
        mu_b = abs(float(np.mean(du_arr[idx])))
        sh_steps_b.append(ms_b / max(ms_b + mu_b, 1e-12))
        sh_uniq_b.append(mu_b / max(ms_b + mu_b, 1e-12))
    part_34a = dict(
        n_runs=int(len(da)),
        widths=widths_a,
        max_cell_sd=float(max_cell_sd),
        H34A_1_stability_pass=bool(max_cell_sd < 0.03),
        per_width=per_width_a,
        pooled_20pairs=dict(
            delta_steps=pooled_steps,
            delta_unique=pooled_unique,
            delta_total=pooled_total,
            frac_steps=float(abs(pooled_steps["mean"]) / max(pooled_denom, 1e-12)),
            frac_steps_ci95=[float(np.percentile(sh_steps_b, 2.5)), float(np.percentile(sh_steps_b, 97.5))],
            frac_unique=float(abs(pooled_unique["mean"]) / max(pooled_denom, 1e-12)),
            frac_unique_ci95=[float(np.percentile(sh_uniq_b, 2.5)), float(np.percentile(sh_uniq_b, 97.5))],
            pre_cool_delta_steps=paired_summary(np.array(all_d_steps_pre)),
            pre_cool_delta_unique=paired_summary(np.array(all_d_unique_pre)),
        ),
        H34A_2_pure_steps_pass=bool(pooled_steps["n_neg"] >= 13 and pooled_steps["p_signflip"] < 0.01),
        H34A_3_pure_unique_pass=bool(pooled_unique["n_neg"] >= 13 and pooled_unique["p_signflip"] < 0.01),
    )

    # --- Part 34B: Continuous c Profiling on Non-Attention Causal-Conv Net (30 runs) ---
    db = df[df["part"] == "34B"].copy().sort_values(["w", "tie", "seed"])
    assert len(db) == 30
    widths_b = sorted(db["w"].unique().tolist())
    tie_per_width = []
    all_tie_diffs = []
    for w in widths_b:
        gw = db[db["w"] == w]
        gt = gw[gw["tie"] == "tied"].sort_values("seed")
        gu = gw[gw["tie"] == "untied"].sort_values("seed")
        assert np.array_equal(gt["seed"].values, gu["seed"].values)
        diffs = gu["y"].values - gt["y"].values
        all_tie_diffs.extend(diffs.tolist())
        tie_per_width.append(dict(
            w=int(w),
            d=int(gt["d"].iloc[0]),
            N_nonemb=float(gt["N_nonemb"].iloc[0]),
            N_emb_tied=float(gt["N_emb"].iloc[0]),
            N_emb_untied=float(gu["N_emb"].iloc[0]),
            mean_tied=float(np.mean(gt["y"].values)),
            mean_untied=float(np.mean(gu["y"].values)),
            delta_untied_minus_tied=paired_summary(diffs),
        ))

    dt = db[db["tie"] == "tied"].sort_values(["w", "seed"])
    du = db[db["tie"] == "untied"].sort_values(["w", "seed"])
    N0_all = db["N_nonemb"].values
    Nemb_all = db["N_emb"].values
    y_all = db["y"].values
    w_all = db["w"].values

    # Dense 201-point continuous profile c in [0.000, 1.000]
    c_grid = np.linspace(0.0, 1.0, 201)
    prof_rows = []
    for cv in c_grid:
        Nc = N0_all + cv * Nemb_all
        Nt = dt["N_nonemb"].values + cv * dt["N_emb"].values
        Nu = du["N_nonemb"].values + cv * du["N_emb"].values
        f_free = fit_1d_free_E(Nc, y_all, E_min=1.0)
        f_fix = fit_1d_fixed_E(Nc, y_all, E_fixed=1.8)
        oos_fix = cross_tie_oos_rmse(Nt, dt["y"].values, Nu, du["y"].values, free_E=False, E_fixed=1.8)
        oos_free = cross_tie_oos_rmse(Nt, dt["y"].values, Nu, du["y"].values, free_E=True)
        prof_rows.append(dict(
            c=float(cv),
            pooled_free_E_rmse=float(f_free["rmse"]),
            pooled_fixed_E_rmse=float(f_fix["rmse"]),
            oos_fixed_E_rmse=float(oos_fix),
            oos_free_E_rmse=float(oos_free),
        ))
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(OUT / "c_profile_grid.csv", index=False)

    # Exact continuous optima
    best_pooled_free = fit_continuous_c(N0_all, Nemb_all, y_all, free_E=True, E_min=1.0)
    best_pooled_fix = fit_continuous_c(N0_all, Nemb_all, y_all, free_E=False, E_fixed=1.8)
    r_oos_fix = minimize_scalar(
        lambda cv: cross_tie_oos_rmse(
            dt["N_nonemb"].values + cv * dt["N_emb"].values,
            dt["y"].values,
            du["N_nonemb"].values + cv * du["N_emb"].values,
            du["y"].values,
            free_E=False,
            E_fixed=1.8,
        ),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-4},
    )
    r_oos_free = minimize_scalar(
        lambda cv: cross_tie_oos_rmse(
            dt["N_nonemb"].values + cv * dt["N_emb"].values,
            dt["y"].values,
            du["N_nonemb"].values + cv * du["N_emb"].values,
            du["y"].values,
            free_E=True,
        ),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-4},
    )

    # Reference values at c=0.0, c=0.04, c=1.0
    ref_c = {}
    for cv in (0.0, 0.04, 1.0):
        Nc = N0_all + cv * Nemb_all
        Nt = dt["N_nonemb"].values + cv * dt["N_emb"].values
        Nu = du["N_nonemb"].values + cv * du["N_emb"].values
        ref_c[f"c_{cv:.2f}"] = dict(
            pooled_free_E_rmse=fit_1d_free_E(Nc, y_all, E_min=1.0)["rmse"],
            pooled_fixed_E_rmse=fit_1d_fixed_E(Nc, y_all, E_fixed=1.8)["rmse"],
            oos_fixed_E_rmse=cross_tie_oos_rmse(Nt, dt["y"].values, Nu, du["y"].values, free_E=False, E_fixed=1.8),
            oos_free_E_rmse=cross_tie_oos_rmse(Nt, dt["y"].values, Nu, du["y"].values, free_E=True),
        )

    # B=1000 DOF-scaled continuous c bootstrap CIs (individual & width-clustered)
    boot_free_ind = bootstrap_continuous_c(N0_all, Nemb_all, y_all, widths=None, free_E=True, B=1000, seed=3401)
    boot_fix_ind = bootstrap_continuous_c(N0_all, Nemb_all, y_all, widths=None, free_E=False, B=1000, seed=3402)
    boot_free_cl = bootstrap_continuous_c(N0_all, Nemb_all, y_all, widths=w_all, free_E=True, B=1000, seed=3403)

    ratio_c1_over_c0_oos_fix = ref_c["c_1.00"]["oos_fixed_E_rmse"] / max(ref_c["c_0.00"]["oos_fixed_E_rmse"], 1e-12)
    ratio_c1_over_c0_oos_free = ref_c["c_1.00"]["oos_free_E_rmse"] / max(ref_c["c_0.00"]["oos_free_E_rmse"], 1e-12)
    ratio_c1_over_chat_oos_fix = ref_c["c_1.00"]["oos_fixed_E_rmse"] / max(float(r_oos_fix.fun), 1e-12)

    # Nested leave-one-width-out cross-tie RMSE (zero selection leakage for continuous c)
    nested_oos = nested_lowo_crosstie_rmse(db, E_fixed=1.8)
    ratio_c1_over_c0_nested = nested_oos["rmse"]["c_1.00"] / max(nested_oos["rmse"]["c_0.00"], 1e-12)
    ratio_c1_over_copt_nested = nested_oos["rmse"]["c_1.00"] / max(nested_oos["rmse"]["c_nested_opt"], 1e-12)

    part_34b = dict(
        n_runs=int(len(db)),
        widths=widths_b,
        tie_per_width=tie_per_width,
        pooled_tie_15pairs=paired_summary(np.array(all_tie_diffs)),
        reference_c=ref_c,
        continuous_optima=dict(
            pooled_free_E=dict(c_hat=float(best_pooled_free["c_hat"]), rmse=float(best_pooled_free["rmse"]), E=float(best_pooled_free["E"]), alpha=float(best_pooled_free["alpha"])),
            pooled_fixed_E=dict(c_hat=float(best_pooled_fix["c_hat"]), rmse=float(best_pooled_fix["rmse"]), alpha=float(best_pooled_fix["alpha"])),
            oos_fixed_E_in_selection=dict(c_hat=float(r_oos_fix.x), rmse=float(r_oos_fix.fun)),
            oos_free_E_in_selection=dict(c_hat=float(r_oos_free.x), rmse=float(r_oos_free.fun)),
        ),
        nested_lowo_crosstie=nested_oos,
        bootstrap_B1000=dict(
            pooled_free_E_wild=boot_free_ind,
            pooled_fixed_E_wild=boot_fix_ind,
            pooled_free_E_width_cluster=boot_free_cl,
        ),
        ratio_c1_over_c0_oos_fixed_E=float(ratio_c1_over_c0_oos_fix),
        ratio_c1_over_c0_oos_free_E=float(ratio_c1_over_c0_oos_free),
        ratio_c1_over_c0_nested=float(ratio_c1_over_c0_nested),
        ratio_c1_over_copt_nested=float(ratio_c1_over_copt_nested),
        H34B_1_c1_fails_ge_3x=bool(ratio_c1_over_c0_nested >= 3.0),
    )

    summary = dict(n_total_runs=int(len(df)), devices=devices, part_34A=part_34a, part_34B=part_34b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
