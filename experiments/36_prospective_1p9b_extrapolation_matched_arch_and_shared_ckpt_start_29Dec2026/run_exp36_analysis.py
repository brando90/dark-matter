"""Experiment 36 Full Deterministic Analysis & Holm-Bonferroni Summary Generator:
Combines:
- Pillar 36A & 36B (`out/part_a_b.json`)
- Pillar 36C-1 (`raw/part_c1/*/result.json`: 12 shared-checkpoint trunks = 36 arm endpoints)
- Pillar 36C-2 (`raw/part_c2/*/result.json`: 84 matched 7-width exact-cubic dense-vs-causal_conv runs)

Computes:
- Exact 2^12 sign-flip p-values, paired t_11 95% CIs, and Two One-Sided Tests (TOST) practical
  equivalence at pre-registered margin +-0.030 nats on Delta_unique,shared.
- Paired difference-in-differences on untying across 21 (width, seed) pairs (exact 2^21 sign-flip
  and width-stratified G=7 paired t_6 95% CI).
- Paired continuous embedding-weight difference Delta_c = c_conv - c_dense with BOTH paired B=1000
  wild bootstrap AND exact 2^7 = 128-state paired width-cluster Rademacher bootstrap (G-DOF scaled).
- Prospective unseen-width GPU extrapolation (train d in {2..6} [60 runs] -> unseen test d in {7, 8} [24 runs]).
- Step-down Holm-Bonferroni corrections across primary hypothesis families -> `out/summary.json`.
"""
from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

from concurrent.futures import ProcessPoolExecutor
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


def exact_sign_flip_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    assert 1 <= n <= 22, f"Expected 1 <= n <= 22 for exact sign-flip enumeration, got {n}"
    obs = abs(float(np.mean(d)))
    if obs <= 1e-15:
        return 1.0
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


def paired_t_summary(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    tcrit95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    tcrit90 = float(stats.t.ppf(0.950, df=n - 1)) if n > 1 else float("nan")
    t_stat = mean / max(se, 1e-15) if n > 1 else 0.0
    p_ttest = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if n > 1 else 1.0
    return dict(
        n=int(n),
        mean=mean,
        sd=sd,
        se=se,
        t_stat=float(t_stat),
        p_ttest_two_sided=p_ttest,
        ci95=[mean - tcrit95 * se, mean + tcrit95 * se],
        ci90_tost=[mean - tcrit90 * se, mean + tcrit90 * se],
        n_neg=int(np.sum(d < 0.0)),
        p_signflip_exact=exact_sign_flip_p(d),
    )


def tost_paired(diffs: np.ndarray, margin: float = 0.030) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) of H0: |mu| >= margin vs H1: |mu| < margin."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    t_lower = (mean - (-margin)) / max(se, 1e-15)  # H01: mu <= -margin -> reject if t_lower > t_{0.95}
    t_upper = (margin - mean) / max(se, 1e-15)     # H02: mu >= +margin -> reject if t_upper > t_{0.95}
    p_lower = float(1.0 - stats.t.cdf(t_lower, df=n - 1))
    p_upper = float(1.0 - stats.t.cdf(t_upper, df=n - 1))
    p_tost = max(p_lower, p_upper)
    tcrit90 = float(stats.t.ppf(0.95, df=n - 1))
    ci90 = [mean - tcrit90 * se, mean + tcrit90 * se]
    return dict(
        margin_nats=float(margin),
        mean=mean,
        se=se,
        df=int(n - 1),
        ci90=ci90,
        p_lower=p_lower,
        p_upper=p_upper,
        p_tost=p_tost,
        equivalent_at_005=bool(p_tost < 0.05),
    )


def fit_1d_power(N: np.ndarray, y: np.ndarray, free_E: bool = True, E_min: float = 1.0, E_fixed: float = 1.8) -> dict[str, Any]:
    Nm = np.asarray(N, dtype=float) / 1e6
    yv = np.asarray(y, dtype=float)
    if free_E:
        def resid(p):
            E, A, alpha = p
            return (E + A * (Nm ** (-alpha))) - yv

        best = None
        for x0 in ([max(E_min + 0.5, 1.8), 3.5, 0.18], [max(E_min + 0.2, 2.2), 3.0, 0.10], [max(E_min + 0.1, 1.2), 4.5, 0.28]):
            r = least_squares(resid, x0=x0, bounds=([E_min, 0.0, 0.01], [10.0, 50.0, 2.0]), max_nfev=3000)
            if best is None or r.cost < best.cost:
                best = r
        E, A, alpha = [float(x) for x in best.x]
    else:
        def resid(p):
            A, alpha = p
            return (E_fixed + A * (Nm ** (-alpha))) - yv

        best = None
        for x0 in ([3.5, 0.18], [4.5, 0.10], [2.5, 0.28]):
            r = least_squares(resid, x0=x0, bounds=([0.0, 0.01], [50.0, 2.0]), max_nfev=3000)
            if best is None or r.cost < best.cost:
                best = r
        E = float(E_fixed)
        A, alpha = [float(x) for x in best.x]
    yhat = E + A * (Nm ** (-alpha))
    rss = float(np.sum((yv - yhat) ** 2))
    return dict(E=E, A=A, alpha=alpha, rss=rss, rmse=math.sqrt(rss / len(yv)), yhat=yhat)


def fit_continuous_c(N0: np.ndarray, Nemb: np.ndarray, y: np.ndarray, free_E: bool = True, E_min: float = 1.0, E_fixed: float = 1.8) -> dict[str, Any]:
    def obj(cv: float) -> float:
        return fit_1d_power(N0 + cv * Nemb, y, free_E=free_E, E_min=E_min, E_fixed=E_fixed)["rss"]

    coarse = np.linspace(0.0, 1.0, 21)
    vals = [obj(float(cv)) for cv in coarse]
    idx = int(np.argmin(vals))
    lo = float(coarse[max(0, idx - 1)])
    hi = float(coarse[min(len(coarse) - 1, idx + 1)])
    r = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    r0 = obj(0.0)
    r1 = obj(1.0)
    cand = [(0.0, r0), (float(r.x), float(r.fun)), (1.0, r1)]
    # Prefer exact 0 if tied within numerical solver noise 1e-12
    if r0 <= min(x[1] for x in cand) + 1e-12:
        c_best = 0.0
    else:
        c_best = min(cand, key=lambda x: x[1])[0]
    f = fit_1d_power(N0 + c_best * Nemb, y, free_E=free_E, E_min=E_min, E_fixed=E_fixed)
    f["c_hat"] = float(c_best)
    return f


def _fit_pair_worker(args: tuple) -> tuple[float, float, float]:
    n0_d, ne_d, yd_b, n0_c, ne_c, yc_b, free_E = args
    cd_b = fit_continuous_c(n0_d, ne_d, yd_b, free_E=free_E, E_min=1.0, E_fixed=1.8)["c_hat"]
    cc_b = fit_continuous_c(n0_c, ne_c, yc_b, free_E=free_E, E_min=1.0, E_fixed=1.8)["c_hat"]
    return cd_b, cc_b, cc_b - cd_b


def cross_tie_rmse_at_c(df_arch: pd.DataFrame, cv: float, E_fixed: float = 1.8) -> float:
    dt = df_arch[df_arch["tie"] == "tied"].sort_values(["d", "seed"])
    du = df_arch[df_arch["tie"] == "untied"].sort_values(["d", "seed"])
    Nt = dt["N_nonemb"].values + cv * dt["N_emb"].values
    Nu = du["N_nonemb"].values + cv * du["N_emb"].values
    ft = fit_1d_power(Nt, dt["y"].values, free_E=False, E_fixed=E_fixed)
    pred_u = E_fixed + ft["A"] * ((Nu / 1e6) ** (-ft["alpha"]))
    fu = fit_1d_power(Nu, du["y"].values, free_E=False, E_fixed=E_fixed)
    pred_t = E_fixed + fu["A"] * ((Nt / 1e6) ** (-fu["alpha"]))
    return math.sqrt(float(np.mean(np.concatenate([du["y"].values - pred_u, dt["y"].values - pred_t]) ** 2)))


def nested_lowo_crosstie_arch(df_arch: pd.DataFrame, E_fixed: float = 1.8) -> dict[str, Any]:
    ds = sorted(df_arch["d"].unique().tolist())
    errs = {"c_0.00": [], "c_0.04": [], "c_1.00": [], "c_nested_opt": []}
    inner_cs = []
    for d_out in ds:
        tr = df_arch[df_arch["d"] != d_out]
        te = df_arch[df_arch["d"] == d_out]
        r_in = minimize_scalar(lambda cv: cross_tie_rmse_at_c(tr, float(cv), E_fixed=E_fixed), bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-4})
        c_in = float(r_in.x)
        inner_cs.append(c_in)
        tr_t = tr[tr["tie"] == "tied"]
        tr_u = tr[tr["tie"] == "untied"]
        te_t = te[te["tie"] == "tied"]
        te_u = te[te["tie"] == "untied"]
        for lbl, cv in [("c_0.00", 0.0), ("c_0.04", 0.04), ("c_1.00", 1.0), ("c_nested_opt", c_in)]:
            ft = fit_1d_power(tr_t["N_nonemb"].values + cv * tr_t["N_emb"].values, tr_t["y"].values, free_E=False, E_fixed=E_fixed)
            pu = E_fixed + ft["A"] * (((te_u["N_nonemb"].values + cv * te_u["N_emb"].values) / 1e6) ** (-ft["alpha"]))
            fu = fit_1d_power(tr_u["N_nonemb"].values + cv * tr_u["N_emb"].values, tr_u["y"].values, free_E=False, E_fixed=E_fixed)
            pt = E_fixed + fu["A"] * (((te_t["N_nonemb"].values + cv * te_t["N_emb"].values) / 1e6) ** (-fu["alpha"]))
            errs[lbl].extend((te_u["y"].values - pu).tolist())
            errs[lbl].extend((te_t["y"].values - pt).tolist())
    return dict(
        inner_c_hats=inner_cs,
        rmse={k: math.sqrt(float(np.mean(np.square(v)))) for k, v in errs.items()},
    )


def analyze_c1() -> tuple[dict[str, Any], set[str]]:
    files = sorted((RAW / "part_c1").glob("*/result.json"))
    assert len(files) == 12, f"Expected 12 shared-checkpoint trunk families in part_c1, got {len(files)}"
    devs: set[str] = set()
    rows = []
    for p in files:
        rec = json.loads(p.read_text())
        devs.add(str(rec["device"]))
        sp = rec["spec"]
        arms = rec["arms"]
        assert arms["A_short_shared"]["warmup_steps"] == 100
        assert arms["B_rep_shared"]["warmup_steps"] == 100
        assert arms["C_fresh_shared"]["warmup_steps"] == 100
        assert arms["A_short_shared"]["cooldown_steps"] == 120
        assert arms["B_rep_shared"]["cooldown_steps"] == 120
        assert arms["C_fresh_shared"]["cooldown_steps"] == 120
        assert abs(arms["B_rep_shared"]["val_epoch1_shared_trunk_ref_nats"] - arms["C_fresh_shared"]["val_epoch1_shared_trunk_ref_nats"]) == 0.0
        rows.append(dict(
            family_id=sp["family_id"],
            w=int(sp["w"]),
            d=int(sp["d"]),
            bs=int(sp["bs"]),
            lr=float(sp["lr"]),
            s0=int(sp["s0"]),
            seed=int(sp["seed"]),
            N_nonemb=float(rec["counts"]["N_nonemb"]),
            N_emb=float(rec["counts"]["N_emb"]),
            y_A=float(arms["A_short_shared"]["val_y_ref_nats"]),
            y_B=float(arms["B_rep_shared"]["val_y_ref_nats"]),
            y_C=float(arms["C_fresh_shared"]["val_y_ref_nats"]),
            y_A_pre=float(arms["A_short_shared"]["val_pre_cool_ref_nats"]),
            y_B_pre=float(arms["B_rep_shared"]["val_pre_cool_ref_nats"]),
            y_C_pre=float(arms["C_fresh_shared"]["val_pre_cool_ref_nats"]),
            y_ep1_trunk=float(rec["val_epoch1_shared_trunk_ref_nats"]),
            D_1x=float(arms["A_short_shared"]["D_seen_tokens"]),
            U_1x=float(arms["A_short_shared"]["U_unique_tokens"]),
            U_3x=float(arms["C_fresh_shared"]["U_unique_tokens"]),
            wall_s=float(rec["wall_s"]),
        ))
    df = pd.DataFrame(rows).sort_values(["w", "seed"]).reset_index(drop=True)
    # Check exact 12.0000 and 36.0000 token-to-N0 ratios
    assert np.allclose(df["D_1x"] / df["N_nonemb"], 12.0, atol=1e-9)
    assert np.allclose(df["U_3x"] / df["N_nonemb"], 36.0, atol=1e-9)

    d_steps = (df["y_B"] - df["y_A"]).values
    d_uniq = (df["y_C"] - df["y_B"]).values
    d_tot = (df["y_C"] - df["y_A"]).values
    assert np.allclose(d_steps + d_uniq, d_tot, atol=1e-12)

    d_steps_pre = (df["y_B_pre"] - df["y_A_pre"]).values
    d_uniq_pre = (df["y_C_pre"] - df["y_B_pre"]).values

    per_width = {}
    for w_val, gw in df.groupby("w"):
        ds_w = (gw["y_B"] - gw["y_A"]).values
        du_w = (gw["y_C"] - gw["y_B"]).values
        denom_w = abs(float(np.mean(ds_w))) + abs(float(np.mean(du_w)))
        per_width[str(int(w_val))] = dict(
            N_nonemb=float(gw["N_nonemb"].iloc[0]),
            bs=int(gw["bs"].iloc[0]),
            lr=float(gw["lr"].iloc[0]),
            s0=int(gw["s0"].iloc[0]),
            mean_A=float(gw["y_A"].mean()),
            sd_A=float(gw["y_A"].std(ddof=1)),
            mean_B=float(gw["y_B"].mean()),
            sd_B=float(gw["y_B"].std(ddof=1)),
            mean_C=float(gw["y_C"].mean()),
            sd_C=float(gw["y_C"].std(ddof=1)),
            delta_steps_shared=paired_t_summary(ds_w),
            delta_unique_shared=paired_t_summary(du_w),
            share_steps=float(abs(float(np.mean(ds_w))) / max(denom_w, 1e-12)),
            share_unique=float(abs(float(np.mean(du_w))) / max(denom_w, 1e-12)),
        )

    pooled_steps = paired_t_summary(d_steps)
    pooled_uniq = paired_t_summary(d_uniq)
    tost_res = tost_paired(d_uniq, margin=0.030)
    denom_p = abs(pooled_steps["mean"]) + abs(pooled_uniq["mean"])

    # Bootstrap 95% CI on causal step share across the 12 paired trunks
    rng = np.random.default_rng(36361)
    sh_s, sh_u = [], []
    for _ in range(4000):
        idx = rng.integers(0, len(d_steps), size=len(d_steps))
        ms_b = abs(float(np.mean(d_steps[idx])))
        mu_b = abs(float(np.mean(d_uniq[idx])))
        sh_s.append(ms_b / max(ms_b + mu_b, 1e-12))
        sh_u.append(mu_b / max(ms_b + mu_b, 1e-12))

    out = dict(
        n_trunks=12,
        n_endpoints=36,
        warmup_steps_all_arms=100,
        cooldown_steps_all_arms=120,
        budget_ratio_deviation_pct=0.0,
        per_width=per_width,
        pooled_12pairs=dict(
            delta_steps_shared=pooled_steps,
            delta_unique_shared=pooled_uniq,
            delta_total_shared=paired_t_summary(d_tot),
            pre_cool_delta_steps=paired_t_summary(d_steps_pre),
            pre_cool_delta_unique=paired_t_summary(d_uniq_pre),
            tost_unique_margin_0030=tost_res,
            share_steps=float(abs(pooled_steps["mean"]) / max(denom_p, 1e-12)),
            share_steps_ci95=[float(np.percentile(sh_s, 2.5)), float(np.percentile(sh_s, 97.5))],
            share_unique=float(abs(pooled_uniq["mean"]) / max(denom_p, 1e-12)),
            share_unique_ci95=[float(np.percentile(sh_u, 2.5)), float(np.percentile(sh_u, 97.5))],
        ),
        total_wall_min=round(float(df["wall_s"].sum() / 60.0), 2),
    )
    return out, devs


def analyze_c2() -> tuple[dict[str, Any], set[str]]:
    files = sorted((RAW / "part_c2").glob("*/result.json"))
    assert len(files) == 84, f"Expected 84 matched architecture runs in part_c2, got {len(files)}"
    devs: set[str] = set()
    rows = []
    for p in files:
        rec = json.loads(p.read_text())
        devs.add(str(rec["device"]))
        j = rec["job"]
        rows.append(dict(
            job_id=j["job_id"],
            arch=j["arch"],
            d=int(j["d"]),
            w=int(j["w"]),
            nh=int(j["nh"]),
            h=int(j["h"]),
            tie=j["tie"],
            bs=int(j["bs"]),
            lr=float(j["lr"]),
            steps=int(j["steps"]),
            seed=int(j["seed"]),
            split=j["split"],
            N_nonemb=float(rec["counts"]["N_nonemb"]),
            N_emb=float(rec["counts"]["N_emb"]),
            D_tokens=float(rec["D_tokens"]),
            D_over_N0=float(rec["D_over_N0"]),
            y=float(rec["val_y_ref_nats"]),
            y_pre=float(rec["val_pre_cool_ref_nats"]),
            wall_s=float(rec["wall_s"]),
        ))
    df = pd.DataFrame(rows).sort_values(["d", "seed", "arch", "tie"]).reset_index(drop=True)

    # Verify exact cubic N_0 scaling on dense (R^2 = 1.000000 for eta = 2/3)
    dense_tied_s0 = df[(df["arch"] == "dense") & (df["tie"] == "tied") & (df["seed"] == 0)].sort_values("d")
    n0_span_dense = float(dense_tied_s0["N_nonemb"].max() / dense_tied_s0["N_nonemb"].min())
    assert abs(n0_span_dense - 64.0) < 1e-9, f"Expected exact 64.0x cubic N_0 span, got {n0_span_dense}"

    # 1. Paired untying difference-in-differences across 7 widths x 3 seeds = 21 pairs
    did_pairs = []
    did_width_means = []
    per_width_table = []
    for d_val in sorted(df["d"].unique().tolist()):
        gd = df[df["d"] == d_val]
        dense_t = gd[(gd["arch"] == "dense") & (gd["tie"] == "tied")].sort_values("seed")["y"].values
        dense_u = gd[(gd["arch"] == "dense") & (gd["tie"] == "untied")].sort_values("seed")["y"].values
        conv_t = gd[(gd["arch"] == "causal_conv") & (gd["tie"] == "tied")].sort_values("seed")["y"].values
        conv_u = gd[(gd["arch"] == "causal_conv") & (gd["tie"] == "untied")].sort_values("seed")["y"].values

        diff_dense = dense_u - dense_t
        diff_conv = conv_u - conv_t
        did_w = diff_conv - diff_dense
        did_pairs.extend(did_w.tolist())
        did_width_means.append(float(np.mean(did_w)))
        per_width_table.append(dict(
            d=int(d_val),
            w=int(16 * d_val),
            N0_dense=float(gd[gd["arch"] == "dense"]["N_nonemb"].iloc[0]),
            N0_conv=float(gd[gd["arch"] == "causal_conv"]["N_nonemb"].iloc[0]),
            N_emb_tied=float(gd[gd["tie"] == "tied"]["N_emb"].iloc[0]),
            N_emb_untied=float(gd[gd["tie"] == "untied"]["N_emb"].iloc[0]),
            dense_tied_mean=float(np.mean(dense_t)),
            dense_untied_mean=float(np.mean(dense_u)),
            dense_untie_diff_mean=float(np.mean(diff_dense)),
            conv_tied_mean=float(np.mean(conv_t)),
            conv_untied_mean=float(np.mean(conv_u)),
            conv_untie_diff_mean=float(np.mean(diff_conv)),
            did_conv_minus_dense_mean=float(np.mean(did_w)),
        ))

    did_21_summary = paired_t_summary(np.array(did_pairs))
    did_7widths_summary = paired_t_summary(np.array(did_width_means))

    # 2. Continuous c_hat per architecture + Paired Delta_c = c_conv - c_dense with:
    #    (a) Paired B=1000 Rademacher wild bootstrap (flipping matching (d, tie, seed) residuals by shared signs)
    #    (b) Exact 2^7 = 128-state paired width-cluster Rademacher bootstrap with G-level DOF scaling sqrt(7/(7-4)) = sqrt(7/3)
    df_dense = df[df["arch"] == "dense"].sort_values(["d", "tie", "seed"]).reset_index(drop=True)
    df_conv = df[df["arch"] == "causal_conv"].sort_values(["d", "tie", "seed"]).reset_index(drop=True)
    assert np.array_equal(df_dense["d"].values, df_conv["d"].values)
    assert np.array_equal(df_dense["tie"].values, df_conv["tie"].values)
    assert np.array_equal(df_dense["seed"].values, df_conv["seed"].values)

    n_boot_workers = max(1, min(32, int(os.environ.get("EXP36_WORKERS", str(os.cpu_count() or 4)))))
    paired_c_results = {}
    with ProcessPoolExecutor(max_workers=n_boot_workers) as pool_ex:
        for mode_lbl, free_E in [("free_E_ge_1", True), ("fixed_E_1p8", False)]:
            fd = fit_continuous_c(df_dense["N_nonemb"].values, df_dense["N_emb"].values, df_dense["y"].values, free_E=free_E, E_min=1.0, E_fixed=1.8)
            fc = fit_continuous_c(df_conv["N_nonemb"].values, df_conv["N_emb"].values, df_conv["y"].values, free_E=free_E, E_min=1.0, E_fixed=1.8)
            delta_c_obs = float(fc["c_hat"] - fd["c_hat"])

            n = len(df_dense)  # 42
            k = 4 if free_E else 3
            res_d = df_dense["y"].values - fd["yhat"]
            res_c = df_conv["y"].values - fc["yhat"]
            n0_d, ne_d = df_dense["N_nonemb"].values, df_dense["N_emb"].values
            n0_c, ne_c = df_conv["N_nonemb"].values, df_conv["N_emb"].values

            # (a) Paired B=1000 wild bootstrap (exact deterministic rng sequence)
            scale_ind = math.sqrt(n / max(n - k, 1))
            rng = np.random.default_rng(36362 + (0 if free_E else 10))
            wild_tasks = []
            for _ in range(1000):
                sgn = rng.choice([-1.0, 1.0], size=n)
                wild_tasks.append((n0_d, ne_d, fd["yhat"] + res_d * scale_ind * sgn, n0_c, ne_c, fc["yhat"] + res_c * scale_ind * sgn, free_E))
            wild_res = list(pool_ex.map(_fit_pair_worker, wild_tasks, chunksize=16))
            cd_wild = np.array([x[0] for x in wild_res])
            cc_wild = np.array([x[1] for x in wild_res])
            dc_wild = np.array([x[2] for x in wild_res])

            # (b) Exact 2^7 = 128-state paired width-cluster Rademacher enumeration (G=7, G-level DOF scale sqrt(7/(7-k)))
            uniq_d = sorted(df_dense["d"].unique().tolist())
            G = len(uniq_d)  # 7
            scale_cl = math.sqrt(G / max(G - k, 1))
            d_vec = df_dense["d"].values
            cl_tasks = []
            for mask in range(1 << G):
                sgn = np.ones(n, dtype=float)
                for j, dv in enumerate(uniq_d):
                    sgn[d_vec == dv] = 1.0 if ((mask >> j) & 1) else -1.0
                cl_tasks.append((n0_d, ne_d, fd["yhat"] + res_d * scale_cl * sgn, n0_c, ne_c, fc["yhat"] + res_c * scale_cl * sgn, free_E))
            cl_res = list(pool_ex.map(_fit_pair_worker, cl_tasks, chunksize=4))
            cd_cl = np.array([x[0] for x in cl_res])
            cc_cl = np.array([x[1] for x in cl_res])
            dc_cl = np.array([x[2] for x in cl_res])

            paired_c_results[mode_lbl] = dict(
                c_hat_dense=float(fd["c_hat"]),
                rmse_dense=float(fd["rmse"]),
                c_hat_conv=float(fc["c_hat"]),
                rmse_conv=float(fc["rmse"]),
                delta_c_conv_minus_dense=delta_c_obs,
                paired_wild_B1000=dict(
                    c_dense_ci95=[float(np.percentile(cd_wild, 2.5)), float(np.percentile(cd_wild, 97.5))],
                    c_conv_ci95=[float(np.percentile(cc_wild, 2.5)), float(np.percentile(cc_wild, 97.5))],
                    delta_c_ci95=[float(np.percentile(dc_wild, 2.5)), float(np.percentile(dc_wild, 97.5))],
                    frac_delta_c_le_zero=float(np.mean(dc_wild <= 0.0)),
                ),
                exact_128state_paired_width_cluster_G7=dict(
                    G=G,
                    n_states=int(1 << G),
                    dof_scale_G=float(scale_cl),
                    c_dense_ci95=[float(np.percentile(cd_cl, 2.5)), float(np.percentile(cd_cl, 97.5))],
                    c_conv_ci95=[float(np.percentile(cc_cl, 2.5)), float(np.percentile(cc_cl, 97.5))],
                    delta_c_ci95=[float(np.percentile(dc_cl, 2.5)), float(np.percentile(dc_cl, 97.5))],
                    frac_delta_c_le_zero=float(np.mean(dc_cl <= 0.0)),
                ),
            )

    # 3. Strictly nested LOWO cross-tie OOS RMSE (across all 7 widths) AND
    #    Prospective Unseen-Width Extrapolation (Train d in {2..6} [60 runs] -> Unseen Held-Out d in {7, 8} [24 runs])
    nested_by_arch = {
        "dense": nested_lowo_crosstie_arch(df_dense, E_fixed=1.8),
        "causal_conv": nested_lowo_crosstie_arch(df_conv, E_fixed=1.8),
    }

    prospective_unseen_d7_d8 = {}
    heldout_records: list[dict[str, Any]] = []
    for arch_name, dfa in [("dense", df_dense), ("causal_conv", df_conv)]:
        tr = dfa[dfa["d"] <= 6].reset_index(drop=True)
        te = dfa[dfa["d"] > 6].reset_index(drop=True)  # 12 held-out runs per arch (24 total)
        assert len(tr) == 30 and len(te) == 12
        c_tr_free = fit_continuous_c(tr["N_nonemb"].values, tr["N_emb"].values, tr["y"].values, free_E=True, E_min=1.0)["c_hat"]
        c_tr_fix = fit_continuous_c(tr["N_nonemb"].values, tr["N_emb"].values, tr["y"].values, free_E=False, E_fixed=1.8)["c_hat"]

        # Primary free-E>=1.0 prospective prediction on unseen d in {7, 8}
        f0 = fit_1d_power(tr["N_nonemb"].values, tr["y"].values, free_E=True, E_min=1.0)
        fc_tr = fit_1d_power(tr["N_nonemb"].values + c_tr_free * tr["N_emb"].values, tr["y"].values, free_E=True, E_min=1.0)
        f1 = fit_1d_power(tr["N_nonemb"].values + tr["N_emb"].values, tr["y"].values, free_E=True, E_min=1.0)

        p0 = f0["E"] + f0["A"] * ((te["N_nonemb"].values / 1e6) ** (-f0["alpha"]))
        pc = fc_tr["E"] + fc_tr["A"] * (((te["N_nonemb"].values + c_tr_free * te["N_emb"].values) / 1e6) ** (-fc_tr["alpha"]))
        p1 = f1["E"] + f1["A"] * (((te["N_nonemb"].values + te["N_emb"].values) / 1e6) ** (-f1["alpha"]))

        e0 = te["y"].values - p0
        ec = te["y"].values - pc
        e1 = te["y"].values - p1
        for idx_r, row_te in te.iterrows():
            heldout_records.append(dict(
                arch=arch_name,
                d=int(row_te["d"]),
                tie=str(row_te["tie"]),
                seed=int(row_te["seed"]),
                e0=float(e0[idx_r]),
                e1=float(e1[idx_r]),
                sq_diff=float((e0[idx_r] ** 2) - (e1[idx_r] ** 2)),
            ))

        # Also cross-tie prospective extrapolation (fit tied d<=6 -> predict untied d in {7,8} & vice versa)
        tr_t, tr_u = tr[tr["tie"] == "tied"], tr[tr["tie"] == "untied"]
        te_t, te_u = te[te["tie"] == "tied"], te[te["tie"] == "untied"]
        ct_rmses = {}
        for lbl, cv in [("c_0.00", 0.0), ("c_train_hat", c_tr_fix), ("c_1.00", 1.0)]:
            ft = fit_1d_power(tr_t["N_nonemb"].values + cv * tr_t["N_emb"].values, tr_t["y"].values, free_E=False, E_fixed=1.8)
            fu = fit_1d_power(tr_u["N_nonemb"].values + cv * tr_u["N_emb"].values, tr_u["y"].values, free_E=False, E_fixed=1.8)
            pu = 1.8 + ft["A"] * (((te_u["N_nonemb"].values + cv * te_u["N_emb"].values) / 1e6) ** (-ft["alpha"]))
            pt = 1.8 + fu["A"] * (((te_t["N_nonemb"].values + cv * te_t["N_emb"].values) / 1e6) ** (-fu["alpha"]))
            ct_rmses[lbl] = math.sqrt(float(np.mean(np.concatenate([te_u["y"].values - pu, te_t["y"].values - pt]) ** 2)))

        df_arch_te = pd.DataFrame([r for r in heldout_records if r["arch"] == arch_name])
        arch_6streams = df_arch_te.groupby(["d", "seed"], as_index=False)["sq_diff"].mean()["sq_diff"].to_numpy(float)
        assert len(arch_6streams) == 6
        prospective_unseen_d7_d8[arch_name] = dict(
            n_train=int(len(tr)),
            n_test=int(len(te)),
            c_hat_train_freeE=float(c_tr_free),
            c_hat_train_fixedE=float(c_tr_fix),
            pooled_prospective_rmse={
                "c_0.00": math.sqrt(float(np.mean(e0 ** 2))),
                "c_train_hat": math.sqrt(float(np.mean(ec ** 2))),
                "c_1.00": math.sqrt(float(np.mean(e1 ** 2))),
            },
            crosstie_prospective_rmse_fixedE=ct_rmses,
            p_signflip_6streams_c0_vs_c1=exact_sign_flip_p(arch_6streams),
            p_signflip_unclustered_12runs_c0_vs_c1=exact_sign_flip_p((e0 ** 2) - (e1 ** 2)),
        )

    df_ho = pd.DataFrame(heldout_records)
    assert len(df_ho) == 24
    # Group explicitly by keyed identifiers (row-permutation invariant!)
    grp_12 = df_ho.groupby(["arch", "d", "seed"], as_index=False).agg(n=("sq_diff", "count"), sq_diff=("sq_diff", "mean"))
    assert len(grp_12) == 12 and (grp_12["n"] == 2).all()
    grp_6 = df_ho.groupby(["d", "seed"], as_index=False).agg(n=("sq_diff", "count"), sq_diff=("sq_diff", "mean"))
    assert len(grp_6) == 6 and (grp_6["n"] == 4).all()
    p_prosp_12blocks = exact_sign_flip_p(grp_12["sq_diff"].to_numpy(float))
    p_prosp_6streams = exact_sign_flip_p(grp_6["sq_diff"].to_numpy(float))
    e0_24 = df_ho["e0"].to_numpy(float)
    e1_24 = df_ho["e1"].to_numpy(float)
    n0_span_conv = float(df_conv["N_nonemb"].max() / df_conv["N_nonemb"].min())

    out = dict(
        n_runs=84,
        G_widths=7,
        exact_cubic_N0_span_dense=n0_span_dense,
        N0_span_causal_conv=n0_span_conv,
        N0_min_max_dense=[float(df_dense["N_nonemb"].min()), float(df_dense["N_nonemb"].max())],
        N0_min_max_causal_conv=[float(df_conv["N_nonemb"].min()), float(df_conv["N_nonemb"].max())],
        per_width_table=per_width_table,
        paired_untying_did_21pairs=did_21_summary,
        paired_untying_did_7widths=did_7widths_summary,
        paired_continuous_c=paired_c_results,
        nested_lowo_crosstie=nested_by_arch,
        prospective_unseen_d7_d8=prospective_unseen_d7_d8,
        prospective_pooled_24test=dict(
            rmse_c0=math.sqrt(float(np.mean(e0_24 ** 2))),
            rmse_c1=math.sqrt(float(np.mean(e1_24 ** 2))),
            ratio_c1_over_c0=math.sqrt(float(np.mean(e1_24 ** 2))) / max(math.sqrt(float(np.mean(e0_24 ** 2))), 1e-12),
            p_signflip_12paired_blocks=p_prosp_12blocks,
            p_signflip_6shared_token_streams=p_prosp_6streams,
        ),
        total_wall_min=round(float(df["wall_s"].sum() / 60.0), 2),
    )
    return out, devs


def main() -> None:
    part_ab = json.loads((OUT / "part_a_b.json").read_text())
    c1, devs1 = analyze_c1()
    c2, devs2 = analyze_c2()
    all_devs = sorted(devs1 | devs2)
    assert len(all_devs) == 1, f"Expected single uniform GPU device across all 120 endpoints, got {all_devs}"

    # Step-down Holm-Bonferroni correction across Pillar 36C's 4 pre-registered primary tests
    raw_p_36c = dict(
        H36C_1a_shared_ckpt_steps=c1["pooled_12pairs"]["delta_steps_shared"]["p_signflip_exact"],
        H36C_1b_shared_ckpt_unique_tost=c1["pooled_12pairs"]["tost_unique_margin_0030"]["p_tost"],
        H36C_2a_arch_untying_did=c2["paired_untying_did_21pairs"]["p_signflip_exact"],
        H36C_2b_prospective_unseen_c0_vs_c1=c2["prospective_pooled_24test"]["p_signflip_12paired_blocks"],
    )
    holm_p_36c = holm_adjust(raw_p_36c)

    summary = dict(
        prereg_commit="18b935f",
        devices=all_devs,
        pillar_36A=part_ab["pillar_36A"],
        pillar_36B=part_ab["pillar_36B"],
        pillar_36C=dict(
            substudy_36C1_shared_ckpt_data_rep=c1,
            substudy_36C2_matched_7w_arch_and_extrapolation=c2,
            primary_pvals_raw=raw_p_36c,
            primary_pvals_holm=holm_p_36c,
        ),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Wrote complete Exp 36 summary to {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
