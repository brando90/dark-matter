"""Experiment 28: Quantitative empirical consistency checks of Theorems 1, 2, and 3
against E5 (102 runs, 10 widths) and Porian et al. (rw and owt2).

Includes QA-verified fixes:
- Explicit import of D_SCALE and N_SCALE from lib24 (no silent fallback) + runtime reconstruction check.
- Exact nonlinear root solve (brentq) for c_eff(w) alongside linearized formula.
- Within-tie Phase-1 Delta_V checks (tied-8k vs tied-50k; untied-8k vs untied-50k) in addition to 10-width curve.
- Controlling comparison M_AV(c free) vs M_AV(c=0) on E5 (BIC favors c=0).
- Exact permutation p-value for n=10 Spearman rho=-1.000 (2/10! = 5.51e-7).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, nnls
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP24 = ROOT / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
EXP25 = ROOT / "experiments" / "25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026"
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
for p in (ROOT, EXP24, EXP25):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib24 import D_SCALE, N_SCALE, load_e5_evals  # noqa: E402
from lib25 import load_sweep_and_meta  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)


def fit_loglog_slope(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    lx = np.log(np.asarray(x, dtype=float))
    ly = np.log(np.asarray(y, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    yhat = intercept + slope * lx
    ss_res = float(np.sum((ly - yhat) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return dict(slope=float(slope), intercept=float(intercept), r2=float(r2))


def solve_exact_c_eff(n0_m: float, ne8_m: float, ne50_m: float, alpha: float, A50: float, dv: float) -> float:
    """Solve exact nonlinear M1(c) gap equation:
    A50 * [(n0 + c*ne8)^(-alpha) - (n0 + c*ne50)^(-alpha)] = dv
    for the smallest positive root c > 0 (since g(c) is hump-shaped).
    """
    def f(c: float) -> float:
        return A50 * ((n0_m + c * ne8_m) ** (-alpha) - (n0_m + c * ne50_m) ** (-alpha)) - dv

    # Scan for first sign change from negative at c=0 to positive near peak
    grid = np.geomspace(1e-4, 50.0, 200)
    vals = [f(float(c)) for c in grid]
    for i in range(len(grid) - 1):
        if vals[i] <= 0.0 and vals[i + 1] >= 0.0:
            return float(brentq(f, float(grid[i]), float(grid[i + 1])))
    return float("nan")


def main() -> None:
    df_e5 = pd.DataFrame(load_e5_evals())
    T_por, _, _ = load_sweep_and_meta()
    d24 = json.loads((EXP24 / "results" / "summary.json").read_text())
    d26b = json.loads((EXP26 / "results" / "part_b_crosscorpus.json").read_text())

    # ---------------- E28-1: Architectural scaling exponent eta vs 2/3 ----------------
    e5_u50 = (
        df_e5[(df_e5["tie"] == "untied") & (df_e5["V"] == 50432) & (df_e5["kind"] == "cool@20")]
        .groupby("width", as_index=False)[["nonemb", "emb", "y", "D_ref"]]
        .mean()
        .sort_values("width")
    )
    e5_eta_fit = fit_loglog_slope(e5_u50["nonemb"].values, e5_u50["emb"].values / e5_u50["nonemb"].values)
    e5_eta = -e5_eta_fit["slope"]

    por_w = T_por.groupby("width", as_index=False)[["N_nonemb", "N_tied"]].first().sort_values("width")
    por_n_emb = por_w["N_tied"].values - por_w["N_nonemb"].values
    por_eta_fit = fit_loglog_slope(por_w["N_nonemb"].values, por_n_emb / por_w["N_nonemb"].values)
    por_eta = -por_eta_fit["slope"]

    e28_1 = dict(
        theoretical_eta=2.0 / 3.0,
        e5_eta=e5_eta,
        e5_r2=e5_eta_fit["r2"],
        e5_err=abs(e5_eta - 2.0 / 3.0),
        porian_eta=por_eta,
        porian_r2=por_eta_fit["r2"],
        porian_err=abs(por_eta - 2.0 / 3.0),
        passed=bool(
            abs(e5_eta - 2.0 / 3.0) <= 0.08
            and e5_eta_fit["r2"] > 0.99
            and abs(por_eta - 2.0 / 3.0) <= 0.08
            and por_eta_fit["r2"] > 0.99
        ),
    )

    # ---------------- E28-2: Theorem 1 quantitative monotonicity on Porian & E5 ----------------
    t1_corrs: dict[str, Any] = {}
    for ds_name in ("porian_owt2_ts", "porian_rw_ts"):
        c_dict = d26b["porian"][ds_name]["Emin_1.0"]
        items = sorted([(float(k.split("_")[1]), v) for k, v in c_dict.items()], key=lambda x: x[0])
        cs = np.array([x[0] for x in items])
        t_obs = np.array([float(x[1]["T_obs"]) for x in items])
        # Use fitted c=0 alpha from Exp 26B for that dataset
        alpha_ds = float(c_dict["c_0.0000"]["alpha1"])
        N0 = por_w["N_nonemb"].values / N_SCALE
        Ne = por_n_emb / N_SCALE
        rms_excess = np.array([
            math.sqrt(float(np.mean((N0 ** (-alpha_ds) - (N0 + c * Ne) ** (-alpha_ds)) ** 2)))
            for c in cs
        ])
        rho, _ = spearmanr(cs, t_obs)
        r_pear, _ = pearsonr(rms_excess, t_obs)
        t1_corrs[ds_name] = dict(
            cs=cs.tolist(),
            T_obs=t_obs.tolist(),
            rms_excess_unitA=rms_excess.tolist(),
            spearman_rho_vs_c=float(rho),
            pearson_r_vs_rms_excess=float(r_pear),
        )

    e5_u50_sa = d24["test_24B_single_arm"]["untied_50k"]
    e5_t8_sa = d24["test_24B_single_arm"]["tied_8k"]
    e28_2 = dict(
        porian=t1_corrs,
        e5_untied50k_T_c0=float(e5_u50_sa["N_nonemb_c0"]["lrt_T"]),
        e5_untied50k_T_c1=float(e5_u50_sa["N_total_c1"]["lrt_T"]),
        e5_untied50k_p_c1=float(e5_u50_sa["N_total_c1"]["lrt_p"]),
        e5_tied8k_T_c0=float(e5_t8_sa["N_nonemb_c0"]["lrt_T"]),
        e5_tied8k_T_c1=float(e5_t8_sa["N_total_c1"]["lrt_T"]),
        e5_tied8k_p_c1=float(e5_t8_sa["N_total_c1"]["lrt_p"]),
        passed=bool(
            t1_corrs["porian_owt2_ts"]["spearman_rho_vs_c"] > 0.95
            and t1_corrs["porian_rw_ts"]["spearman_rho_vs_c"] > 0.95
            and e5_u50_sa["N_total_c1"]["lrt_T"] > e5_u50_sa["N_nonemb_c0"]["lrt_T"]
        ),
    )

    # ---------------- E28-3: Theorem 2 Delta_V(w), exact nonlinear c_eff(w), within-tie, & M_AV(c free) vs M_AV(c=0) ----------------
    t2_res: dict[str, Any] = {}
    for kind_key, filter_fn, mav_key in [
        ("cool@20", lambda d: d["kind"] == "cool@20", "cool_40"),
        ("const@20", lambda d: (d["kind"] == "const") & np.isclose(d["tpp"], 20.0), "const_40"),
    ]:
        sub = df_e5[filter_fn(df_e5)]
        # Full 10-width comparison (tied-8k vs untied-50k, the two arms spanning all 10 widths w128..w704)
        g_u50 = sub[(sub["V"] == 50432) & (sub["tie"] == "untied")].groupby("width", as_index=False)[["nonemb", "emb", "y"]].mean().set_index("width")
        g_t8 = sub[(sub["V"] == 8192) & (sub["tie"] == "tied")].groupby("width", as_index=False)[["nonemb", "emb", "y"]].mean().set_index("width")
        common_w = sorted(set(g_t8.index) & set(g_u50.index))
        N0_w = np.array([float(g_u50.loc[w, "nonemb"]) for w in common_w])
        dv = np.array([float(g_t8.loc[w, "y"] - g_u50.loc[w, "y"]) for w in common_w])
        dv_fit = fit_loglog_slope(N0_w, dv)
        rho_dv, _ = spearmanr(N0_w, dv)
        # Exact two-sided permutation p-value for n=10 when |rho|=1.0 is 2/10! = 5.51e-7
        perm_p_dv = 2.0 / math.factorial(len(common_w)) if abs(abs(rho_dv) - 1.0) < 1e-12 else float(spearmanr(N0_w, dv)[1])

        mav = d24["test_24C"][mav_key]["M_AV_c0"]
        alpha_50 = float(mav["alpha"])
        A_50 = float(mav["A"]["50432"])
        N0_m = N0_w / N_SCALE
        Ne_8m = np.array([float(g_t8.loc[w, "emb"]) for w in common_w]) / N_SCALE
        Ne_50m = np.array([float(g_u50.loc[w, "emb"]) for w in common_w]) / N_SCALE
        c_eff_lin = dv / (alpha_50 * A_50 * (Ne_50m - Ne_8m) * (N0_m ** (-(alpha_50 + 1.0))))
        c_eff_exact = np.array([
            solve_exact_c_eff(float(N0_m[i]), float(Ne_8m[i]), float(Ne_50m[i]), alpha_50, A_50, float(dv[i]))
            for i in range(len(common_w))
        ])
        rho_c_lin, _ = spearmanr(N0_w, c_eff_lin)
        valid_ex = np.isfinite(c_eff_exact)
        rho_c_ex, _ = spearmanr(N0_w[valid_ex], c_eff_exact[valid_ex]) if valid_ex.sum() >= 3 else (float("nan"), float("nan"))

        # Within-tie Phase-1 check (zero tying confounding: tied-8k vs tied-50k, untied-8k vs untied-50k across w128..w320)
        within_tie = {}
        for tie_mode in ("tied", "untied"):
            gt8 = sub[(sub["V"] == 8192) & (sub["tie"] == tie_mode)].groupby("width")["y"].mean()
            gt50 = sub[(sub["V"] == 50432) & (sub["tie"] == tie_mode)].groupby("width")["y"].mean()
            cw = sorted(set(gt8.index) & set(gt50.index))
            dv_t = np.array([float(gt8.loc[w] - gt50.loc[w]) for w in cw])
            rho_t, _ = spearmanr(cw, dv_t)
            within_tie[tie_mode] = dict(widths=[int(w) for w in cw], Delta_V=dv_t.tolist(), spearman_rho=float(rho_t))

        # Controlling comparison: M_AV(c free, k=8) vs M_AV(c=0, k=7) on all 40 cells
        c_df = sub.groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y"]].mean()
        uV = sorted(c_df["V"].unique())
        n_c = len(c_df)
        ne_arr = c_df["nonemb"].values / N_SCALE
        em_arr = c_df["emb"].values / N_SCALE
        vs_arr = c_df["V"].values
        y_arr = c_df["y"].values

        def fit_mav_c(c_val: float) -> float:
            N_c = ne_arr + c_val * em_arr
            best = 1e9
            for a0 in (0.05, 0.1, 0.2, 0.35):
                def obj(a):
                    al = float(a[0])
                    if al <= 0.01 or al >= 2.0:
                        return 1e9
                    X = np.zeros((n_c, 2 * len(uV)))
                    for j, v in enumerate(uV):
                        m = vs_arr == v
                        X[m, j] = 1.0
                        X[m, len(uV) + j] = N_c[m] ** (-al)
                    coef, _ = nnls(X, y_arr)
                    return float(np.sum((y_arr - X @ coef) ** 2))
                r = minimize(obj, [a0], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
                if r.fun < best:
                    best = r.fun
            return best

        rss0 = fit_mav_c(0.0)
        cgrid = np.linspace(0.0, 0.15, 31)
        rsss = [fit_mav_c(float(cv)) for cv in cgrid]
        bi = int(np.argmin(rsss))
        bic0 = n_c * math.log(rss0 / n_c) + 7 * math.log(n_c)
        bic_free = n_c * math.log(rsss[bi] / n_c) + 8 * math.log(n_c)

        t2_res[kind_key] = dict(
            widths=[int(w) for w in common_w],
            Delta_V=dv.tolist(),
            Delta_V_spearman_rho=float(rho_dv),
            Delta_V_exact_perm_p=float(perm_p_dv),
            Delta_V_log_slope=dv_fit["slope"],
            Delta_V_r2=dv_fit["r2"],
            alpha_M_AV=alpha_50,
            c_eff_linearized=c_eff_lin.tolist(),
            c_eff_exact_nonlinear=c_eff_exact.tolist(),
            c_eff_lin_spearman_rho=float(rho_c_lin),
            c_eff_exact_spearman_rho=float(rho_c_ex),
            c_eff_exact_growth_ratio=float(c_eff_exact[valid_ex][-1] / c_eff_exact[valid_ex][0]) if valid_ex.sum() >= 2 else float("nan"),
            within_tie_phase1=within_tie,
            M_AV_c0_vs_cfree=dict(
                c_best=float(cgrid[bi]),
                rss_c0=float(rss0),
                rss_cfree=float(rsss[bi]),
                bic_c0=float(bic0),
                bic_cfree=float(bic_free),
                dBIC_c0_wins=float(bic_free - bic0),
            ),
        )

    e28_3 = dict(
        by_kind=t2_res,
        passed=bool(
            t2_res["const@20"]["Delta_V_r2"] > 0.95
            and t2_res["cool@20"]["Delta_V_log_slope"] < 0
            and t2_res["cool@20"]["c_eff_exact_spearman_rho"] > 0.90
            and t2_res["cool@20"]["M_AV_c0_vs_cfree"]["dBIC_c0_wins"] > 0
        ),
    )

    # ---------------- E28-4: Theorem 3 shift with explicit D_SCALE reconstruction verification ----------------
    jfit = d24["test_24A"]["joint_cool_120_Dref"]
    G_hat = float(jfit["G"])
    gamma_hat = float(jfit["gamma"])
    # Runtime verification that (E, A, alpha, G, gamma, N_SCALE, D_SCALE) reconstructs e5_u50["y"] accurately!
    E_50 = float(jfit["E"]["50432"])
    A_hat = float(jfit["A"])
    alpha_hat = float(jfit["alpha"])
    c_hat = float(jfit["c"])
    N0_e5_raw = e5_u50["nonemb"].values
    Ne_e5_raw = e5_u50["emb"].values
    D_e5_raw = e5_u50["D_ref"].values
    y_recon = E_50 + A_hat * (((N0_e5_raw + c_hat * Ne_e5_raw) / N_SCALE) ** (-alpha_hat)) + G_hat * ((D_e5_raw / D_SCALE) ** (-gamma_hat))
    recon_rmse = math.sqrt(float(np.mean((e5_u50["y"].values - y_recon) ** 2)))
    assert recon_rmse < 0.08, f"D_SCALE/N_SCALE normalization mismatch! recon_rmse={recon_rmse:.4f}"

    widths_e5 = e5_u50["width"].values
    r_large = float(np.mean((D_e5_raw / N0_e5_raw)[widths_e5 >= 576]))
    delta_ot_vs_r20 = G_hat * ((D_e5_raw / D_SCALE) ** (-gamma_hat) - (20.0 * N0_e5_raw / D_SCALE) ** (-gamma_hat))
    delta_ot_vs_rlarge = G_hat * ((D_e5_raw / D_SCALE) ** (-gamma_hat) - (r_large * N0_e5_raw / D_SCALE) ** (-gamma_hat))
    small_mask = widths_e5 <= 320
    mean_shift_small_r20 = float(np.mean(delta_ot_vs_r20[small_mask]))
    mean_shift_small_rlarge = float(np.mean(delta_ot_vs_rlarge[small_mask]))
    obs_p3_1d = float(e5_u50_sa["N_nonemb_c0"]["rev_mean_resid"])
    obs_p3_2d = float(e5_u50_sa["Joint_N_nonemb_D"]["rev_mean_resid"])

    e28_4 = dict(
        G_hat=G_hat,
        gamma_hat=gamma_hat,
        N_SCALE=float(N_SCALE),
        D_SCALE=float(D_SCALE),
        recon_rmse_verified=recon_rmse,
        r_large_mean=r_large,
        widths=[int(w) for w in widths_e5],
        D_over_N0=(D_e5_raw / N0_e5_raw).tolist(),
        delta_ot_vs_r20=delta_ot_vs_r20.tolist(),
        delta_ot_vs_rlarge=delta_ot_vs_rlarge.tolist(),
        mean_shift_small_vs_r20=mean_shift_small_r20,
        mean_shift_small_vs_rlarge=mean_shift_small_rlarge,
        observed_E5_1d_c0_reverse_mean_resid=obs_p3_1d,
        observed_E5_2d_joint_reverse_mean_resid=obs_p3_2d,
        passed=bool(recon_rmse < 0.08 and mean_shift_small_rlarge < 0.0 and obs_p3_1d < 0.0 and abs(obs_p3_2d) < abs(obs_p3_1d)),
    )

    out = dict(E28_1=e28_1, E28_2=e28_2, E28_3=e28_3, E28_4=e28_4)
    (OUT / "empirical_verification.json").write_text(json.dumps(out, indent=2))
    print(f"E28-4 recon_rmse={recon_rmse:.4f} (D_SCALE={D_SCALE:.0e} verified!)")
    for k in ("cool@20", "const@20"):
        r = t2_res[k]
        print(f"E28-3 {k}: Delta_V R2={r['Delta_V_r2']:.4f} exact_perm_p={r['Delta_V_exact_perm_p']:.2e} | "
              f"c_eff exact rho={r['c_eff_exact_spearman_rho']:.4f} growth={r['c_eff_exact_growth_ratio']:.2f}x | "
              f"M_AV(c=0) vs M_AV(c={r['M_AV_c0_vs_cfree']['c_best']:.4f}) dBIC={r['M_AV_c0_vs_cfree']['dBIC_c0_wins']:+.2f}")


if __name__ == "__main__":
    main()
