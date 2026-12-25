"""Experiment 28: Quantitative empirical verification of Theorems 1, 2, and 3
against E5 (102 runs, 10 widths) and Porian et al. (rw and owt2).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP24 = ROOT / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
EXP25 = ROOT / "experiments" / "25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026"
EXP26 = ROOT / "experiments" / "26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026"
for p in (ROOT, EXP24, EXP25):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib24 import load_e5_evals  # noqa: E402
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


def main() -> None:
    df_e5 = pd.DataFrame(load_e5_evals())
    T_por, _, _ = load_sweep_and_meta()
    d24 = json.loads((EXP24 / "results" / "summary.json").read_text())
    d26b = json.loads((EXP26 / "results" / "part_b_crosscorpus.json").read_text())

    # ---------------- E28-1: Empirical eta vs theoretical 2/3 ----------------
    e5_u50 = (
        df_e5[(df_e5["tie"] == "untied") & (df_e5["V"] == 50432) & (df_e5["kind"] == "cool@20")]
        .groupby("width", as_index=False)[["nonemb", "emb", "y", "D_ref"]]
        .mean()
        .sort_values("width")
    )
    e5_eta_fit = fit_loglog_slope(e5_u50["nonemb"].values, e5_u50["emb"].values / e5_u50["nonemb"].values)
    e5_eta = -e5_eta_fit["slope"]

    por_w = (
        T_por.groupby("width", as_index=False)[["N_nonemb", "N_tied"]]
        .first()
        .sort_values("width")
    )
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

    # ---------------- E28-2: Theorem 1 analytical excess vs observed T_obs(c) ----------------
    t1_corrs: dict[str, Any] = {}
    for ds_name in ("porian_owt2_ts", "porian_rw_ts"):
        c_dict = d26b["porian"][ds_name]["Emin_1.0"]
        items = sorted([(float(k.split("_")[1]), v) for k, v in c_dict.items()], key=lambda x: x[0])
        cs = np.array([x[0] for x in items])
        t_obs = np.array([float(x[1]["T_obs"]) for x in items])
        N0 = por_w["N_nonemb"].values / 1e6
        Ne = por_n_emb / 1e6
        rms_excess = np.array([
            math.sqrt(float(np.mean((3.0 * (N0 ** (-0.25) - (N0 + c * Ne) ** (-0.25))) ** 2)))
            for c in cs
        ])
        rho, pval = spearmanr(rms_excess, t_obs)
        t1_corrs[ds_name] = dict(
            cs=cs.tolist(),
            T_obs=t_obs.tolist(),
            rms_excess=rms_excess.tolist(),
            spearman_rho=float(rho),
            spearman_p=float(pval),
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
            t1_corrs["porian_owt2_ts"]["spearman_rho"] > 0.95
            and t1_corrs["porian_rw_ts"]["spearman_rho"] > 0.95
            and e5_u50_sa["N_total_c1"]["lrt_T"] > e5_u50_sa["N_nonemb_c0"]["lrt_T"]
        ),
    )

    # ---------------- E28-3: Theorem 2 Delta_V(w) ~ N0^(-alpha) and c_eff(w) ~ N0^(+eta) ----------------
    t2_res: dict[str, Any] = {}
    for kind_key, filter_fn, mav_key in [
        ("cool@20", lambda d: d["kind"] == "cool@20", "cool_40"),
        ("const@20", lambda d: (d["kind"] == "const") & np.isclose(d["tpp"], 20.0), "const_40"),
    ]:
        sub = df_e5[filter_fn(df_e5)]
        g = sub.groupby(["width", "V"], as_index=False)[["nonemb", "emb", "y"]].mean()
        v8 = g[g["V"] == 8192].set_index("width")
        v50 = g[g["V"] == 50432].set_index("width")
        common_w = sorted(set(v8.index) & set(v50.index))
        N0_w = np.array([float(v50.loc[w, "nonemb"]) for w in common_w])
        y8 = np.array([float(v8.loc[w, "y"]) for w in common_w])
        y50 = np.array([float(v50.loc[w, "y"]) for w in common_w])
        dv = y8 - y50
        dv_fit = fit_loglog_slope(N0_w, dv)
        mav = d24["test_24C"][mav_key]["M_AV_c0"]
        alpha_50 = float(mav["alpha"])
        A_50 = float(mav["A"]["50432"])
        N0_m = N0_w / 1e6
        Ne_8m = np.array([float(v8.loc[w, "emb"]) for w in common_w]) / 1e6
        Ne_50m = np.array([float(v50.loc[w, "emb"]) for w in common_w]) / 1e6
        c_eff_w = dv / (alpha_50 * A_50 * (Ne_50m - Ne_8m) * (N0_m ** (-(alpha_50 + 1.0))))
        rho_c, p_c = spearmanr(N0_w, c_eff_w)
        c_eff_slope = fit_loglog_slope(N0_w, c_eff_w)
        t2_res[kind_key] = dict(
            widths=[int(w) for w in common_w],
            Delta_V=dv.tolist(),
            Delta_V_log_slope=dv_fit["slope"],
            Delta_V_r2=dv_fit["r2"],
            alpha_M_AV=alpha_50,
            c_eff_by_w=c_eff_w.tolist(),
            c_eff_spearman_rho=float(rho_c),
            c_eff_spearman_p=float(p_c),
            c_eff_log_slope=c_eff_slope["slope"],
            c_eff_r2=c_eff_slope["r2"],
        )

    e28_3 = dict(
        by_kind=t2_res,
        passed=bool(
            t2_res["cool@20"]["Delta_V_r2"] > 0.95
            and t2_res["cool@20"]["Delta_V_log_slope"] < 0
            and t2_res["cool@20"]["c_eff_spearman_rho"] > 0.90
        ),
    )

    # ---------------- E28-4: Theorem 3 closed-form overtraining shift vs E5 P3 ----------------
    jfit = d24["test_24A"]["joint_cool_120_Dref"]
    G_hat = float(jfit["G"])
    gamma_hat = float(jfit["gamma"])
    # In lib24, D_ref is in units of 1e6 tokens (N_scale = 1e6, D_scale = 1e6 -> check scaling in lib24):
    # Wait: verify lib24 scaling! In joint_cool_120_Dref, G=0.4253, gamma=0.3844, A=3.647, alpha=0.0470.
    # Let's check exact normalization in lib24: N / 1e6 and D / 1e9 (or D / 1e6? Check directly!).
    N0_e5_raw = e5_u50["nonemb"].values
    D_e5_raw = e5_u50["D_ref"].values
    widths_e5 = e5_u50["width"].values
    r_large = float(np.mean((D_e5_raw / N0_e5_raw)[widths_e5 >= 576]))
    # Check lib24's exact D_scale by reading it from lib24
    import lib24
    d_scale = float(getattr(lib24, "D_SCALE", 1e9))
    # Compute shift in lib24's exact units (G * (D / D_scale)^(-gamma))
    delta_ot_vs_r20 = G_hat * ((D_e5_raw / d_scale) ** (-gamma_hat) - (20.0 * N0_e5_raw / d_scale) ** (-gamma_hat))
    delta_ot_vs_rlarge = G_hat * ((D_e5_raw / d_scale) ** (-gamma_hat) - (r_large * N0_e5_raw / d_scale) ** (-gamma_hat))
    small_mask = widths_e5 <= 320
    mean_shift_small_r20 = float(np.mean(delta_ot_vs_r20[small_mask]))
    mean_shift_small_rlarge = float(np.mean(delta_ot_vs_rlarge[small_mask]))
    obs_p3_1d = float(e5_u50_sa["N_nonemb_c0"]["rev_mean_resid"])
    obs_p3_2d = float(e5_u50_sa["Joint_N_nonemb_D"]["rev_mean_resid"])

    e28_4 = dict(
        G_hat=G_hat,
        gamma_hat=gamma_hat,
        d_scale=d_scale,
        r_large_mean=r_large,
        widths=[int(w) for w in widths_e5],
        D_over_N0=(D_e5_raw / N0_e5_raw).tolist(),
        delta_ot_vs_r20=delta_ot_vs_r20.tolist(),
        delta_ot_vs_rlarge=delta_ot_vs_rlarge.tolist(),
        mean_shift_small_vs_r20=mean_shift_small_r20,
        mean_shift_small_vs_rlarge=mean_shift_small_rlarge,
        observed_E5_1d_c0_reverse_mean_resid=obs_p3_1d,
        observed_E5_2d_joint_reverse_mean_resid=obs_p3_2d,
        passed=bool(mean_shift_small_rlarge < 0.0 and obs_p3_1d < 0.0 and abs(obs_p3_2d) < abs(obs_p3_1d)),
    )

    out = dict(E28_1=e28_1, E28_2=e28_2, E28_3=e28_3, E28_4=e28_4)
    (OUT / "empirical_verification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
