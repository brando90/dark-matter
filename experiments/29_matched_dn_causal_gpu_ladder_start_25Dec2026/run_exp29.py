"""Experiment 29 analysis: Controls-first verification (G29-1 & G29-3) and paired causal tests
H29-1, H29-2, H29-3 on the 40-run matched D/N_nonemb = 20 GPU ladder trained on SNAP mercury2.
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
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP24 = ROOT / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
for p in (ROOT, EXP24):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib24 import fit_m1_1d, fit_m_av_1d, load_e5_evals, profile_m1_1d  # noqa: E402

RAW = HERE / "raw"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

WIDTHS_5 = [128, 160, 224, 288, 320]
N_NONEMB_MAP = {128: 1048576.0, 160: 1740800.0, 224: 4300800.0, 288: 7962624.0, 320: 12533760.0}
REF_V = 50432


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


def run_synthetic_control_g29_3(n_reps: int = 20) -> dict[str, Any]:
    """Gate G29-3: Verify >= 90% synthetic power on the exact 5-width (w128..w320) design for:
    (a) H29-1: c=0 tied+untied pooled RMSE < c=1 pooled RMSE when truth is c=0;
    (b) H29-2: M_AV(c=0) beats M1(c) on BIC when truth is M_AV(c=0);
    (c) H29-3: Matched D/N_nonemb=20 eliminates the negative reverse residual of D=20*N_ref
        and L_E5(w) - L_Exp29(w) < 0 shrinks strictly monotonically from w128 to w320.
    """
    rng = np.random.default_rng(20261229)
    sd = 0.005  # realistic E5 seed SD
    E_true, A50_true, A8_true, alpha_true = 1.6, 3.4, 3.65, 0.22
    G_true, gamma_true = 0.425, 0.384  # Exp 24 joint (G, gamma) with D / 1e9

    h1_wins = 0
    h2_wins = 0
    h3_wins = 0

    for _ in range(n_reps):
        # Build synthetic 20-cell matched D/N_nonemb=20 table (5 widths x 2 ties x 2 vocabs)
        cells = []
        y_e5_u50 = []
        y_m29_u50 = []
        for w in WIDTHS_5:
            n0 = N_NONEMB_MAP[w]
            n_ref = n0 + REF_V * w
            d_m29 = 20.0 * n0 / 1e9
            d_e5 = 20.0 * n_ref / 1e9
            for V in (8192, 50432):
                A_v = A8_true if V == 8192 else A50_true
                for tie in ("tied", "untied"):
                    emb = float(V * w * (1 if tie == "tied" else 2))
                    y_m29 = E_true + A_v * ((n0 / 1e6) ** (-alpha_true)) + G_true * (d_m29 ** (-gamma_true)) + rng.normal(0, sd)
                    cells.append(dict(width=w, V=V, tie=tie, nonemb=n0, emb=emb, D_ref=d_m29 * 1e9, y=float(y_m29)))
                    if V == 50432 and tie == "untied":
                        y_e5 = E_true + A_v * ((n0 / 1e6) ** (-alpha_true)) + G_true * (d_e5 ** (-gamma_true)) + rng.normal(0, sd)
                        y_e5_u50.append(float(y_e5))
                        y_m29_u50.append(float(y_m29))

        # (a) H29-1: pooled 50k tied+untied fit under c=0 vs c=1
        u50_all = [c for c in cells if c["V"] == 50432]
        N0_arr = np.array([c["nonemb"] for c in u50_all])
        N1_arr = np.array([c["nonemb"] + c["emb"] for c in u50_all])
        y_arr = np.array([c["y"] for c in u50_all])
        if fit_1d_powerlaw(N0_arr, y_arr)["rmse"] < fit_1d_powerlaw(N1_arr, y_arr)["rmse"]:
            h1_wins += 1

        # (b) H29-2: M_AV(c=0) vs M1(c) BIC
        m1 = profile_m1_1d(cells)
        mav = fit_m_av_1d(cells)
        if mav["bic"] < m1["bic"]:
            h2_wins += 1

        # (c) H29-3: direct shift L_E5 - L_Exp29 < 0 and shrinking monotonically from w128 to w320
        diff = np.array(y_e5_u50) - np.array(y_m29_u50)
        rho, _ = spearmanr(WIDTHS_5, diff)  # diff is negative and moves toward 0 -> rho > +0.9
        if np.all(diff < 0.0) and rho >= 0.9:
            h3_wins += 1

    return dict(
        n_reps=n_reps,
        sd=sd,
        h1_c0_beats_c1=h1_wins,
        h2_mav_beats_m1=h2_wins,
        h3_paired_shift_monotonic=h3_wins,
        passed=bool(h1_wins >= int(0.9 * n_reps) and h2_wins >= int(0.9 * n_reps) and h3_wins >= int(0.9 * n_reps)),
    )


def load_raw_runs() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW.glob("*/result.json")):
        d = json.loads(p.read_text())
        m = d["meta"]
        args = m["args"]
        w = int(args["width"])
        if w not in WIDTHS_5:
            continue
        v = int(m["V"])
        vocab_name = args["vocab_name"]
        tie = "tied" if m["tied"] else "untied"
        seed = int(args["seed"])
        nonemb = float(m["N_nonemb"])
        emb = float(m["N_emb"])
        n_ref = float(m["N_ref"])
        bpt_ref = float(m["bpt_ref"])
        for ev in d["evals"]:
            kind = "cool" if str(ev["kind"]).startswith("cool") else "const"
            d_ref = float(ev["bytes"]) / bpt_ref
            rows.append(
                dict(
                    job_id=p.parent.name,
                    width=w,
                    V=v,
                    vocab_name=vocab_name,
                    tie=tie,
                    seed=seed,
                    nonemb=nonemb,
                    emb=emb,
                    n_ref=n_ref,
                    kind=kind,
                    y=float(ev["y"]),
                    D_ref=d_ref,
                    D_over_nonemb=d_ref / nonemb,
                    step=int(ev["step"]),
                )
            )
    return pd.DataFrame(rows)


def analyze_real(df: pd.DataFrame) -> dict[str, Any]:
    df_e5 = pd.DataFrame(load_e5_evals())
    d24 = json.loads((EXP24 / "results" / "summary.json").read_text())
    G_24 = float(d24["test_24A"]["joint_cool_120_Dref"]["G"])
    gamma_24 = float(d24["test_24A"]["joint_cool_120_Dref"]["gamma"])

    # G29-2: empirical seed-to-seed SD across seed 0 vs seed 1 pairs
    seed_stats = {}
    for kind in ("cool", "const"):
        sub = df[df["kind"] == kind]
        piv = sub.pivot_table(index=["width", "vocab_name", "tie"], columns="seed", values="y")
        diffs = (piv[0] - piv[1]).dropna().values
        sd_seed = float(np.sqrt(np.mean(diffs ** 2) / 2.0)) if len(diffs) else float("nan")
        seed_stats[kind] = dict(
            n_pairs=int(len(diffs)),
            sd_seed=sd_seed,
            max_abs_diff=float(np.max(np.abs(diffs))) if len(diffs) else float("nan"),
        )

    by_kind: dict[str, Any] = {}
    for kind in ("cool", "const"):
        sub = df[df["kind"] == kind]
        cells_df = (
            sub.groupby(["width", "V", "vocab_name", "tie"], as_index=False)[["nonemb", "emb", "y", "D_ref", "D_over_nonemb"]]
            .mean()
            .sort_values(["vocab_name", "tie", "width"])
        )

        # H29-1: Within-width tying invariance + pooled tied+untied RMSE (c=0 vs c=1)
        h1: dict[str, Any] = {}
        for vname, V in [("neox", 50432), ("bpe8k", 8192)]:
            gv = cells_df[cells_df["V"] == V]
            gt = gv[gv["tie"] == "tied"].set_index("width")
            gu = gv[gv["tie"] == "untied"].set_index("width")
            tie_diffs = {int(w): float(gu.loc[w, "y"] - gt.loc[w, "y"]) for w in WIDTHS_5}
            f_c0 = fit_1d_powerlaw(gv["nonemb"].values, gv["y"].values)
            f_c1 = fit_1d_powerlaw((gv["nonemb"] + gv["emb"]).values, gv["y"].values)
            h1[vname] = dict(
                untied_minus_tied_by_w=tie_diffs,
                mean_untied_minus_tied=float(np.mean(list(tie_diffs.values()))),
                n_untying_hurt=int(sum(1 for d in tie_diffs.values() if d > 0.0)),
                pooled_c0_rmse=f_c0["rmse"],
                pooled_c0_alpha=f_c0["alpha"],
                pooled_c1_rmse=f_c1["rmse"],
                pooled_c1_alpha=f_c1["alpha"],
            )

        # H29-2: Cross-vocab Delta_V(w) and M_AV(c=0) vs M1(c) + 5-fold LOWO-CV
        gv_all = cells_df.groupby(["width", "V"], as_index=False)[["nonemb", "emb", "y"]].mean()
        v8 = gv_all[gv_all["V"] == 8192].set_index("width")
        v50 = gv_all[gv_all["V"] == 50432].set_index("width")
        dv = np.array([float(v8.loc[w, "y"] - v50.loc[w, "y"]) for w in WIDTHS_5])
        rho_dv, p_dv = spearmanr(WIDTHS_5, dv)

        cell_dicts = [
            dict(width=int(r.width), V=int(r.V), tie=str(r.tie), nonemb=float(r.nonemb), emb=float(r.emb), D_ref=float(r.D_ref), y=float(r.y))
            for r in cells_df.itertuples()
        ]
        m1_c = profile_m1_1d(cell_dicts)
        m1_c0 = fit_m1_1d(cell_dicts, c=0.0)
        m_av = fit_m_av_1d(cell_dicts)

        sq_m1, sq_mav = [], []
        for w in WIDTHS_5:
            tr = [c for c in cell_dicts if c["width"] != w]
            te = [c for c in cell_dicts if c["width"] == w]
            f1 = profile_m1_1d(tr)
            fa = fit_m_av_1d(tr)
            for r in te:
                vk = r["V"] if r["V"] in f1["E"] else str(r["V"])
                p1 = f1["E"][vk] + f1["A"] * (((r["nonemb"] + f1["c"] * r["emb"]) / 1e6) ** (-f1["alpha"]))
                pa = fa["E"][vk] + fa["A"][vk] * ((r["nonemb"] / 1e6) ** (-fa["alpha"]))
                sq_m1.append((r["y"] - p1) ** 2)
                sq_mav.append((r["y"] - pa) ** 2)

        m1_c0_bic = float(m1_c0["n"] * math.log(m1_c0["rss"] / m1_c0["n"]) + m1_c0["k"] * math.log(m1_c0["n"]))
        h2 = dict(
            delta_V_by_w={int(w): float(dv[i]) for i, w in enumerate(WIDTHS_5)},
            delta_V_spearman_rho=float(rho_dv),
            delta_V_spearman_p=float(p_dv),
            M1_c=dict(c=m1_c["c"], rmse=m1_c["rmse"], bic=m1_c["bic"]),
            M1_c0=dict(rmse=m1_c0["rmse"], bic=m1_c0_bic),
            M_AV_c0=dict(rmse=m_av["rmse"], bic=m_av["bic"], alpha=m_av["alpha"], A=m_av["A"]),
            dBIC_M_AV_over_M1=float(m1_c["bic"] - m_av["bic"]),
            lowo_M1_rmse=math.sqrt(float(np.mean(sq_m1))),
            lowo_M_AV_rmse=math.sqrt(float(np.mean(sq_mav))),
        )

        # H29-3: Direct paired causal intervention L_E5(w) - L_Exp29(w) vs Theorem 3 closed-form shift
        e5_sub = df_e5[(df_e5["kind"] == "cool@20") if kind == "cool" else ((df_e5["kind"] == "const") & np.isclose(df_e5["tpp"], 20.0))]
        e5_cells = (
            e5_sub[e5_sub["width"].isin(WIDTHS_5)]
            .groupby(["width", "V", "tie"], as_index=False)[["nonemb", "emb", "y", "D_ref"]]
            .mean()
        )
        h3_arms: dict[str, Any] = {}
        for vname, V in [("neox", 50432), ("bpe8k", 8192)]:
            for tie in ("untied", "tied"):
                g29 = cells_df[(cells_df["V"] == V) & (cells_df["tie"] == tie)].set_index("width")
                ge5 = e5_cells[(e5_cells["V"] == V) & (e5_cells["tie"] == tie)].set_index("width")
                obs_shift = np.array([float(ge5.loc[w, "y"] - g29.loc[w, "y"]) for w in WIDTHS_5])
                pred_shift = np.array([
                    G_24 * ((float(ge5.loc[w, "D_ref"]) / 1e9) ** (-gamma_24) - (float(g29.loc[w, "D_ref"]) / 1e9) ** (-gamma_24))
                    for w in WIDTHS_5
                ])
                rho_sh, p_sh = spearmanr(obs_shift, pred_shift)
                rho_w, _ = spearmanr(WIDTHS_5, obs_shift)

                # Also compare 1D c=0 reverse extrapolation (fit upper 3 widths {224,288,320} -> predict {128,160})
                hi_ws, lo_ws = [224, 288, 320], [128, 160]
                f29_hi = fit_1d_powerlaw(g29.loc[hi_ws, "nonemb"].values, g29.loc[hi_ws, "y"].values)
                pred29_lo = f29_hi["E"] + f29_hi["A"] * ((g29.loc[lo_ws, "nonemb"].values / 1e6) ** (-f29_hi["alpha"]))
                rev29_mean = float(np.mean(g29.loc[lo_ws, "y"].values - pred29_lo))
                rev29_rmse = math.sqrt(float(np.mean((g29.loc[lo_ws, "y"].values - pred29_lo) ** 2)))

                fe5_hi = fit_1d_powerlaw(ge5.loc[hi_ws, "nonemb"].values, ge5.loc[hi_ws, "y"].values)
                prede5_lo = fe5_hi["E"] + fe5_hi["A"] * ((ge5.loc[lo_ws, "nonemb"].values / 1e6) ** (-fe5_hi["alpha"]))
                reve5_mean = float(np.mean(ge5.loc[lo_ws, "y"].values - prede5_lo))
                reve5_rmse = math.sqrt(float(np.mean((ge5.loc[lo_ws, "y"].values - prede5_lo) ** 2)))

                h3_arms[f"{tie}_{vname}"] = dict(
                    obs_L_E5_minus_Exp29={int(w): float(obs_shift[i]) for i, w in enumerate(WIDTHS_5)},
                    pred_thm3_shift={int(w): float(pred_shift[i]) for i, w in enumerate(WIDTHS_5)},
                    all_negative=bool(np.all(obs_shift < 0.0)),
                    spearman_obs_vs_thm3=float(rho_sh),
                    spearman_obs_vs_width=float(rho_w),
                    shift_mae_vs_thm3=float(np.mean(np.abs(obs_shift - pred_shift))),
                    rev_c0_E5_mean=reve5_mean,
                    rev_c0_E5_rmse=reve5_rmse,
                    rev_c0_Exp29_mean=rev29_mean,
                    rev_c0_Exp29_rmse=rev29_rmse,
                )

        by_kind[kind] = dict(H29_1=h1, H29_2=h2, H29_3=h3_arms)

    return dict(
        n_runs=int(df["job_id"].nunique()),
        D_over_nonemb_min=float(df["D_over_nonemb"].min()),
        D_over_nonemb_max=float(df["D_over_nonemb"].max()),
        seed_stats=seed_stats,
        by_kind=by_kind,
    )


def main() -> None:
    controls_only = "--controls-only" in sys.argv
    print("=== Running Exp 29 Control G29-3 (BEFORE real analysis) ===")
    g3 = run_synthetic_control_g29_3(n_reps=20)
    print(json.dumps(g3, indent=2))
    (OUT / "controls_g29_3.json").write_text(json.dumps(dict(G29_3=g3), indent=2))
    assert g3["passed"], "Gate G29-3 FAILED!"
    if controls_only:
        return

    df = load_raw_runs()
    assert len(df) > 0, f"No raw runs found in {RAW}"
    real = analyze_real(df)
    summary = dict(controls=dict(G29_3=g3), real=real)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(real, indent=2))


if __name__ == "__main__":
    main()
