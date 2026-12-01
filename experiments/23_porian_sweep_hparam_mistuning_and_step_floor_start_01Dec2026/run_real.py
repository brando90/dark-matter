"""Experiment 23 real-data analysis (12-01-2026), run after run_controls.py.

    OPENBLAS_NUM_THREADS=1 python -P run_real.py

Writes results/real_*.csv, results/real_summary.json, appends to results/run_log.txt.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lib23 as L  # noqa: E402

sys.path.insert(0, str(L.ROOT))
from py_src.two_term_lrt import bootstrap_lr_test  # noqa: E402

SEED = 2302


def main():
    t0, c0 = time.time(), time.process_time()
    gates = json.loads((L.RESULTS / "controls_gates.json").read_text())
    with open(L.RESULTS / "run_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} run_real.py start; controls G1={gates['G1']['passed']} "
                f"G2={gates['G2']['passed']}\n")
    raw = L.load_raw()
    T = L.sweep_table(raw)
    sd = L.seed_sd()
    S = L.seed_runs(raw)
    seed_check = S.groupby("width").y.agg(["count", "std"]).reset_index()
    seed_check["sd_csv"] = seed_check.width.map(sd)
    assert len(T) == 566 and len(S) == 42, (len(T), len(S))
    assert np.allclose(seed_check["std"], seed_check.sd_csv, rtol=0, atol=1e-12)

    # ---- design table and D/N
    rows = []
    for w, g in T.groupby("width"):
        r0 = g.iloc[0]
        rows.append(dict(width=w, depth=r0.depth, configurations=len(g), N_nonemb=r0.N_nonemb, N_tied=r0.N_tied,
                         N_e5=r0.N_e5, DN_tied_maxstep_median=float(np.median(g.maxstep_tokens / g.N_tied)),
                         DN_tied_logged_median=float(np.median(g.logged_tokens / g.N_tied)),
                         logged_tokens_median=float(np.median(g.logged_tokens)), seed_sd=sd[w]))
    W = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    a = L.Analysis(T, T.y.values, sd, rng)
    env = a.envelope()
    for kind in ("min", "top3"):
        W[f"env_{kind}_raw"] = [env[(kind, w)]["raw"] for w in L.WIDTHS]
        W[f"env_{kind}_bias"] = [env[(kind, w)]["bias"] for w in L.WIDTHS]
        W[f"env_{kind}_corr"] = [env[(kind, w)]["corr"] for w in L.WIDTHS]
    best = T.loc[T.groupby("width").y.idxmin()]
    W["best_configuration"] = [f"bs {r.bs:g}, lr {r.lr:g}, beta2 {r.beta2:g}" for r in best.itertuples()]

    # ---- Delta_small per variant (primary top3 envelope; min envelope alongside)
    drows, gaps = [], []
    for name in L.VARIANTS:
        vi = a.variant_index(name)
        for kind in ("top3", "min"):
            (p, lo, hi, _), gp = a.delta_variant(name, env, kind)
            drows.append(dict(variant=name, envelope=kind, delta=p, lo=lo, hi=hi))
            for w in L.WIDTHS:
                gaps.append(dict(variant=name, envelope=kind, width=w, L_variant=T.y.values[vi[w]],
                                 logged_step=T.logged_step.values[vi[w]], gap=gp[w]))
    # ---- TS at each width's median sweep logged token count
    ts = L.ts_runs(raw)
    rng_ts = np.random.default_rng(SEED + 1)
    tsp, tsd, tsrows = {}, {}, []
    for w in L.WIDTHS:
        r = ts[w]
        tok = float(W.loc[W.width == w, "logged_tokens_median"].iloc[0])
        step = tok / (r["bs"] * r["seq_len"])
        tsp[w] = L.interp_log(step, r["steps"], r["losses"])
        tsd[w] = tsp[w] + sd[w] * rng_ts.normal(0, 1, L.B_BOOT)
        tsrows.append(dict(variant="TS", width=w, bs=r["bs"], lr=r["lr"], beta2=r["beta2"], tokens=tok,
                           TS_step=step, TS_last_step=float(r["steps"].max()), L_variant=tsp[w]))
    TSd = pd.DataFrame(tsrows)
    for kind in ("top3", "min"):
        (p, lo, hi, _), gp = a.delta_external(tsp, tsd, env, kind)
        drows.append(dict(variant="TS", envelope=kind, delta=p, lo=lo, hi=hi))
        for w in L.WIDTHS:
            gaps.append(dict(variant="TS", envelope=kind, width=w, L_variant=tsp[w],
                             logged_step=float(TSd.loc[TSd.width == w, "TS_step"].iloc[0]), gap=gp[w]))
    Dl, G = pd.DataFrame(drows), pd.DataFrame(gaps)

    # ---- marginal decomposition
    mrows, mdl = [], []
    for name in L.VARIANTS:
        M, dl = a.marginals(name, env)
        mrows.append(M)
        for f, (p, lo, hi, _) in dl.items():
            mdl.append(dict(variant=name, factor=f, delta=p, lo=lo, hi=hi))
    Mw, Md = pd.concat(mrows), pd.DataFrame(mdl)

    # ---- held-out M_base vs M_hparam, three counts
    hrows, preds = [], []
    for count in L.COUNTS:
        for tag, trw, tew in (("tiny", L.TINY_TRAIN, L.SMALL), ("large", L.LARGE_TRAIN, L.LARGE)):
            h = L.heldout(T, T.y.values, count, trw, tew)
            te = T.width.isin(tew).values
            if count == "N_e5":
                P = T.loc[te, ["width", "bs", "lr", "beta2", "logged_step", "y"]].copy()
                P["held_out"] = tag
                P["pred_base"], P["pred_hparam"] = h["pred_base_test"], h["pred_hparam_test"]
                preds.append(P)
            hrows.append({k: v for k, v in h.items() if not k.startswith("pred_")} | dict(held_out=tag))
    H = pd.DataFrame(hrows)
    H["p_base"] = H.p_base.map(lambda v: json.dumps([round(x, 6) for x in v]))
    H["p_hparam"] = H.p_hparam.map(lambda v: json.dumps([round(x, 6) for x in v]))
    Pr = pd.concat(preds)

    # ---- bootstrap LRT (B = 1000; alpha fast, beta < alpha slow) on the 7-width fixed_b64 ladder and on L_env
    vi = a.variant_index("fixed_b64_lr3e3_b95")
    ladders = {"fixed_b64_lr3e3_b95": np.array([T.y.values[vi[w]] for w in L.WIDTHS]),
               "L_env_top3_corr": W.env_top3_corr.values}
    lrows = []
    for lname, yv in ladders.items():
        for count in L.COUNTS:
            r = bootstrap_lr_test(W[count].values, yv, B=1000, rng=SEED + 7)
            lrows.append(dict(ladder=lname, count=count, n_points=r.n_points, T=r.T, p_value=r.p_value,
                              k_exceed=r.k_exceed, B_used=r.B_used, detect=r.detect,
                              n_nonfinite_boot=r.n_nonfinite_boot, sigma_hat=r.sigma_hat,
                              E1=r.one_term.E, alpha1=r.one_term.alpha, E2=r.two_term.E, alpha_fast=r.two_term.alpha,
                              beta_slow=r.two_term.beta, collapsed=r.two_term.collapsed))
    LR = pd.DataFrame(lrows)

    # ---- verdict
    c1 = {n: bool(((Dl.variant == n) & (Dl.envelope == L.PRIMARY_ENV) & (Dl.delta > 0.15) & (Dl.lo > 0.05)).any())
          for n in L.VARIANTS}
    he = H[H["count"] == "N_e5"].set_index("held_out")
    c2 = {t: bool(he.loc[t, "reduction"] >= 0.30) for t in ("tiny", "large")}
    gates_ok = gates["G1"]["passed"] and gates["G2"]["passed"]
    conditional = "PASS" if (all(c1.values()) and all(c2.values())) else "FAIL"
    verdict = ("PASS (HPARAM / STEP MISMATCH EXPLAINS FIXED-RECIPE BEND AND IS PREDICTABLE)"
               if gates_ok and conditional == "PASS" else
               ("UNRESOLVED (control gate failed)" if not gates_ok else "FAIL"))

    W.to_csv(L.RESULTS / "real_widths.csv", index=False)
    Dl.to_csv(L.RESULTS / "real_delta.csv", index=False)
    G.to_csv(L.RESULTS / "real_gaps.csv", index=False)
    TSd.to_csv(L.RESULTS / "real_ts.csv", index=False)
    Mw.to_csv(L.RESULTS / "real_marginals_by_width.csv", index=False)
    Md.to_csv(L.RESULTS / "real_marginals_delta.csv", index=False)
    H.to_csv(L.RESULTS / "real_heldout.csv", index=False)
    Pr.to_csv(L.RESULTS / "real_heldout_predictions.csv.gz", index=False)
    LR.to_csv(L.RESULTS / "real_lrt.csv", index=False)
    T.to_csv(L.RESULTS / "real_sweep_table.csv.gz", index=False)
    summ = dict(verdict=verdict, gates_ok=gates_ok, conditional_table_reading=conditional, criterion1=c1,
                criterion2=c2, n_runs=len(T), n_seed_runs=len(S), B=L.B_BOOT, primary_env=L.PRIMARY_ENV,
                wall_s=time.time() - t0, main_cpu_s=time.process_time() - c0)
    (L.RESULTS / "real_summary.json").write_text(json.dumps(summ, indent=2))
    with open(L.RESULTS / "run_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} run_real.py done verdict={verdict} "
                f"wall={time.time() - t0:.1f}s\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
