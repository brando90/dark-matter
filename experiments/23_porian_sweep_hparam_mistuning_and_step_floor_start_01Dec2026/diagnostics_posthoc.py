"""Experiment 23 post hoc diagnostics (12-01-2026), written after the controls and real fits were read.
They do not change the verdict.

    OPENBLAS_NUM_THREADS=1 python -P diagnostics_posthoc.py --workers 4

D1  G1 null rerun with the w96 seed sd (0.0619) replaced by the w128 sd (0.0120): is the G1 failure the w96 noise?
D2  M_hparam tiny-end held-out on the real data from 60 random starts: is the 4.83-nat RMSE an optimizer failure or an
    unidentified step term? Also the held-out RMSE of M_hparam with the step term removed (C_step = 0).
D3  Loss against batch size at lr 0.003, beta2 0.99 per width: is loss monotone in logged steps, as the additive step
    term assumes?
Writes results/posthoc_diagnostics.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lib23 as L  # noqa: E402
import run_controls as RC  # noqa: E402


def d1_one(args):
    rep, mu, seed, sd = args
    T = RC.DESIGN
    rng = np.random.default_rng(seed)
    y = mu + T.width.map(sd).values * rng.normal(0.0, 1.0, len(T))
    a = L.Analysis(T, y, sd, rng)
    env = a.envelope()
    tenv, _ = RC.noiseless(T, mu)
    out = dict(rep=rep)
    for w in L.SMALL:
        out[f"env_err_top3_w{int(w)}"] = env[("top3", w)]["corr"] - tenv[("top3", w)]
    for n in L.VARIANTS:
        (p, lo, hi, _), _ = a.delta_variant(n, env)
        out[f"{n}_cover"] = bool(lo <= 0 <= hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    raw = L.load_raw()
    Treal = L.sweep_table(raw)
    T = Treal.drop(columns=["y"])
    sd = L.seed_sd()
    sd_mod = dict(sd)
    sd_mod[96.0] = sd[128.0]
    mu1 = RC.g1_truth(T)
    ss = np.random.SeedSequence(2301)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(80)][:40]   # same seeds as the G1 replicates
    with Pool(args.workers, initializer=RC._init, initargs=(T, sd_mod)) as pool:
        rows = pool.map(d1_one, [(r, mu1, seeds[r], sd_mod) for r in range(40)])
    D1 = pd.DataFrame(rows)
    d1 = dict(cover={n: int(D1[f"{n}_cover"].sum()) for n in L.VARIANTS},
              median_env_bias_top3={f"w{int(w)}": float(D1[f"env_err_top3_w{int(w)}"].median()) for w in L.SMALL})

    # D2
    y = Treal.y.values
    tr, te = Treal.width.isin(L.TINY_TRAIN).values, Treal.width.isin(L.SMALL).values
    X = L.design(Treal, "N_e5")
    Xtr, Xte = ({k: v[m] for k, v in X.items()} for m in (tr, te))
    rng = np.random.default_rng(5)
    lb, ub = np.array(L.LB_H), np.array(L.UB_H)
    fits = []
    for _ in range(60):
        s = lb + (ub - lb) * rng.uniform(0.02, 0.5, 9)
        r = L._fit(L.pred_hparam, Xtr, y[tr], [s], L.LB_H, L.UB_H)
        fits.append(dict(train=L.rmse(L.pred_hparam(r.x, Xtr), y[tr]), test=L.rmse(L.pred_hparam(r.x, Xte), y[te]),
                         C_step=float(r.x[3]), zeta=float(r.x[4])))
    F = pd.DataFrame(fits)
    near = F[F.train <= F.train.min() + 1e-4]
    lb0, ub0 = lb.copy(), ub.copy()
    ub0[3], ub0[4] = 1e-8, 0.01           # C_step ~ 0 and zeta <= 0.01: step term removed (< 1e-7 nats here)
    r0 = L._fit(L.pred_hparam, Xtr, y[tr], [[2.0, 2.0, 0.15, 0.0, 0.005, 0.05, np.log(0.006), -0.3, 0.01],
                                             [1.0, 3.0, 0.1, 0.0, 0.005, 0.02, np.log(0.006), 0.0, 0.04]], lb0, ub0)
    fb = L.fit_base(Xtr, y[tr])
    d2 = dict(n_starts=60, best_train_rmse=float(F.train.min()),
              starts_within_1e4_of_best=int(len(near)),
              test_rmse_range_among_those=[float(near.test.min()), float(near.test.max())],
              zeta_range_among_those=[float(near.zeta.min()), float(near.zeta.max())],
              no_step_term_test_rmse=L.rmse(L.pred_hparam(r0.x, Xte), y[te]),
              no_step_term_train_rmse=L.rmse(L.pred_hparam(r0.x, Xtr), y[tr]),
              base_test_rmse=L.rmse(L.pred_base(fb.x, Xte), y[te]))

    # D3
    s = Treal[np.isclose(Treal.lr, 0.003) & np.isclose(Treal.beta2, 0.99)]
    d3 = {str(int(w)): {str(int(b)): round(float(v), 4) for b, v in zip(g.bs, g.y)} for w, g in s.groupby("width")}
    out = dict(D1_G1_with_w96_sd_set_to_w128=d1, D2_tiny_heldout_random_starts=d2,
               D3_loss_vs_bs_at_lr3e3_b99=d3)
    (L.RESULTS / "posthoc_diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
