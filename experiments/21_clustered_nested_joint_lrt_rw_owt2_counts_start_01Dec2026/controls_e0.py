"""Folder 21 boundary controls at the real fitted law (12-01-2026, follow-up to the E = 0 gap named in results.md).

The first controls (controls.py) simulated a generic truth y = 2.0 + 3.0 n^-0.6 + 1.0 d^-0.2 and seed-sd noise. The real e5_c
joint fits on TS sit at E = 0 with alpha about 0.05 (owt2 TS e5_c: E 0, A 3.4828, alpha 0.0556, B 0.6549, beta 0.3281; rw TS
e5_c: E 0, A 3.6124, alpha 0.0499, B 0.7887, beta 0.2461), a shape those controls never simulated. Here the truth is, for each
grid, the REAL M1 fit (E, A, alpha, B, beta) on the real losses, evaluated at the grid's own (N_c, D), and the noise is the
real fitted noise: sd_i x sigma_hat_real x (sqrt(rho) u_g + sqrt(1 - rho) z_i), sigma_hat_real = sqrt(RSS_1 / (npts - 5)) of
that real fit. The real width random effect is estimated at 0 on TS, so rho = 0 is the real shape.
Grids: owt2 TS e5_c and rw TS e5_c (the two grids whose real fit lands on E = 0 and that enter the pre-registered rule).
  e0_null        c 0,    rho 0   GATE E1: detections <= 10 of 100 (size at the real E = 0 shape)
  e0_fast03      c 0.30, rho 0   GATE E3: detections >= 40 of 50 (power at +0.30 nats at width 96)
  e0_fast01      c 0.10, rho 0   descriptive power at +0.10 nats, 50 replicates
Planted fast term: c (N_c / N_c_min)^-1.4 added to the truth, as in controls.py. B = 200 width-RE bootstrap draws, detect iff
p <= 0.05, seeds SeedSequence([20261201, 77, dataset, control, replicate]) for the response and the same key + [1] for
the bootstrap. Resumable: rows already in results/controls_e0/<ds>_TS_e5_c.csv are skipped.
Usage: OPENBLAS_NUM_THREADS=1 python3 -P controls_e0.py --workers 8 [--limit-reps 2]
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import DATASETS, RESULTS, ClusteredDesign, Design, N_PARAMS_M1, count_values, fast_term_at, load_design

SEED, B = 20261201, 200
SCHED, COUNT = "TS", "e5_c"
GRIDS = ("owt2", "rw")
CONTROLS = {"e0_null": (0.0, 0.0, 100, "E1"), "e0_fast03": (0.30, 0.0, 50, "E3"), "e0_fast01": (0.10, 0.0, 50, "DESC")}
NAMES = tuple(CONTROLS)
OUT = RESULTS / "controls_e0"
_CACHE = {}


def grid(ds):
    if ds not in _CACHE:
        df = load_design(ds, SCHED)
        N, D, sd = count_values(COUNT, df.N_nonemb, df.width), df.D.values, df.sd.values
        T, f1, f2 = Design(N, D, sd).statistic(df.y.values)
        (E, A, Bc), (al, be) = f1.coef, f1.exps
        truth = E + A * (N / 1e6) ** -al + Bc * (D / 1e9) ** -be
        sigma = float(np.sqrt(f1.rss / (len(N) - N_PARAMS_M1)))
        _CACHE[ds] = dict(N=N, D=D, sd=sd, truth=truth, sigma=sigma, cd=ClusteredDesign(N, D, sd, df.width.values),
                          law=dict(E=E, A=A, alpha=al, B=Bc, beta=be, sigma_hat=sigma, T_real=T))
    return _CACHE[ds]


def one(task):
    ds, control, rep = task
    g = grid(ds)
    c, rho, _, _ = CONTROLS[control]
    key = [SEED, 77, DATASETS.index(ds), NAMES.index(control), rep]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    cd = g["cd"]
    z, u = rng.standard_normal(len(g["N"])), rng.standard_normal(cd.W)[cd.idx]
    y = g["truth"] + c * (g["N"] / g["N"].min()) ** -1.4 + g["sd"] * g["sigma"] * (np.sqrt(rho) * u + np.sqrt(1 - rho) * z)
    t0, c0 = time.time(), time.process_time()
    r = cd.bootstrap(y, B=B, rng=np.random.default_rng(np.random.SeedSequence(key + [1])))
    f1, f2 = r["fit1"], r["fit2"]
    return dict(dataset=ds, schedule=SCHED, count=COUNT, control=control, rep=rep, T=r["T"], p=r["p"],
                detect=int(r["detect"]), B=B, tau2_hat=r["tau2_hat"], icc_hat=r["icc_hat"], sigma_hat=r["sigma_hat"],
                m1_E=f1.coef[0], m1_alpha=f1.exps[0], m1_beta=f1.exps[1], m2_gamma=f2.exps[2],
                fast_at_w96=fast_term_at(f1, f2, g["N"].min()), planted_at_w96=c, truth_sigma=g["sigma"],
                seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-reps", type=int, default=0, help="timing test: only this many replicates per control")
    a = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise SystemExit("set OPENBLAS_NUM_THREADS=1")
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for ds in GRIDS:
        p = OUT / f"{ds}_{SCHED}_{COUNT}.csv"
        if p.exists():
            t = pd.read_csv(p, keep_default_na=False)
            done |= {(ds, c, int(r)) for c, r in t[["control", "rep"]].itertuples(index=False)}
    tasks = [(ds, c, r) for c in NAMES for r in range(a.limit_reps or CONTROLS[c][2]) for ds in GRIDS
             if (ds, c, r) not in done]
    print(f"{len(tasks)} replicates to run, {len(done)} done, {a.workers} workers", flush=True)
    for ds in GRIDS:
        print(ds, "real law:", grid(ds)["law"], flush=True)
    t0, n = time.time(), 0
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(one, tasks, chunksize=1):
            p = OUT / f"{row['dataset']}_{SCHED}_{COUNT}.csv"
            pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)
            n += 1
            if n % 20 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} done, {time.time() - t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
