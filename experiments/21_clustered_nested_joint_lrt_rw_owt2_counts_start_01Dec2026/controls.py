"""Folder 21 controls (12-01-2026): size and power of the width-RE nested joint-law test on every (dataset, schedule,
count) design grid (2 x 2 x 3 = 12 grids). Synthetic responses use the grid's real (N_c, D) points and real per-point sd.

Truth y = 2.0 + 3.0 (N_c/1e6)^-0.6 + 1.0 (D/1e9)^-0.2 (additive), optionally + c (N_c / N_c_min)^-1.4 (planted fast term,
c nats at the smallest model, width 96). Noise sd_i (sqrt(rho) u_g(i) + sqrt(1 - rho) z_i), u and z standard normal.
  null_indep     c 0,    rho 0     GATE G1: detections <= 10 of 100
  null_corr05    c 0,    rho 0.5   GATE G2: detections <= 10 of 100
  fast03_corr05  c 0.30, rho 0.5   GATE G3: detections >= 80 of 100
  fast02_corr05  c 0.20, rho 0.5   descriptive MDE curve, 50 replicates
  fast01_corr05  c 0.10, rho 0.5   descriptive MDE curve, 50 replicates
  null_corr08    c 0,    rho 0.8   descriptive, 50 replicates
B = 200 width-RE bootstrap draws per replicate; detect iff p <= 0.05. Seeds: SeedSequence([20261201, dataset, schedule,
count, control, replicate]) for the response and the same key + [1] for the bootstrap. Resumable: rows already in
results/controls/<ds>_<sched>_<count>.csv are skipped.
Usage: OPENBLAS_NUM_THREADS=1 python3 -P controls.py --workers 12 --only gates|mde|all
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import COUNTS, DATASETS, RESULTS, SCHEDULES, ClusteredDesign, count_values, fast_term_at, load_design

SEED, B = 20261201, 200
CONTROLS = {  # name: (planted c at the smallest model, rho, replicates, role)
    "null_indep": (0.0, 0.0, 100, "G1"),
    "null_corr05": (0.0, 0.5, 100, "G2"),
    "fast03_corr05": (0.30, 0.5, 100, "G3"),
    "fast02_corr05": (0.20, 0.5, 50, "MDE"),
    "fast01_corr05": (0.10, 0.5, 50, "MDE"),
    "null_corr08": (0.0, 0.8, 50, "MDE"),
}
NAMES = tuple(CONTROLS)
GATE_CONTROLS = tuple(k for k, v in CONTROLS.items() if v[3] != "MDE")
MDE_CONTROLS = tuple(k for k, v in CONTROLS.items() if v[3] == "MDE")
OUT = RESULTS / "controls"


def truth(N, D):
    return 2.0 + 3.0 * (N / 1e6) ** -0.6 + 1.0 * (D / 1e9) ** -0.2


def synthetic(N, D, sd, idx, W, control, rng):
    c, rho, _, _ = CONTROLS[control]
    y = truth(N, D) + c * (N / N.min()) ** -1.4
    z = rng.standard_normal(len(N))
    u = rng.standard_normal(W)[idx]
    return y + sd * (np.sqrt(rho) * u + np.sqrt(1.0 - rho) * z)


_CACHE = {}


def grid(ds, sched, count):
    key = (ds, sched, count)
    if key not in _CACHE:
        df = load_design(ds, sched)
        N = count_values(count, df.N_nonemb, df.width)
        _CACHE[key] = (N, df.D.values, df.sd.values, ClusteredDesign(N, df.D.values, df.sd.values, df.width.values))
    return _CACHE[key]


def one(task):
    ds, sched, count, control, rep = task
    N, D, sd, cd = grid(ds, sched, count)
    key = [SEED, DATASETS.index(ds), SCHEDULES.index(sched), COUNTS.index(count), NAMES.index(control), rep]
    y = synthetic(N, D, sd, cd.idx, cd.W, control, np.random.default_rng(np.random.SeedSequence(key)))
    t0, c0 = time.time(), time.process_time()
    r = cd.bootstrap(y, B=B, rng=np.random.default_rng(np.random.SeedSequence(key + [1])))
    f1, f2 = r["fit1"], r["fit2"]
    return dict(dataset=ds, schedule=sched, count=count, control=control, rep=rep, T=r["T"], p=r["p"],
                detect=int(r["detect"]), B=B, tau2_hat=r["tau2_hat"], sigma_eps2_hat=r["sigma_eps2_hat"],
                icc_hat=r["icc_hat"], sigma_hat=r["sigma_hat"], m1_alpha=f1.exps[0], m1_beta=f1.exps[1],
                m2_gamma=f2.exps[2], fast_at_w96=fast_term_at(f1, f2, N.min()),
                planted_at_w96=CONTROLS[control][0], seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)


def path(ds, sched, count):
    return OUT / f"{ds}_{sched}_{count}.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", choices=["gates", "mde", "all"], default="all")
    a = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise SystemExit("set OPENBLAS_NUM_THREADS=1")
    OUT.mkdir(parents=True, exist_ok=True)
    controls = {"gates": GATE_CONTROLS, "mde": MDE_CONTROLS, "all": NAMES}[a.only]
    done = set()
    for ds in DATASETS:
        for sched in SCHEDULES:
            for count in COUNTS:
                p = path(ds, sched, count)
                if p.exists():
                    t = pd.read_csv(p, keep_default_na=False)
                    done |= {(ds, sched, count, c, int(r)) for c, r in t[["control", "rep"]].itertuples(index=False)}
    tasks = [(ds, sched, count, c, r) for c in controls for r in range(CONTROLS[c][2]) for ds in DATASETS
             for sched in SCHEDULES for count in COUNTS if (ds, sched, count, c, r) not in done]
    print(f"{len(tasks)} replicates to run, {len(done)} already done, {a.workers} workers", flush=True)
    t0, n = time.time(), 0
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(one, tasks, chunksize=1):
            p = path(row["dataset"], row["schedule"], row["count"])
            pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)
            n += 1
            if n % 50 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} done, {time.time() - t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
