"""Experiment 20 control gate (12-01-2026), run before any scored real fit. See README.md, "Control gate".

Per Porian grid (rw_bc, owt2_bc, rw_ts, owt2_ts): planted truth = in-sample fit of `e5_c` (or `tied`) to all real points;
20 replicates per truth with per-width seed-sd Gaussian noise; each replicate scored on the largest-third size holdout
for e5_c, tied and tied_drop2.
    python3 -P controls.py --workers 4      -> results/controls.csv, results/control_truths.csv, results/gate.json
"""
import argparse
import json
import os
import resource
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

import e20lib as L

GRIDS = L.PORIAN_CLOUDS
TRUTHS = ("e5_c", "tied")
SCORED = ("e5_c", "tied", "tied_drop2")
REPS = 20


def _truth(grid, tv):
    df = L.load_cloud(grid)
    N = L.count(df, tv, False)
    return L.fit_joint(N, df.D.values, df.y.values)


def one(task):
    grid, ti, rep, tparams = task
    df = L.load_cloud(grid)
    tv = TRUTHS[ti]
    sd = L.seed_sd_fn(grid.split("_")[1])(df.width.values)
    rng = np.random.default_rng([L.SEED, GRIDS.index(grid), ti, rep])
    y = L.predict(np.asarray(tparams), L.count(df, tv, False), df.D.values) + sd * rng.standard_normal(len(df))
    sim = df.copy()
    sim["y"] = y
    sz = L.sizes(sim)
    ntr = L.n_train_largest_third(len(sz))
    train, held = sz[:ntr], sz[ntr:]
    hm = sim.size_id.isin(held).values
    out = dict(grid=grid, truth=tv, rep=rep, n_train_sizes=ntr, n_held_sizes=len(held), n_held_points=int(hm.sum()))
    for v in SCORED:
        f, N = L.fit_variant(sim, v, train, False)
        out[f"rmse_{v}"] = L.rmse(L.errors(sim, v, f, N, hm))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, start = time.time(), datetime.now(timezone.utc).isoformat()
    hashes = L.input_hashes()
    truths, trows = {}, []
    for g in GRIDS:
        for ti, tv in enumerate(TRUTHS):
            f = _truth(g, tv)
            truths[(g, ti)] = L.params(f).tolist()
            trows.append(dict(grid=g, truth=tv, **f))
    pd.DataFrame(trows).to_csv(L.HERE / "results" / "control_truths.csv", index=False)
    tasks = [(g, ti, r, truths[(g, ti)]) for g in GRIDS for ti in range(len(TRUTHS)) for r in range(REPS)]
    with Pool(a.workers) as pool:
        rows = pool.map(one, tasks, chunksize=1)
    d = pd.DataFrame(rows)
    d["e5_minus_tied"] = d.rmse_e5_c - d.rmse_tied
    d["e5_minus_drop2"] = d.rmse_e5_c - d.rmse_tied_drop2
    d.to_csv(L.HERE / "results" / "controls.csv", index=False)
    gate = {}
    for g in GRIDS:
        pe = d[(d.grid == g) & (d.truth == "e5_c")]
        pt = d[(d.grid == g) & (d.truth == "tied")]
        g1 = int((pe.rmse_e5_c < pe.rmse_tied).sum())
        g2 = float(pe.e5_minus_drop2.median())
        g3 = int(((pt.rmse_tied - pt.rmse_e5_c) >= 0.005).sum())
        gate[g] = dict(G1_e5_beats_tied=g1, G1_pass=g1 >= 16, G2_median_e5_minus_drop2=g2, G2_pass=g2 <= 0.005,
                       G3_false_wins=g3, G3_pass=g3 <= 4,
                       median_e5_minus_tied_on_e5_truth=float(pe.e5_minus_tied.median()),
                       median_e5_minus_tied_on_tied_truth=float(pt.e5_minus_tied.median()),
                       median_e5_minus_drop2_on_tied_truth=float(pt.e5_minus_drop2.median()))
        gate[g]["grid_pass"] = gate[g]["G1_pass"] and gate[g]["G2_pass"] and gate[g]["G3_pass"]
    gate_all = dict(per_grid=gate, gate_pass=all(v["grid_pass"] for v in gate.values()), replicates=REPS)
    (L.HERE / "results" / "gate.json").write_text(json.dumps(gate_all, indent=1) + "\n")
    ru_s, ru_c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    L.record_env("controls", dict(utc_start=start, utc_end=datetime.now(timezone.utc).isoformat(),
                                  wall_seconds=time.time() - t0, workers=a.workers,
                                  cpu_seconds=ru_s.ru_utime + ru_s.ru_stime + ru_c.ru_utime + ru_c.ru_stime,
                                  fits=len(tasks) * len(SCORED) + len(trows), input_sha256=hashes))
    print(json.dumps(gate_all, indent=1))


if __name__ == "__main__":
    main()
