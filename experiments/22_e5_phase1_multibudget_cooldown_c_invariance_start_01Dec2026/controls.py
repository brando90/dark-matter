"""Experiment 22 (12-01-2026): synthetic controls, run before any real-data verdict.

    OPENBLAS_NUM_THREADS=1 python controls.py [--n 40] [--B 300] [--workers 6]

Synthetic data sit on the real phase-1 design (the 30 configurations' N_nonemb, N_emb and vocab groups; the cool points'
real token counts d) with a law fitted on the real slices (M1 at c = 0.016 per slice; M1_joint at c = 0.016594):
  null           constant c = 0.016, per-seed noise sd 0.006 (const slices: mean of 3 seeds; cool slices: seed 0)
  width drift    c_w = 0.20, 0.12, 0.05, 0.02, 0.00 at w = 128 ... 320
  budget drift   c = -0.08 at tpp 2.5 to +0.02 at tpp 20, linear in log2(tpp) (-0.0467 at 5, -0.0133 at 10)
  joint null     M1_joint truth, noise sd 0.006 per point (cool points are single-seed)
  joint planted  + C n_c^-1.4 with C set so the term averages 0.15 nats over the six w128 configurations
Tests: per-width c_w vs shared c on const@20 and on cool@20; per-budget c_r vs shared c on cool@{5,10,20} and on
const@{2.5,5,10,20}; joint M1_joint vs M2_joint (c fixed at 0.016594). B bootstrap draws per test.
Gates: null rejections <= 6/40, planted detections >= 32/40, per test.
Writes results/controls.csv, results/controls_summary.json, results/controls_timing.json.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import lrt  # noqa: E402

SEED = 20261201
MODES = {"null": 0, "width": 1, "budget": 2, "joint_null": 3, "joint_planted": 4}
TESTS = {"width_const@20": 0, "width_cool@20": 1, "budget_cool": 2, "budget_const": 3, "joint_fixed_c": 4}
COOL = ["cool@5", "cool@10", "cool@20"]
CONST = ["const@2.5", "const@5", "const@10", "const@20"]

_G = {}


def _init():
    ev = C.load_evals()
    _G["Pd"] = {nm: C.slice_points(ev, nm) for nm in C.SLICES}
    _G["laws"] = lrt.base_laws(ev)
    J = C.joint_points(ev)
    _G["J"] = J
    _G["jnull"], _G["jplant"], _G["jtruth"] = lrt.joint_truth(J, C.joint_m1(J, J["y"], C.C_JOINT))


def run_task(task):
    mode, test, j, B = task
    t0 = time.process_time()
    Pd = _G["Pd"]
    bseed = [SEED, 2, MODES[mode], TESTS[test], j]
    if mode.startswith("joint"):
        rng = np.random.default_rng([SEED, 1, MODES[mode], j])
        y = _G["jnull"] + (_G["jplant"] if mode == "joint_planted" else 0) + rng.normal(0, lrt.SD_SEED, len(_G["jnull"]))
        r = lrt.lrt_joint(_G["J"], y, B, bseed)
    else:
        rng = np.random.default_rng([SEED, 1, MODES[mode], j])
        ys = lrt.synth_phase1(Pd, _G["laws"], mode, rng)
        if test.startswith("width"):
            nm = test.split("_")[1]
            r = lrt.lrt_width(Pd[nm], ys[nm], B, bseed)
        else:
            names = COOL if test == "budget_cool" else CONST
            r = lrt.lrt_budget([Pd[nm] for nm in names], [ys[nm] for nm in names], B, bseed)
    return dict(mode=mode, test=test, dataset=j, T=r["T"], p=r["p"], n_boot=r["n_boot"], reject=r["reject"],
                dBIC=r["dBIC"], cpu_s=time.process_time() - t0)


def tasks(n, B):
    out = []
    for j in range(n):
        out += [("null", t, j, B) for t in ("width_const@20", "width_cool@20", "budget_cool", "budget_const")]
        out += [("width", t, j, B) for t in ("width_const@20", "width_cool@20")]
        out += [("budget", t, j, B) for t in ("budget_cool", "budget_const")]
        out += [("joint_null", "joint_fixed_c", j, B), ("joint_planted", "joint_fixed_c", j, B)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(C.RESULTS, exist_ok=True)
    w0, c0 = time.time(), time.process_time()
    T = tasks(a.n, a.B)
    with Pool(a.workers, initializer=_init) as pool:
        rows = list(pool.imap_unordered(run_task, T, chunksize=1))
    rows.sort(key=lambda r: (r["mode"], r["test"], r["dataset"]))
    sfx = a.tag
    with open(C.RESULTS / f"controls{sfx}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summ = {}
    planted_for = {"width": ("width_const@20", "width_cool@20"), "budget": ("budget_cool", "budget_const"),
                   "joint_planted": ("joint_fixed_c",)}
    for test in TESTS:
        nulls = [r for r in rows if r["test"] == test and r["mode"] in ("null", "joint_null")]
        plant = [r for r in rows if r["test"] == test and r["mode"] in planted_for and test in planted_for[r["mode"]]]
        fp, pw = sum(r["reject"] for r in nulls), sum(r["reject"] for r in plant)
        gate_n, gate_p = int(np.floor(0.15 * a.n)), int(np.ceil(0.8 * a.n))
        summ[test] = dict(null_rejections=fp, null_n=len(nulls), planted_detections=pw, planted_n=len(plant),
                          planted_mode=plant[0]["mode"] if plant else None,
                          null_dBIC_pos=sum(r["dBIC"] > 0 for r in nulls), planted_dBIC_pos=sum(r["dBIC"] > 0 for r in plant),
                          gate_null_max=gate_n, gate_planted_min=gate_p,
                          passed=bool(fp <= gate_n and pw >= gate_p))
    with Pool(1, initializer=_init) as pool:
        truth = pool.apply(_truth)
    summ["_settings"] = dict(n_datasets=a.n, B=a.B, workers=a.workers, sd_seed=lrt.SD_SEED, c_const=lrt.C_CONST,
                             c_width=lrt.C_WIDTH, tpp_drift=lrt.TPP_DRIFT, plant_gamma=lrt.PLANT_GAMMA,
                             plant_size=lrt.PLANT_SIZE, alpha=lrt.ALPHA, truth=truth)
    json.dump(summ, open(C.RESULTS / f"controls_summary{sfx}.json", "w"), indent=1)
    timing = dict(wall_s=time.time() - w0, parent_cpu_s=time.process_time() - c0,
                  worker_cpu_s=float(sum(r["cpu_s"] for r in rows)), n_tasks=len(rows), workers=a.workers)
    json.dump(timing, open(C.RESULTS / f"controls_timing{sfx}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "_settings"}, indent=1))
    print(json.dumps(timing))


def _truth():
    return dict(laws=_G["laws"], joint=_G["jtruth"])


if __name__ == "__main__":
    main()
