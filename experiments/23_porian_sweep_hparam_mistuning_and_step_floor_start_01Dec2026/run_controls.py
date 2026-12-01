"""Experiment 23 controls (12-01-2026): 40 synthetic 566-run grids per gate on the real rw sweep design.

    OPENBLAS_NUM_THREADS=1 python -I run_controls.py --workers 4

Uses only the real design (w, depth, bs, lr, beta2, logged steps, counts) and the seed sd; synthetic losses replace
the real ones. Run before run_real.py. Writes results/controls_G1.csv, controls_G2.csv, controls_truth.json,
controls_gates.json and appends to results/run_log.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lib23 as L  # noqa: E402

R = 40
TRUTH_LAW = dict(E=2.0, A=2.8, alpha=0.14)        # design choice (not a fit): L(5M body) ~ 5.1, L(221M) ~ 3.35
G1_PEN = dict(C_lr=0.05, lr0=0.006, d95=0.01)     # width-independent LR / beta2 penalty, no step term
G2_SHAPE = dict(C_step=0.05, zeta=0.6, C_lr=0.05, c0=float(np.log(0.012)), c1=-0.25, d95=0.01)
G2_TARGET = 0.30                                  # smaller of the two variants' noiseless Delta_small


def law(T):
    n = T.N_e5.values / 1e6
    return TRUTH_LAW["E"] + TRUTH_LAW["A"] * n ** -TRUTH_LAW["alpha"]


def g1_truth(T):
    return (law(T) + G1_PEN["C_lr"] * np.log(T.lr.values / G1_PEN["lr0"]) ** 2
            + G1_PEN["d95"] * np.isclose(T.beta2.values, 0.95))


def g2_pen(T, k):
    s = G2_SHAPE
    ln = np.log(T.N_e5.values / 1e6)
    return (k * s["C_step"] * (T.logged_step.values / 1e4) ** -s["zeta"]
            + k * s["C_lr"] * (np.log(T.lr.values) - s["c0"] - s["c1"] * ln) ** 2)


def g2_truth(T, k):
    return law(T) + g2_pen(T, k) + G2_SHAPE["d95"] * np.isclose(T.beta2.values, 0.95)


def noiseless(T, mu):
    """True envelope targets (noiseless min and top-3 mean per width) and true Delta_small per variant."""
    env = {}
    for kind in ("min", "top3"):
        for w in L.WIDTHS:
            v = np.sort(mu[T.width.values == w])
            env[(kind, w)] = float(v[0] if kind == "min" else v[:3].mean())
    dl = {}
    a = L.Analysis(T, mu, {w: 0.0 for w in L.WIDTHS}, np.random.default_rng(0), B=2)
    for name in L.VARIANTS:
        vi = a.variant_index(name)
        for kind in ("min", "top3"):
            gap = {w: mu[vi[w]] - env[(kind, w)] for w in L.WIDTHS}
            dl[(name, kind)] = float(np.mean([gap[w] for w in L.SMALL]) - np.mean([gap[w] for w in L.LARGE]))
    return env, dl


def solve_k(T):
    lo, hi = 0.0, 50.0
    for _ in range(80):
        k = 0.5 * (lo + hi)
        _, dl = noiseless(T, g2_truth(T, k))
        v = min(dl[(n, L.PRIMARY_ENV)] for n in L.VARIANTS)
        lo, hi = (k, hi) if v < G2_TARGET else (lo, k)
    return 0.5 * (lo + hi)


def one(args):
    gate, rep, mu, seed = args
    T = DESIGN
    rng = np.random.default_rng(seed)
    y = mu + T.width.map(SD).values * rng.normal(0.0, 1.0, len(T))
    a = L.Analysis(T, y, SD, rng)
    env = a.envelope()
    tenv, tdl = noiseless(T, mu)
    row = dict(gate=gate, rep=rep, seed=seed)
    for kind in ("min", "top3"):
        for w in L.SMALL:
            row[f"env_err_{kind}_w{int(w)}"] = env[(kind, w)]["corr"] - tenv[(kind, w)]
            row[f"env_rawerr_{kind}_w{int(w)}"] = env[(kind, w)]["raw"] - tenv[(kind, w)]
    for name in L.VARIANTS:
        (p, lo, hi, _), _ = a.delta_variant(name, env)
        row.update({f"{name}_delta": p, f"{name}_lo": lo, f"{name}_hi": hi,
                    f"{name}_true": tdl[(name, L.PRIMARY_ENV)]})
    for tag, trw, tew in (("tiny", L.TINY_TRAIN, L.SMALL), ("large", L.LARGE_TRAIN, L.LARGE)):
        h = L.heldout(T, y, "N_e5", trw, tew)
        row.update({f"{tag}_rmse_base": h["rmse_base"], f"{tag}_rmse_hparam": h["rmse_hparam"],
                    f"{tag}_reduction": h["reduction"]})
    return row


def _init(T, sd):
    global DESIGN, SD
    DESIGN, SD = T, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", type=int, default=R)
    args = ap.parse_args()
    t0, c0 = time.time(), time.process_time()
    L.RESULTS.mkdir(exist_ok=True)
    with open(L.RESULTS / "run_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} run_controls.py start (no real loss read)\n")
    raw = L.load_raw()
    T = L.sweep_table(raw).drop(columns=["y"])  # the real losses are dropped before anything is computed
    sd = L.seed_sd()
    k = solve_k(T)
    mu1, mu2 = g1_truth(T), g2_truth(T, k)
    _, dl1 = noiseless(T, mu1)
    env2, dl2 = noiseless(T, mu2)
    truth = dict(law=TRUTH_LAW, G1_penalty=G1_PEN, G2_shape=G2_SHAPE, G2_scale_k=k,
                 G2_C_step=k * G2_SHAPE["C_step"], G2_C_lr=k * G2_SHAPE["C_lr"],
                 G1_true_delta={f"{n}|{kd}": v for (n, kd), v in dl1.items()},
                 G2_true_delta={f"{n}|{kd}": v for (n, kd), v in dl2.items()},
                 seed_sd=sd, reps=args.reps, B=L.B_BOOT, primary_env=L.PRIMARY_ENV)
    (L.RESULTS / "controls_truth.json").write_text(json.dumps(truth, indent=2))
    ss = np.random.SeedSequence(2301)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(2 * args.reps)]
    jobs = [("G1", r, mu1, seeds[r]) for r in range(args.reps)] + \
           [("G2", r, mu2, seeds[args.reps + r]) for r in range(args.reps)]
    with Pool(args.workers, initializer=_init, initargs=(T, sd)) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    D = pd.DataFrame(rows)
    g1, g2 = D[D.gate == "G1"].reset_index(drop=True), D[D.gate == "G2"].reset_index(drop=True)
    g1.to_csv(L.RESULTS / "controls_G1.csv", index=False)
    g2.to_csv(L.RESULTS / "controls_G2.csv", index=False)

    kind = L.PRIMARY_ENV
    cover = {n: int(((g1[f"{n}_lo"] <= 0) & (g1[f"{n}_hi"] >= 0)).sum()) for n in L.VARIANTS}
    med_bias = {f"{kd}_w{int(w)}": float(g1[f"env_err_{kd}_w{int(w)}"].median())
                for kd in ("min", "top3") for w in L.SMALL}
    g1_pass = all(v >= 34 for v in cover.values()) and all(abs(med_bias[f"{kind}_w{int(w)}"]) <= 0.01 for w in L.SMALL)
    det = {n: int(((g2[f"{n}_lo"] > 0) & (g2[f"{n}_delta"] >= 0.15)).sum()) for n in L.VARIANTS}
    cut = int((g2.tiny_reduction >= 0.30).sum())
    g2_pass = all(v >= 32 for v in det.values()) and cut >= 32
    gates = dict(G1=dict(coverage_of_zero=cover, need=">=34/40 per variant", median_env_bias=med_bias,
                         gate_env=kind, bias_need="|median| <= 0.01 at w96 and w128", passed=bool(g1_pass),
                         tiny_reduction_ge30_info=int((g1.tiny_reduction >= 0.30).sum())),
                 G2=dict(detected=det, need=">=32/40 per variant (lo > 0 and Delta >= 0.15)",
                         tiny_reduction_ge30=cut, cut_need=">=32/40", passed=bool(g2_pass),
                         large_reduction_ge30_info=int((g2.large_reduction >= 0.30).sum()),
                         median_delta={n: float(g2[f"{n}_delta"].median()) for n in L.VARIANTS}),
                 reps=args.reps, wall_s=time.time() - t0)
    (L.RESULTS / "controls_gates.json").write_text(json.dumps(gates, indent=2))
    with open(L.RESULTS / "run_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} run_controls.py done G1={g1_pass} G2={g2_pass} "
                f"wall={time.time() - t0:.1f}s main_cpu={time.process_time() - c0:.1f}s\n")
    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
