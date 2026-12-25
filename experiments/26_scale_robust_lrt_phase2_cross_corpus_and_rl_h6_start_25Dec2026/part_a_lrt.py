"""Experiment 26A: Scale-robust LRT benchmark (additive vs log-parametric vs wild bootstrap).

Benchmarks on the exact Exp 17 loss ranges ([2, 3.4], [2, 5.5], [2, 10]), 600 additive-noise null ladders,
600 log-normal multiplicative-noise null ladders (relative sd 0.005), 40 strong planted, 40 weak planted.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from py_src.two_term_lrt import N_REF, fit_chunked, lrt_stat  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_lrt_mode(
    N: np.ndarray,
    L: np.ndarray,
    mode: str,
    B: int = 199,
    level: float = 0.05,
    rng_seed: int = 0,
    early_stop: bool = True,
) -> tuple[float, float, bool]:
    """Run 2-term vs 1-term LRT under mode in {'additive', 'log_param', 'wild_normal'}."""
    n = np.asarray(N, dtype=float) / N_REF
    y = np.asarray(L, dtype=float)
    npts = len(n)
    f1, f2 = fit_chunked(n, y[None, :])
    rss1, rss2 = float(f1["rss"][0]), float(f2["rss"][0])
    if not (np.isfinite(rss1) and np.isfinite(rss2)):
        return 0.0, 1.0, False
    T = float(lrt_stat(npts, rss1, rss2))
    if T <= 0.0:
        return 0.0, 1.0, False

    mu = float(f1["E"][0]) + float(f1["a"][0]) * (n ** (-float(f1["alpha"][0])))
    k_max = int(math.floor(level * (B + 1) + 1e-9)) - 1
    rng = np.random.default_rng(rng_seed)

    if mode == "additive":
        sig = math.sqrt(rss1 / (npts - 3))
        eps = rng.normal(0.0, 1.0, (B, npts))
        Yb = mu[None, :] + sig * eps
    elif mode == "log_param":
        log_r = np.log(np.maximum(y, 1e-12) / np.maximum(mu, 1e-12))
        sig_log = float(np.sqrt(np.sum(log_r ** 2) / (npts - 3)))
        eps = rng.normal(0.0, 1.0, (B, npts))
        Yb = mu[None, :] * np.exp(sig_log * eps)
    elif mode == "wild_normal":
        # HC2-like df-inflated residual wild bootstrap: r_i * sqrt(n/(n-3)) * w_i, w_i ~ N(0, 1)
        resid = (y - mu) * math.sqrt(npts / max(npts - 3, 1))
        w = rng.normal(0.0, 1.0, (B, npts))
        Yb = mu[None, :] + resid[None, :] * w
    else:
        raise ValueError(mode)

    k = 0
    b_used = 0
    stages = [(0, 49), (49, B)] if (early_stop and B > 49) else [(0, B)]
    tol = 1e-9 * max(T, 1.0)
    for lo, hi in stages:
        if k > k_max:
            break
        g1, g2 = fit_chunked(n, Yb[lo:hi])
        Ts = lrt_stat(npts, g1["rss"], g2["rss"])
        bad = ~np.isfinite(Ts)
        k += int(((Ts >= T - tol) | bad).sum())
        b_used = hi
    p = (1 + k) / (b_used + 1)
    detect = bool(b_used == B and k <= k_max)
    return T, p, detect


def make_ladder_configs():
    # Three loss ranges matching Exp 17: [2, 3.4], [2, 5.5], [2, 10]
    # N in [1e5, 1e9] (n in [0.1, 1000]), 15 points log-spaced
    N = np.geomspace(1e5, 1e9, 15)
    n = N / N_REF
    # E=1.8, alpha=0.35 -> n^-0.35 ranges from 0.1^-0.35=2.239 down to 1000^-0.35=0.089
    configs = [
        ("range_2_3.4", N, 1.8, 0.72, 0.35),   # ~1.86 to 3.41
        ("range_2_5.5", N, 1.8, 1.65, 0.35),   # ~1.95 to 5.49
        ("range_2_10",  N, 1.8, 3.65, 0.35),   # ~2.13 to 9.97
    ]
    return configs


def _eval_batch(args):
    N, Y, mode, B, seed_base = args
    rej = 0
    for i in range(len(Y)):
        if run_lrt_mode(N, Y[i], mode, B=B, rng_seed=seed_base + i)[2]:
            rej += 1
    return rej


def run_part_a() -> dict:
    t0 = time.time()
    configs = make_ladder_configs()
    modes = ("additive", "log_param", "wild_normal")
    rng = np.random.default_rng(2026122510)
    n_per_cell = 200  # 3 cells * 200 = 600 additive + 600 multiplicative
    n_workers = min(8, os.cpu_count() or 4)

    results = {m: dict(additive={}, multiplicative={}, strong_planted=0, weak_planted=0) for m in modes}

    # Build all shared synthetic datasets first (identical seeds & draws)
    tasks = []
    meta = []
    for cname, N, E, a, alpha in configs:
        n = N / N_REF
        mu = E + a * (n ** (-alpha))
        Y_add = mu[None, :] + rng.normal(0.0, 0.015, (n_per_cell, len(N)))
        Y_mul = mu[None, :] * np.exp(rng.normal(0.0, 0.005, (n_per_cell, len(N))))
        for m in modes:
            tasks.append((N, Y_add, m, 199, 10000))
            meta.append((m, "additive", cname, n_per_cell))
            tasks.append((N, Y_mul, m, 199, 20000))
            meta.append((m, "multiplicative", cname, n_per_cell))

    _, N, E, a, alpha = configs[1]
    n = N / N_REF
    mu_strong = E + a * (n ** (-alpha)) + 0.08 * (n ** (-(alpha + 1.2)))
    mu_weak = E + a * (n ** (-alpha)) + 0.004 * (n ** (-(alpha + 1.2)))
    Y_strong = mu_strong[None, :] + rng.normal(0.0, 0.015, (40, len(N)))
    Y_weak = mu_weak[None, :] + rng.normal(0.0, 0.015, (40, len(N)))
    for m in modes:
        tasks.append((N, Y_strong, m, 199, 30000))
        meta.append((m, "strong_planted", None, 40))
        tasks.append((N, Y_weak, m, 199, 40000))
        meta.append((m, "weak_planted", None, 40))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        counts = list(ex.map(_eval_batch, tasks))

    for (m, kind, cname, n_tot), cnt in zip(meta, counts):
        if kind in ("additive", "multiplicative"):
            results[m][kind][cname] = dict(rej=cnt, n=n_tot, rate=cnt / n_tot)
        else:
            results[m][kind] = dict(det=cnt, n=n_tot, rate=cnt / n_tot)

    # Pooled summaries & Gate G26-A
    summary = {}
    for m in modes:
        add_tot = sum(v["rej"] for v in results[m]["additive"].values())
        mul_tot = sum(v["rej"] for v in results[m]["multiplicative"].values())
        add_rate = add_tot / 600.0
        mul_rate = mul_tot / 600.0
        worst_cell = max(
            [v["rate"] for v in results[m]["additive"].values()]
            + [v["rate"] for v in results[m]["multiplicative"].values()]
        )
        strong_det = results[m]["strong_planted"]["det"]
        gate_pass = (
            (0.025 <= add_rate <= 0.075)
            and (0.025 <= mul_rate <= 0.075)
            and (worst_cell <= 0.095)
            and (strong_det >= 36)
        )
        summary[m] = dict(
            additive_pooled=dict(rej=add_tot, n=600, rate=add_rate),
            multiplicative_pooled=dict(rej=mul_tot, n=600, rate=mul_rate),
            worst_cell_rate=worst_cell,
            strong_planted=results[m]["strong_planted"],
            weak_planted=results[m]["weak_planted"],
            per_cell=dict(additive=results[m]["additive"], multiplicative=results[m]["multiplicative"]),
            gate_G26_A_passed=gate_pass,
        )

    out = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_sec=round(time.time() - t0, 2),
        modes=summary,
    )
    (OUT_DIR / "part_a_lrt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_part_a()
