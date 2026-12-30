#!/usr/bin/env python3
"""Experiment 40: paired c contrast, B=1999 LRT re-test, exact TOST.

Follows PREREG.md committed at 40ce364 before this script existed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP24 = REPO / "experiments" / "24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026"
EXP36 = REPO / "experiments" / "36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026"
OUT = HERE / "out"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(EXP24))

from lib24 import aggregate_cells, load_e5_evals  # noqa: E402
from py_src.two_term_lrt import bootstrap_lr_test, fit_one_and_two_term, lrt_stat  # noqa: E402

PREREG_COMMIT = "40ce364"
PAPERWIDE = 0.05 / 40.0
MARGIN = 0.030
B_HIGH = 1999
ARMS = (
    ("untied_50k", 50432, "untied"),
    ("tied_8k", 8192, "tied"),
)
PARITY_T = {
    ("untied_50k", 0.0): 0.0,
    ("untied_50k", 1.0): 5.776593779859312,
    ("tied_8k", 0.0): 0.0,
    ("tied_8k", 1.0): 7.079714130996601,
}
PARITY_P = {
    ("untied_50k", 0.0): 1.0,
    ("untied_50k", 1.0): 0.04590818363273453,
    ("tied_8k", 0.0): 1.0,
    ("tied_8k", 1.0): 0.00998003992015968,
}
PARITY_TOST = 0.006003842239283741
HIGHB_SEEDS = {
    ("untied_50k", 0.0): 202612300,
    ("untied_50k", 1.0): 202612301,
    ("tied_8k", 0.0): 202612310,
    ("tied_8k", 1.0): 202612311,
}
PAIR_SEEDS = {"untied_50k": 202612400, "tied_8k": 202612401}


def holm_adjusted(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def holm_reject(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    reject = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] < alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject


def load_arm_ladder(arm_name: str, vocab: int, tie: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = load_e5_evals()
    cells = aggregate_cells(rows, kinds=["cool@20"], vocabs=(vocab,), ties=(tie,))
    cells = sorted(cells, key=lambda c: c["width"])
    if len(cells) != 10:
        raise RuntimeError(f"{arm_name}: expected 10 cool@20 cells, got {len(cells)}")
    nonemb = np.array([c["nonemb"] for c in cells], dtype=float)
    emb = np.array([c["emb"] for c in cells], dtype=float)
    y = np.array([c["y"] for c in cells], dtype=float)
    return nonemb, emb, y


def n_of(nonemb: np.ndarray, emb: np.ndarray, c: float) -> np.ndarray:
    return nonemb + c * emb


def observed_T(N: np.ndarray, L: np.ndarray) -> float:
    one, two = fit_one_and_two_term(N, L)
    return float(lrt_stat(len(L), one.rss, two.rss))


def run_lrt(N: np.ndarray, L: np.ndarray, B: int, seed: int) -> dict[str, Any]:
    res = bootstrap_lr_test(N, L, B=B, rng=seed, early_stop=False)
    return {
        "T": float(res.T),
        "p": float(res.p_value),
        "k_exceed": int(res.k_exceed),
        "B": int(res.B),
        "detect_005": bool(res.detect),
        "sigma_hat": float(res.sigma_hat),
    }


def paired_contrast(
    nonemb: np.ndarray, emb: np.ndarray, y: np.ndarray, seed: int, B: int = B_HIGH
) -> dict[str, Any]:
    N0 = n_of(nonemb, emb, 0.0)
    N1 = n_of(nonemb, emb, 1.0)
    T0 = observed_T(N0, y)
    T1 = observed_T(N1, y)
    delta_obs = T1 - T0
    one0, _ = fit_one_and_two_term(N0, y)
    npts = len(y)
    sig = float(math.sqrt(one0.rss / (npts - 3)))
    mu = one0.E + one0.A * N0 ** (-one0.alpha)
    rng = np.random.default_rng(seed)
    n_ge = 0
    for _ in range(B):
        yb = mu + sig * rng.normal(size=npts)
        d_star = observed_T(N1, yb) - observed_T(N0, yb)
        if d_star >= delta_obs - 1e-12:
            n_ge += 1
    p = (1 + n_ge) / (B + 1)
    return {
        "T_c0": T0,
        "T_c1": T1,
        "delta_T": float(delta_obs),
        "sigma_hat_c0": sig,
        "n_ge": int(n_ge),
        "B": int(B),
        "p": float(p),
        "seed": int(seed),
    }


def load_c1_diffs() -> np.ndarray:
    diffs = []
    root = EXP36 / "raw" / "part_c1"
    for w in (64, 96, 128):
        for s in (0, 1, 2, 3):
            path = root / f"c1_w{w}_s{s}" / "result.json"
            rec = json.loads(path.read_text())
            y_c = float(rec["arms"]["C_fresh_shared"]["val_y_ref_nats"])
            y_b = float(rec["arms"]["B_rep_shared"]["val_y_ref_nats"])
            diffs.append(y_c - y_b)
    if len(diffs) != 12:
        raise RuntimeError(f"expected 12 C1 pairs, got {len(diffs)}")
    return np.asarray(diffs, dtype=float)


def tost_paired(diffs: np.ndarray, margin: float = MARGIN) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    t_lower = (mean - (-margin)) / max(se, 1e-15)
    t_upper = (margin - mean) / max(se, 1e-15)
    p_lower = float(1.0 - stats.t.cdf(t_lower, df=n - 1))
    p_upper = float(1.0 - stats.t.cdf(t_upper, df=n - 1))
    return {
        "mean": mean,
        "se": se,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": max(p_lower, p_upper),
        "n": n,
    }


def exact_signflip_onesided(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    n = len(v)
    obs = float(np.mean(v))
    n_assign = 1 << n
    n_ge = 0
    for mask in range(n_assign):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
        if float(np.mean(signs * v)) >= obs:
            n_ge += 1
    return n_ge / n_assign


def exact_tost(diffs: np.ndarray, margin: float = MARGIN) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    p_lower = exact_signflip_onesided(d + margin)
    p_upper = exact_signflip_onesided(margin - d)
    return {
        "p_lower": float(p_lower),
        "p_upper": float(p_upper),
        "p_exact": float(max(p_lower, p_upper)),
        "n_assign": int(1 << len(d)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ladders = {}
    for arm_name, vocab, tie in ARMS:
        ladders[arm_name] = load_arm_ladder(arm_name, vocab, tie)

    # G40-1
    g40_1_rows = []
    g40_1_pass = True
    for arm_name, _, _ in ARMS:
        nonemb, emb, y = ladders[arm_name]
        for c in (0.0, 1.0):
            got = run_lrt(n_of(nonemb, emb, c), y, B=500, seed=20261225)
            t_ok = abs(got["T"] - PARITY_T[(arm_name, c)]) <= 1e-6
            p_ok = abs(got["p"] - PARITY_P[(arm_name, c)]) <= 1e-12
            row = {"arm": arm_name, "c": c, **got, "t_ok": t_ok, "p_ok": p_ok}
            g40_1_rows.append(row)
            g40_1_pass = g40_1_pass and t_ok and p_ok

    diffs = load_c1_diffs()
    tost_t = tost_paired(diffs)
    g40_2_pass = abs(tost_t["p_tost"] - PARITY_TOST) <= 1e-9

    summary: dict[str, Any] = {
        "prereg_commit": PREREG_COMMIT,
        "paperwide_threshold": PAPERWIDE,
        "G40_1": {"pass": g40_1_pass, "rows": g40_1_rows},
        "G40_2": {"pass": g40_2_pass, "tost_t": tost_t, "target": PARITY_TOST},
    }
    if not (g40_1_pass and g40_2_pass):
        summary["status"] = "UNRESOLVED"
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        raise SystemExit("control gate failed; see out/summary.json")

    highb = []
    for arm_name, _, _ in ARMS:
        nonemb, emb, y = ladders[arm_name]
        for c in (0.0, 1.0):
            got = run_lrt(n_of(nonemb, emb, c), y, B=B_HIGH, seed=HIGHB_SEEDS[(arm_name, c)])
            highb.append({"arm": arm_name, "c": c, **got, "clears_paperwide": got["p"] < PAPERWIDE})

    paired = []
    for arm_name, _, _ in ARMS:
        nonemb, emb, y = ladders[arm_name]
        paired.append({"arm": arm_name, **paired_contrast(nonemb, emb, y, PAIR_SEEDS[arm_name])})

    exact = exact_tost(diffs)
    c1_high = [r for r in highb if r["c"] == 1.0]
    c0_high = [r for r in highb if r["c"] == 0.0]
    family_p = [c1_high[0]["p"], c1_high[1]["p"], paired[0]["p"], paired[1]["p"], exact["p_exact"]]
    family_names = [
        "H40-1 untied_50k c=1 B=1999",
        "H40-1 tied_8k c=1 B=1999",
        "H40-2 untied_50k paired",
        "H40-2 tied_8k paired",
        "H40-3 exact TOST",
    ]
    family_holm = holm_adjusted(family_p)
    family_reject = holm_reject(family_p)
    paired_holm = holm_adjusted([paired[0]["p"], paired[1]["p"]])
    paired_reject = holm_reject([paired[0]["p"], paired[1]["p"]])

    h40_1 = (
        all(r["p"] < PAPERWIDE for r in c1_high)
        and all(not r["detect_005"] for r in c0_high)
    )
    h40_2 = all(p < 0.05 for p in paired_holm)
    h40_3 = exact["p_exact"] < PAPERWIDE

    summary.update(
        {
            "status": "COMPLETE",
            "highB_lrt": highb,
            "paired": paired,
            "paired_holm_m2": {
                "p_holm": paired_holm,
                "reject": paired_reject,
            },
            "exact_tost": exact,
            "c1_diffs": diffs.tolist(),
            "family_m5": [
                {
                    "name": family_names[i],
                    "p": family_p[i],
                    "p_holm": family_holm[i],
                    "reject_005": family_reject[i],
                    "clears_paperwide": family_p[i] < PAPERWIDE,
                }
                for i in range(5)
            ],
            "H40_1": "SUPPORTED" if h40_1 else "NOT SUPPORTED",
            "H40_2": "SUPPORTED" if h40_2 else "NOT SUPPORTED",
            "H40_3": "SUPPORTED" if h40_3 else "NOT SUPPORTED",
        }
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("status", "H40_1", "H40_2", "H40_3")}, indent=2))


if __name__ == "__main__":
    main()
