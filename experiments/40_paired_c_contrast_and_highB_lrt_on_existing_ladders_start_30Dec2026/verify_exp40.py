#!/usr/bin/env python3
"""Recompute Experiment 40 from frozen inputs and compare with out/summary.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_exp40 import (  # noqa: E402
    ARMS,
    B_HIGH,
    HIGHB_SEEDS,
    PAPERWIDE,
    PAIR_SEEDS,
    PARITY_P,
    PARITY_T,
    PARITY_TOST,
    exact_tost,
    holm_adjusted,
    load_arm_ladder,
    load_c1_diffs,
    n_of,
    paired_contrast,
    run_lrt,
    tost_paired,
)

SUMMARY = HERE / "out" / "summary.json"


def close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    saved = json.loads(SUMMARY.read_text())
    n_ok = 0
    checks: list[tuple[str, bool]] = []

    ladders = {}
    for arm_name, vocab, tie in ARMS:
        ladders[arm_name] = load_arm_ladder(arm_name, vocab, tie)

    g40_1_pass = True
    for i, (arm_name, _, _) in enumerate(ARMS):
        nonemb, emb, y = ladders[arm_name]
        for j, c in enumerate((0.0, 1.0)):
            got = run_lrt(n_of(nonemb, emb, c), y, B=500, seed=20261225)
            row = saved["G40_1"]["rows"][2 * i + j]
            t_ok = close(got["T"], PARITY_T[(arm_name, c)], 1e-6) and close(got["T"], row["T"], 1e-12)
            p_ok = close(got["p"], PARITY_P[(arm_name, c)], 1e-12) and close(got["p"], row["p"], 1e-12)
            g40_1_pass = g40_1_pass and t_ok and p_ok
            checks.append((f"G40-1 {arm_name} c={c:.0f}", t_ok and p_ok))

    diffs = load_c1_diffs()
    tost = tost_paired(diffs)
    exact = exact_tost(diffs)
    g40_2_pass = close(tost["p_tost"], PARITY_TOST, 1e-9)
    checks.extend(
        [
            ("status COMPLETE", saved.get("status") == "COMPLETE"),
            ("G40-1 pass", saved["G40_1"]["pass"] is True and g40_1_pass),
            ("G40-2 pass", saved["G40_2"]["pass"] is True and g40_2_pass),
            ("TOST p matches", close(tost["p_tost"], saved["G40_2"]["tost_t"]["p_tost"], 1e-12)),
            ("exact TOST matches", close(exact["p_exact"], saved["exact_tost"]["p_exact"], 1e-15)),
            ("paperwide threshold", close(saved["paperwide_threshold"], PAPERWIDE, 1e-15)),
            ("12 diffs", len(saved["c1_diffs"]) == 12 and all(close(a, b, 1e-15) for a, b in zip(diffs.tolist(), saved["c1_diffs"]))),
        ]
    )

    highb = []
    for arm_name, _, _ in ARMS:
        nonemb, emb, y = ladders[arm_name]
        for c in (0.0, 1.0):
            got = run_lrt(n_of(nonemb, emb, c), y, B=B_HIGH, seed=HIGHB_SEEDS[(arm_name, c)])
            highb.append({"arm": arm_name, "c": c, **got})
    for got, row in zip(highb, saved["highB_lrt"]):
        ok = (
            got["arm"] == row["arm"]
            and close(got["c"], row["c"], 0.0)
            and close(got["T"], row["T"], 1e-12)
            and close(got["p"], row["p"], 1e-12)
            and int(got["k_exceed"]) == int(row["k_exceed"])
        )
        checks.append((f"highB {got['arm']} c={got['c']:.0f}", ok))

    paired = []
    for arm_name, _, _ in ARMS:
        nonemb, emb, y = ladders[arm_name]
        paired.append({"arm": arm_name, **paired_contrast(nonemb, emb, y, PAIR_SEEDS[arm_name])})
    for got, row in zip(paired, saved["paired"]):
        ok = (
            got["arm"] == row["arm"]
            and close(got["delta_T"], row["delta_T"], 1e-12)
            and close(got["p"], row["p"], 1e-12)
            and int(got["n_ge"]) == int(row["n_ge"])
        )
        checks.append((f"paired {got['arm']}", ok))

    paired_holm = holm_adjusted([paired[0]["p"], paired[1]["p"]])
    checks.append(
        (
            "paired Holm m=2",
            all(close(a, b, 1e-12) for a, b in zip(paired_holm, saved["paired_holm_m2"]["p_holm"])),
        )
    )

    c1_high = [r for r in highb if r["c"] == 1.0]
    c0_high = [r for r in highb if r["c"] == 0.0]
    family_p = [c1_high[0]["p"], c1_high[1]["p"], paired[0]["p"], paired[1]["p"], exact["p_exact"]]
    family_holm = holm_adjusted(family_p)
    checks.append(
        (
            "family m=5 Holm",
            len(saved["family_m5"]) == 5
            and all(close(family_holm[i], saved["family_m5"][i]["p_holm"], 1e-12) for i in range(5)),
        )
    )

    h40_1 = all(r["p"] < PAPERWIDE for r in c1_high) and all(not r["detect_005"] for r in c0_high)
    h40_2 = all(p < 0.05 for p in paired_holm)
    h40_3 = exact["p_exact"] < PAPERWIDE
    checks.extend(
        [
            ("H40-1", saved["H40_1"] == ("SUPPORTED" if h40_1 else "NOT SUPPORTED")),
            ("H40-2", saved["H40_2"] == ("SUPPORTED" if h40_2 else "NOT SUPPORTED")),
            ("H40-3", saved["H40_3"] == ("SUPPORTED" if h40_3 else "NOT SUPPORTED")),
        ]
    )

    for name, ok in checks:
        print(("PASS" if ok else "FAIL"), name)
        n_ok += int(ok)
    print(f"{n_ok}/{len(checks)} PASS")
    if n_ok != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
