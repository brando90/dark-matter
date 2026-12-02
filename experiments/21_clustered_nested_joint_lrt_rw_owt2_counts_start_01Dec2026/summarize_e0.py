"""Summarize folder 21's boundary controls (controls_e0.py, 12-01-2026): detections, Wilson intervals, gates E1 and E3.
Writes results/controls_e0_summary.{csv,json}. Usage: python3 -P summarize_e0.py"""
import json

import numpy as np
import pandas as pd

from common import RESULTS, wilson
from controls_e0 import CONTROLS, COUNT, GRIDS, OUT, SCHED

RULES = {"E1": ("<=", 10), "E3": (">=", 40)}


def main():
    rows, summ = [], {}
    for ds in GRIDS:
        t = pd.read_csv(OUT / f"{ds}_{SCHED}_{COUNT}.csv", keep_default_na=False)
        gates = {}
        for control, (c, rho, reps, role) in CONTROLS.items():
            s = t[t.control == control].drop_duplicates(["control", "rep"])
            n, k = len(s), int(s.detect.sum())
            lo, hi = wilson(k, n)
            row = dict(dataset=ds, control=control, role=role, planted=c, rho=rho, replicates_planned=reps, replicates=n,
                       detections=k, rate=k / n if n else np.nan, wilson_lo=lo, wilson_hi=hi, median_p=float(s.p.median()),
                       median_T=float(s["T"].median()), median_fast_at_w96=float(s.fast_at_w96.median()),
                       share_E_at_zero=float((s.m1_E == 0).mean()), median_m1_alpha=float(s.m1_alpha.median()),
                       truth_sigma=float(s.truth_sigma.iloc[0]), cpu_seconds=float(s.cpu_seconds.sum()))
            if role in RULES:
                op, thr = RULES[role]
                ok = n == reps and (k <= thr if op == "<=" else k >= thr)
                row.update(rule=f"detections {op} {thr} of {reps}", complete=n == reps, passed=bool(ok))
                gates[role] = dict(control=control, detections=k, replicates=n, rule=f"{op} {thr}", passed=bool(ok))
            rows.append(row)
        summ[ds] = dict(gates=gates, gated_in=bool(len(gates) == 2 and all(g["passed"] for g in gates.values())))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "controls_e0_summary.csv", index=False)
    json.dump(summ, open(RESULTS / "controls_e0_summary.json", "w"), indent=1)
    print(df[["dataset", "control", "replicates", "detections", "wilson_lo", "wilson_hi", "median_p", "share_E_at_zero",
              "median_m1_alpha", "passed"]].to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
