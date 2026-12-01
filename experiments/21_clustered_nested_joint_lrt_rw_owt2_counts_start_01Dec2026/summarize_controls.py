"""Summarize folder 21's controls (12-01-2026): detections, Wilson intervals and the fixed gate rules per grid.
Writes results/controls_summary.csv and results/controls_summary.json (read by real_data.py). Usage: python3 -P summarize_controls.py
A gate whose replicates are not all present is recorded as incomplete and counts as not passed."""
import json

import numpy as np
import pandas as pd

from common import COUNTS, DATASETS, RESULTS, SCHEDULES, wilson
from controls import CONTROLS, OUT, path

RULES = {"G1": ("null_indep", "<=", 10), "G2": ("null_corr05", "<=", 10), "G3": ("fast03_corr05", ">=", 80)}


def main():
    rows, summ = [], {}
    for ds in DATASETS:
        for sched in SCHEDULES:
            for count in COUNTS:
                p = path(ds, sched, count)
                t = pd.read_csv(p, keep_default_na=False) if p.exists() else pd.DataFrame(columns=["control", "rep"])
                gates = {}
                for control, (c, rho, reps, role) in CONTROLS.items():
                    s = t[t.control == control].drop_duplicates(["control", "rep"])
                    n, k = len(s), int(s.detect.sum()) if len(s) else 0
                    lo, hi = wilson(k, n)
                    row = dict(dataset=ds, schedule=sched, count=count, control=control, role=role, planted=c, rho=rho,
                               replicates_planned=reps, replicates=n, detections=k, rate=k / n if n else np.nan,
                               wilson_lo=lo, wilson_hi=hi,
                               median_p=float(s.p.median()) if n else np.nan,
                               median_T=float(s["T"].median()) if n else np.nan,
                               median_icc_hat=float(s.icc_hat.median()) if n else np.nan,
                               median_sigma_hat=float(s.sigma_hat.median()) if n else np.nan,
                               median_fast_at_w96=float(s.fast_at_w96.median()) if n else np.nan,
                               cpu_seconds=float(s.cpu_seconds.sum()) if n else 0.0)
                    if role in RULES:
                        _, op, thr = RULES[role]
                        complete = n == reps
                        ok = complete and (k <= thr if op == "<=" else k >= thr)
                        row.update(rule=f"detections {op} {thr} of {reps}", complete=complete, passed=ok)
                        gates[role] = dict(control=control, detections=k, replicates=n, rule=f"{op} {thr}",
                                           complete=complete, passed=bool(ok))
                    rows.append(row)
                summ.setdefault(ds, {}).setdefault(sched, {})[count] = dict(
                    gates=gates, gated_in=bool(all(g["passed"] for g in gates.values()) and len(gates) == 3))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "controls_summary.csv", index=False)
    json.dump(summ, open(RESULTS / "controls_summary.json", "w"), indent=1)
    cols = ["dataset", "schedule", "count", "control", "replicates", "detections", "wilson_lo", "wilson_hi", "median_p",
            "median_icc_hat", "passed"]
    print(df[cols].to_string(index=False))
    for ds in DATASETS:
        for sched in SCHEDULES:
            for count in COUNTS:
                print(ds, sched, count, "gated in:", summ[ds][sched][count]["gated_in"])


if __name__ == "__main__":
    main()
