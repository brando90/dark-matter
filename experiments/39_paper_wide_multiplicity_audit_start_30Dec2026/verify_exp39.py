#!/usr/bin/env python3
"""Recompute Experiment 39 summary.json from pvalues.csv and check the frozen input blob."""
import csv
import json
import subprocess
import sys

from run_exp39 import FROZEN_COMMIT, OUT, REPO, TEX_PATH, by, holm

s = json.loads((OUT / "summary.json").read_text())
rows = list(csv.DictReader(open(OUT / "pvalues.csv")))
p = [float(r["value"]) for r in rows]
h, b = holm(p), by(p)
S = [i for i, v in enumerate(p) if v < 0.05]
checks = {
    "blob": s["tex_blob"] == subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", f"{FROZEN_COMMIT}:{TEX_PATH}"],
        capture_output=True, text=True, check=True).stdout.strip(),
    "M": s["primary"]["M"] == len(rows) == 40,
    "S": s["primary"]["S"] == len(S) == 18,
    "holm_survivors": s["primary"]["S_survive_holm"] == sum(h[i] for i in S) == 7,
    "by_survivors": s["primary"]["S_survive_by"] == sum(b[i] for i in S) == 8,
    "csv_flags": all((r["holm_reject"] == "True") == hh and (r["by_reject"] == "True") == bb
                     for r, hh, bb in zip(rows, h, b)),
    "no_dedup": (s["no_dedup_sensitivity"]["M"], s["no_dedup_sensitivity"]["S"],
                 s["no_dedup_sensitivity"]["S_survive_holm"]) == (47, 20, 8),
    "H39_1": s["H39_1"]["verdict"] == "NOT SUPPORTED",
    "H39_2": s["H39_2"]["verdict"] == "SUPPORTED" and s["H39_2"]["k_fail_holm"] == 11,
}
post = json.loads((OUT / "posthoc_sensitivity.json").read_text())
checks["posthoc"] = (post["M"], post["S"], post["S_survive_holm"], post["S_survive_by"]) == (41, 17, 7, 7)
for k, v in checks.items():
    print(("PASS" if v else "FAIL"), k)
print(f"{sum(checks.values())}/{len(checks)} checks passed")
sys.exit(0 if all(checks.values()) else 1)
