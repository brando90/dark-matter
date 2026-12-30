#!/usr/bin/env python3
"""Verify Experiment 39 by recomputing every output from the frozen manuscript blob.

Checks that out/summary.json equals a fresh recomputation field by field, that
out/pvalues.csv is consistent with independent Holm/BY decisions, that the
pinned headline numbers hold, and that the post-hoc file matches a fresh run.
"""
import csv
import json
import subprocess
import sys

from run_exp39 import ALPHA, OUT, REPO, by, compute, holm, holm_adjusted

checks = {}
saved = json.loads((OUT / "summary.json").read_text())
fresh, primary, thresholds = compute()
fresh = json.loads(json.dumps(fresh))  # tuples -> lists, as written to disk
checks["summary_equals_fresh_recompute"] = saved == fresh

rows = list(csv.DictReader(open(OUT / "pvalues.csv")))
p = [float(r["value"]) for r in rows]
h, b, adj = holm(p), by(p), holm_adjusted(p)
checks["csv_rows_equal_primary"] = len(rows) == len(primary) == saved["primary"]["M"]
checks["csv_flags_independent"] = all(
    (r["holm_reject"] == "True") == hh and (r["by_reject"] == "True") == bb
    and abs(float(r["paperwide_holm_adjusted"]) - a) < 1e-12
    for r, hh, bb, a in zip(rows, h, b, adj))
S = [i for i, v in enumerate(p) if v < ALPHA]
checks["pinned_primary"] = (len(rows), len(S), sum(h[i] for i in S), sum(b[i] for i in S)) == (40, 18, 7, 8)
checks["pinned_no_dedup"] = (saved["no_dedup_sensitivity"]["M"], saved["no_dedup_sensitivity"]["S"],
                             saved["no_dedup_sensitivity"]["S_survive_holm"],
                             saved["no_dedup_sensitivity"]["S_survive_by"]) == (47, 20, 8, 9)
checks["pinned_verdicts"] = (saved["H39_1"]["verdict"], saved["H39_2"]["verdict"],
                             saved["H39_2"]["k_fail_holm"]) == ("NOT SUPPORTED", "SUPPORTED", 11)
checks["no_thresholds"] = saved["n_threshold_occurrences"] == len(thresholds) == 0

post_saved = json.loads((OUT / "posthoc_sensitivity.json").read_text())
post_fresh = json.loads(subprocess.run([sys.executable, "posthoc_sensitivity.py"], cwd=OUT.parent,
                                       capture_output=True, text=True, check=True).stdout)
checks["posthoc_equals_fresh"] = post_saved == post_fresh
checks["pinned_posthoc"] = (post_saved["M"], post_saved["S"], post_saved["S_survive_holm"],
                            post_saved["S_survive_by"]) == (43, 19, 7, 7)
blob = subprocess.run(["git", "-C", str(REPO), "rev-parse", "22ee157:latex/icml2027_dark_matter/00_main_icml2027.tex"],
                      capture_output=True, text=True, check=True).stdout.strip()
checks["blob_pinned"] = saved["tex_blob"] == blob

for k, v in checks.items():
    print(("PASS" if v else "FAIL"), k)
print(f"{sum(checks.values())}/{len(checks)} checks passed")
sys.exit(0 if all(checks.values()) else 1)
