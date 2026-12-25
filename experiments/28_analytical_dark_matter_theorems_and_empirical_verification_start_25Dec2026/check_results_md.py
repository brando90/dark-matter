"""Verify every key number in Experiment 28 RESULTS.md against empirical_verification.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "out" / "empirical_verification.json").read_text())
md = (HERE / "RESULTS.md").read_text()

checks = [
    ("E28_1 pass", d["E28_1"]["passed"] is True),
    ("E28_2 pass", d["E28_2"]["passed"] is True),
    ("E28_3 pass", d["E28_3"]["passed"] is True),
    ("E28_4 pass", d["E28_4"]["passed"] is True),
    ("e5_eta 0.6330", abs(d["E28_1"]["e5_eta"] - 0.6330) < 5e-4 and "0.6330" in md),
    ("porian_eta 0.6454", abs(d["E28_1"]["porian_eta"] - 0.6454) < 5e-4 and "0.6454" in md),
    ("porian owt2 rho=1.0", d["E28_2"]["porian"]["porian_owt2_ts"]["spearman_rho"] > 0.999 and "1.000" in md),
    ("Delta_V R2 0.9576", abs(d["E28_3"]["by_kind"]["cool@20"]["Delta_V_r2"] - 0.9576) < 5e-4 and "0.9576" in md),
    ("c_eff rho 0.9636", abs(d["E28_3"]["by_kind"]["cool@20"]["c_eff_spearman_rho"] - 0.9636) < 5e-4 and "0.9636" in md),
    ("shift -0.3773", abs(d["E28_4"]["mean_shift_small_vs_rlarge"] - (-0.3773)) < 5e-4 and "-0.3773" in md),
    ("obs 1d -0.0644", abs(d["E28_4"]["observed_E5_1d_c0_reverse_mean_resid"] - (-0.0644)) < 5e-4 and "-0.0644" in md),
    ("obs 2d +0.0090", abs(d["E28_4"]["observed_E5_2d_joint_reverse_mean_resid"] - 0.0090) < 5e-4 and "+0.0090" in md),
]

failed = [name for name, ok in checks if not ok]
assert not failed, f"Failed checks: {failed}"
print(f"EXP 28 CHECK_RESULTS_MD: {len(checks)}/{len(checks)} PASSED")
