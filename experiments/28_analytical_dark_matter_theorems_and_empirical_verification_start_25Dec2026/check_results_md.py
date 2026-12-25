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
    ("Delta_V const R2 0.9684", abs(d["E28_3"]["by_kind"]["const@20"]["Delta_V_r2"] - 0.9684) < 5e-4 and "0.9684" in md),
    ("exact c_eff cool rho 0.9879", abs(d["E28_3"]["by_kind"]["cool@20"]["c_eff_exact_spearman_rho"] - 0.9879) < 5e-4 and "0.9879" in md),
    ("exact c_eff cool growth 4.90x", abs(d["E28_3"]["by_kind"]["cool@20"]["c_eff_exact_growth_ratio"] - 4.90) < 0.05 and "4.90x" in md),
    ("M_AV dBIC cool +3.01", abs(d["E28_3"]["by_kind"]["cool@20"]["M_AV_c0_vs_cfree"]["dBIC_c0_wins"] - 3.01) < 0.05 and "+3.01" in md),
    ("M_AV dBIC const +3.47", abs(d["E28_3"]["by_kind"]["const@20"]["M_AV_c0_vs_cfree"]["dBIC_c0_wins"] - 3.47) < 0.05 and "+3.47" in md),
    ("E28_4 recon_rmse 0.0169", abs(d["E28_4"]["recon_rmse_verified"] - 0.0169) < 5e-4 and "0.0169" in md),
    ("shift -0.3773", abs(d["E28_4"]["mean_shift_small_vs_rlarge"] - (-0.3773)) < 5e-4 and "-0.3773" in md),
]

failed = [name for name, ok in checks if not ok]
assert not failed, f"Failed checks: {failed}"
print(f"EXP 28 CHECK_RESULTS_MD: {len(checks)}/{len(checks)} PASSED")
