"""Verify every numeric claim in Exp 32 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "RESULTS.md").read_text()

g = s["controls"]["G32_1"]
pa = s["part_a_test_inversion"]
pb = s["part_b_continuous_c_cis"]
assert g["passed"] is True

tokens = [
    f"{100 * g['collinearity_absorption_frac_1d']:.2f}%",
    f"{100 * g['collinearity_absorption_frac_joint65']:.2f}%",
    f"{g['type1_at_margin_005_sd015']}/30",
    f"{g['type1_at_margin_005_sd0377']}/30",
    f"{g['coverage_at_008_sd015']}/30",
    f"{g['power_1d_025_sd005']}/30",
    f"{g['power_joint65_015_sd015']}/30",
    f"{pa['porian_rw_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
    f"{pa['porian_owt2_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
    f"{pa['chinchilla_clean_234']['delta_0.67']['delta_inv95']:.2f}",
    f"[{pb['e5_cool20']['M1_c']['ci95'][0]:.4f}, {pb['e5_cool20']['M1_c']['ci95'][1]:.4f}]",
    f"[{pb['e5_cool20']['M_AV_c']['ci95'][0]:.4f}, {pb['e5_cool20']['M_AV_c']['ci95'][1]:.4f}]",
    f"[{pb['e5_const20']['M1_c']['ci95'][0]:.4f}, {pb['e5_const20']['M1_c']['ci95'][1]:.4f}]",
    f"[{pb['e5_const20']['M_AV_c']['ci95'][0]:.4f}, {pb['e5_const20']['M_AV_c']['ci95'][1]:.4f}]",
    f"[{pb['exp29_cool']['M1_c']['ci95'][0]:.4f}, {pb['exp29_cool']['M1_c']['ci95'][1]:.4f}]",
    f"[{pb['exp29_cool']['M_AV_c']['ci95'][0]:.4f}, {pb['exp29_cool']['M_AV_c']['ci95'][1]:.4f}]",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 32 RESULTS.md: {missing}"
print(f"EXP 32 CHECK PASSED: {len(tokens)}/{len(tokens)} tokens verified")
