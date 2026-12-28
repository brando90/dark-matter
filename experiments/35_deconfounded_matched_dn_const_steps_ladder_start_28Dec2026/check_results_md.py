"""Deterministic consistency check between Exp 35 out/summary.json and results.md."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "results.md").read_text()

tokens = [
    f"{s['N_nonemb_span']:.1f}",
    f"{s['control_G35_1']['t1_iid']}/30",
    f"{s['control_G35_1']['t1_1d40_real_sd']}/30",
    f"{s['control_G35_1']['synthetic_null_bound_sd005_iid']:.2f}",
    f"{s['control_G35_1']['synthetic_null_bound_sd005_cluster']:.2f}",
    f"{s['seed_audit']['y_r24_cool']['rms_sd']:.4f}",
    f"{s['wild_cluster_lrt']['c_0.00']['means_24']['p_val']:.3f}",
    f"{s['wild_cluster_lrt']['c_1.00']['means_24']['T_obs']:.4f}",
    f"{s['wild_cluster_lrt']['c_1.00']['means_24']['p_val']:.3f}",
    f"{s['wild_cluster_lrt']['c_0.00']['lowo_joint_rmse']:.4f}",
    f"{s['wild_cluster_lrt']['c_1.00']['lowo_joint_rmse']:.4f}",
    f"{s['unanchored_bounds_c0']['joint24_iid']['delta_0.67']['delta_inv95']:.2f}",
    f"{s['unanchored_bounds_c0']['joint24_width_cluster']['delta_0.67']['delta_inv95']:.2f}",
    f"{s['unanchored_bounds_c0']['oned_r24_n8']['delta_0.67']['delta_inv95']:.2f}",
    f"{s['unanchored_bounds_c0']['oned_r24_n40']['delta_0.67']['delta_inv95']:.2f}",
    f"{s['unanchored_bounds_c0']['oned_r24_n40_Emin0']['delta_0.67']['delta_inv95']:.2f}",
    f"{s['unconstrained_B_diag']['oned40']['delta_0.67']['delta_fast_unconstrained']:.4f}",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 35 results.md: {missing}"
print(f"EXP35 CHECK OK: {len(tokens)}/{len(tokens)} tokens verified")
