"""Verify headline numbers in Exp 26 results.md against committed JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
a = json.loads((HERE / "results" / "part_a_lrt.json").read_text())
b = json.loads((HERE / "results" / "part_b_crosscorpus.json").read_text())
c = json.loads((HERE / "results" / "part_c_rl_h6.json").read_text())
md = (HERE / "results.md").read_text()

checks = [
    f"{a['modes']['additive']['multiplicative_pooled']['rate']:.4f}",
    f"{a['modes']['log_param']['multiplicative_pooled']['rate']:.4f}",
    f"{a['modes']['log_param']['additive_pooled']['rate']:.4f}",
    f"{a['modes']['wild_normal']['multiplicative_pooled']['rate']:.4f}",
    f"{b['G26_B']['null_rejections']}/20",
    f"{b['G26_B']['planted_detections']}/20",
    f"{b['porian']['porian_owt2_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{b['porian']['porian_rw_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{b['porian']['porian_owt2_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    f"{b['porian']['porian_rw_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    f"{c['rl1_one_term_joint']['heldout_14b']['curve_rmse_pp']:.2f}",
    f"{c['anarres_frozen_rho_H_14b']['curve_rmse']:.2f}",
]
for tok in checks:
    assert tok in md, f"Missing token in Exp 26 results.md: {tok}"
print(f"EXP 26 CHECK_RESULTS_MD PASSED ({len(checks)}/{len(checks)} tokens matched)")
