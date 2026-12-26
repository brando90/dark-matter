"""Verify every numeric claim in Exp 31 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "RESULTS.md").read_text()

pa = s["part_31A"]
pb = s["part_31B"]
assert s["n_total_runs"] == 12
assert pa["h31_a_pass"] is True
assert pb["h31_b_pass"] is True

tokens = [
    f"{pa['mae_thm3']:.4f}",
    f"{pa['mae_zero_rival']:.4f}",
    f"{pa['pairs'][0]['obs_shift_d60_minus_d20']:.4f}",
    f"{pa['pairs'][1]['obs_shift_d60_minus_d20']:.4f}",
    f"{pa['pairs'][2]['obs_shift_d60_minus_d20']:.4f}",
    f"{pb['mean_delta_untied_minus_tied']:+.4f}",
    f"{pb['c0_active_rmse']:.4f}",
    f"{pb['c1_active_rmse']:.4f}",
    f"{pb['ratio_c1_over_c0_active']:.2f}x",
    f"{pb['c0_total_rmse']:.4f}",
    f"{pb['c1_total_rmse']:.4f}",
    f"{pb['ratio_c1_over_c0_total']:.2f}x",
    f"{pb['fixed_E_c0_active_rmse']:.4f}",
    f"{pb['fixed_E_c1_active_rmse']:.4f}",
    f"{pb['oos_crosstie_c0_active_rmse']:.4f}",
    f"{pb['oos_crosstie_c1_active_rmse']:.4f}",
    f"{pb['oos_crosstie_ratio_active']:.2f}x",
    f"{pb['oos_crosstie_ratio_total']:.2f}x",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 31 RESULTS.md: {missing}"
print(f"EXP 31 CHECK PASSED: {len(tokens)}/{len(tokens)} tokens verified")
