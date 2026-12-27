"""Verify every numeric claim in Exp 33 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "RESULTS.md").read_text()

pa = s["part_33A"]
pb = s["part_33B"]
assert s["n_total_runs"] == 16
assert len(s["devices"]) == 1

tokens = [
    f"{pa['cells']['d12_s1024']['mean']:.4f}",
    f"{pa['cells']['d36_s1024']['mean']:.4f}",
    f"{pa['cells']['d12_s3072']['mean']:.4f}",
    f"{pa['cells']['d36_s3072']['mean']:.4f}",
    f"{pa['main_effect_tokens_D']:.4f}",
    f"{pa['main_effect_steps_S']:.4f}",
    f"{100 * pa['frac_explained_by_tokens']:.1f}%",
    f"{100 * pa['frac_explained_by_steps']:.1f}%",
    f"{pa['mae_rival1_pure_token_thm3']:.4f}",
    f"{pa['mae_rival2_pure_step']:.4f}",
    f"{pa['mae_rival3_equal_split']:.4f}",
    f"{pb['mean_delta_untied_minus_tied']:.4f}",
    f"{pb['c_comparison']['c_0.00']['oos_crosstie_rmse']:.4f}",
    f"{pb['c_comparison']['c_0.04']['oos_crosstie_rmse']:.4f}",
    f"{pb['c_comparison']['c_1.00']['oos_crosstie_rmse']:.4f}",
    f"{pb['ratio_c1_over_c0_oos']:.2f}x",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 33 RESULTS.md: {missing}"
print(f"EXP 33 CHECK PASSED: {len(tokens)}/{len(tokens)} tokens verified")
