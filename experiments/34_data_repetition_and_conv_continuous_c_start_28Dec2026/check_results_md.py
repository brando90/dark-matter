"""Deterministic consistency check between Exp 34 out/summary.json and results.md."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "out" / "summary.json").read_text())
txt = (HERE / "results.md").read_text()

a = s["part_34A"]
b = s["part_34B"]
tokens = [
    f"{a['pooled_20pairs']['delta_steps']['mean']:.4f}",
    f"{a['pooled_20pairs']['delta_unique']['mean']:.4f}",
    f"{100 * a['pooled_20pairs']['frac_steps']:.1f}%",
    f"[{100 * a['pooled_20pairs']['frac_steps_ci95'][0]:.1f}%, {100 * a['pooled_20pairs']['frac_steps_ci95'][1]:.1f}%]",
    f"{100 * a['pooled_20pairs']['frac_unique']:.1f}%",
    f"{a['max_cell_sd']:.4f}",
    f"{b['pooled_tie_15pairs']['mean']:.4f}",
    f"{b['continuous_optima']['pooled_free_E']['c_hat']:.4f}",
    f"[{b['bootstrap_B1000']['pooled_free_E_wild']['ci95'][0]:.4f}, {b['bootstrap_B1000']['pooled_free_E_wild']['ci95'][1]:.4f}]",
    f"{b['nested_lowo_crosstie']['rmse']['c_0.00']:.4f}",
    f"{b['nested_lowo_crosstie']['rmse']['c_0.04']:.4f}",
    f"{b['nested_lowo_crosstie']['rmse']['c_nested_opt']:.4f}",
    f"{b['nested_lowo_crosstie']['rmse']['c_1.00']:.4f}",
    f"{b['ratio_c1_over_c0_nested']:.2f}",
    f"{b['ratio_c1_over_copt_nested']:.2f}",
]
missing = [t for t in tokens if t not in txt]
assert not missing, f"Missing tokens in Exp 34 results.md: {missing}"
print(f"EXP34 CHECK OK: {len(tokens)}/{len(tokens)} tokens verified")
