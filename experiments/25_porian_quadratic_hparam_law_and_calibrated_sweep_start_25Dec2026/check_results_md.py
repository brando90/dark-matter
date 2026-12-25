"""Verify every headline number in Exp 25 results.md against results/controls.json and results/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ctrl = json.loads((HERE / "results" / "controls.json").read_text())
summ = json.loads((HERE / "results" / "summary.json").read_text())
md = (HERE / "results.md").read_text()

checks = [
    f"{ctrl['G25_1']['coverage_out_of_40']['fixed_b64_lr3e3_b95__all_w96_w128']}/40",
    f"{ctrl['G25_1']['coverage_out_of_40']['fixed_b128_lr3e3_b99__all_w96_w128']}/40",
    f"{ctrl['G25_1']['median_bias_w96']:.4f}",
    f"{summ['test_25A_envelope']['deltas']['fixed_b64_lr3e3_b95__all_w96_w128']['delta_small']:+.4f}",
    f"{summ['test_25A_envelope']['deltas']['fixed_b128_lr3e3_b99__all_w96_w128']['delta_small']:+.4f}",
    f"{summ['test_25B_heldout']['N_e5_p2']['tiny_end']['rmse_quad_full']:.4f}",
    f"{summ['test_25B_heldout']['N_e5_p2']['large_end']['rmse_quad_full']:.4f}",
    f"{summ['test_25B_heldout']['N_e5_p2']['lowo_cv']['rmse_quad_full']:.4f}",
    f"{summ['test_25B_fixed_recipe_recovery']['N_e5_p2']['fixed_b64_lr3e3_b95']['fraction_removed']*100:.1f}%",
    f"{summ['test_25B_fixed_recipe_recovery']['N_e5_p2']['fixed_b128_lr3e3_b99']['fraction_removed']*100:.1f}%",
]
for tok in checks:
    assert tok in md, f"Missing verified token in results.md: {tok}"
print(f"EXP 25 CHECK_RESULTS_MD PASSED ({len(checks)}/{len(checks)} tokens matched)")
