"""Verify every key number in Experiment 27 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "out" / "summary.json").read_text())
md = (HERE / "RESULTS.md").read_text()

checks = [
    ("G27_1 pass", d["controls"]["G27_1"]["passed"] is True),
    ("G27_2 pass", d["controls"]["G27_2"]["passed"] is True),
    ("n_sweep 566", d["n_sweep"] == 566 and "566" in md),
    ("zero overlap", d["overlap_count"] == 0 and "0/566" in md),
    ("N_nonemb huber tiny 0.1394", abs(d["real"]["N_nonemb__huber"]["tiny_rmse"]["M_asym"] - 0.1394) < 5e-4 and "0.1394" in md),
    ("N_nonemb huber large 0.1227", abs(d["real"]["N_nonemb__huber"]["large_rmse"]["M_asym"] - 0.1227) < 5e-4 and "0.1227" in md),
    ("N_nonemb huber lowo 0.1456", abs(d["real"]["N_nonemb__huber"]["lowo_rmse"]["M_asym"] - 0.1456) < 5e-4 and "0.1456" in md),
    ("N_e5_p2 linear large 0.0965", abs(d["real"]["N_e5_p2__linear"]["large_rmse"]["M_asym"] - 0.0965) < 5e-4 and "0.0965" in md),
    ("noncirc OOS b64 44.8%", abs(100 * d["real"]["N_nonemb__huber"]["noncircular_tuned_recovery_oos"]["M_asym"]["fixed_b64_lr3e3_b95"]["frac_removed"] - 44.8) < 0.2 and "44.8%" in md),
    ("noncirc OOS b128 55.4%", abs(100 * d["real"]["N_nonemb__huber"]["noncircular_tuned_recovery_oos"]["M_asym"]["fixed_b128_lr3e3_b99"]["frac_removed"] - 55.4) < 0.2 and "55.4%" in md),
    ("JS OOS b64 69.4%", abs(100 * d["real"]["N_nonemb__huber"]["js_envelope_recovery_M_asym_oos"]["fixed_b64_lr3e3_b95"]["frac_removed"] - 69.4) < 0.2 and "69.4%" in md),
    ("JS OOS b128 97.3%", abs(100 * d["real"]["N_nonemb__huber"]["js_envelope_recovery_M_asym_oos"]["fixed_b128_lr3e3_b99"]["frac_removed"] - 97.3) < 0.2 and "97.3%" in md),
]

failed = [name for name, ok in checks if not ok]
assert not failed, f"Failed checks: {failed}"
print(f"EXP 27 CHECK_RESULTS_MD: {len(checks)}/{len(checks)} PASSED")
