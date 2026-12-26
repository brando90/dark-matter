"""Verify every key number in Experiment 29 RESULTS.md against out/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "out" / "summary.json").read_text())
md = (HERE / "RESULTS.md").read_text()

r = d["real"]
cool = r["by_kind"]["cool"]
const = r["by_kind"]["const"]

checks = [
    ("G29_3 pass", d["controls"]["G29_3"]["passed"] is True),
    ("n_runs 40", r["n_runs"] == 40 and "40/40" in md),
    ("D/N matched 20.00..20.04", 20.0 <= r["D_over_nonemb_min"] and r["D_over_nonemb_max"] <= 20.05),
    ("sd_seed cool 0.0634", abs(r["seed_stats"]["cool"]["sd_seed"] - 0.0634) < 5e-4 and "0.0634" in md),
    ("neox c0 rmse 0.0514", abs(cool["H29_1"]["neox"]["pooled_c0_rmse"] - 0.0514) < 5e-4 and "0.0514" in md),
    ("neox c1 rmse 0.3587", abs(cool["H29_1"]["neox"]["pooled_c1_rmse"] - 0.3587) < 5e-4 and "0.3587" in md),
    ("bpe8k c0 rmse 0.0728", abs(cool["H29_1"]["bpe8k"]["pooled_c0_rmse"] - 0.0728) < 5e-4 and "0.0728" in md),
    ("bpe8k c1 rmse 0.1845", abs(cool["H29_1"]["bpe8k"]["pooled_c1_rmse"] - 0.1845) < 5e-4 and "0.1845" in md),
    ("M1_c0 beats M1_c BIC cool", cool["H29_2"]["M1_c0"]["bic"] < cool["H29_2"]["M1_c"]["bic"] and "-98.04" in md),
    ("H29_3 untied_neox cool all_neg + rho=1", cool["H29_3"]["untied_neox"]["all_negative"] and cool["H29_3"]["untied_neox"]["spearman_obs_vs_thm3"] > 0.999),
    ("H29_3 untied_neox cool w128 -1.277", abs(cool["H29_3"]["untied_neox"]["obs_L_E5_minus_Exp29"]["128"] - (-1.2774)) < 1e-3 and "-1.277" in md),
    ("H29_3 untied_bpe8k const mae 0.108", abs(const["H29_3"]["untied_bpe8k"]["shift_mae_vs_thm3"] - 0.1080) < 1e-3 and "0.108" in md),
]

failed = [name for name, ok in checks if not ok]
assert not failed, f"Failed checks: {failed}"
print(f"EXP 29 CHECK_RESULTS_MD: {len(checks)}/{len(checks)} PASSED")
