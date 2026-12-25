"""Verify every headline number in Exp 24 results.md against results/controls.json and results/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ctrl = json.loads((HERE / "results" / "controls.json").read_text())
summ = json.loads((HERE / "results" / "summary.json").read_text())
md = (HERE / "results.md").read_text()

checks = [
    f"{ctrl['G24_1']['ci95_coverage']}/20",
    f"{ctrl['G24_2']['seed_0.006']['planted_detections']}/20",
    f"{ctrl['G24_2']['real_resid_0.0377']['planted_detections']}/20",
    f"{ctrl['G24_3']['m1_wins_on_m1']}/10",
    f"{summ['test_24A']['joint_cool_120_Dref']['c']:.4f}",
    f"{summ['test_24B_single_arm']['untied_50k']['N_total_c1']['lrt_p']:.4f}",
    f"{summ['test_24B_single_arm']['tied_8k']['N_total_c1']['lrt_p']:.4f}",
    f"{summ['test_24B_single_arm']['untied_50k']['Joint_N_nonemb_D']['rev_rmse']:.4f}",
    f"{summ['test_24C']['cool_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{summ['test_24C']['const_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{summ['test_24C']['bodyfree_const_40']['delta_v_spearman']:.4f}",
]
for tok in checks:
    assert tok in md, f"Missing verified token in results.md: {tok}"
print(f"EXP 24 CHECK_RESULTS_MD PASSED ({len(checks)}/{len(checks)} tokens matched)")
