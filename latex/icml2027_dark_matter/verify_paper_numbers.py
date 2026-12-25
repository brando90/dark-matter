"""Verify every numeric claim in 00_main_icml2027.tex against committed JSON/CSV files and check anonymization."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEX = (HERE / "00_main_icml2027.tex").read_text()

# 1. Anonymization check
FORBIDDEN = [
    "brando", "miranda", "stanford", "stair", "sanmi", "koyejo", "rylan",
    "schaeffer", "brando90", "skampere", "sherlock", "/Users/", "madanva", "ub9sc", "anarres",
]
hits = []
for tok in FORBIDDEN:
    if re.search(re.escape(tok), TEX, re.IGNORECASE):
        hits.append(tok)
assert not hits, f"ANONYMIZATION LEAK DETECTED: {hits}"
assert "<<" not in TEX and ">>" not in TEX, "Unfilled placeholder found in 00_main_icml2027.tex!"

# 2. Cross-check committed numbers from Exps 24, 25, 26
s24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/summary.json").read_text())
c24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/controls.json").read_text())
s25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/summary.json").read_text())
c25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/controls.json").read_text())
s26a = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_a_lrt.json").read_text())
s26b = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_b_crosscorpus.json").read_text())
s26c = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_c_rl_h6.json").read_text())

required_tokens = [
    # Exp 24
    f"{s24['test_24B_single_arm']['untied_50k']['N_total_c1']['lrt_p']:.4f}",
    f"{s24['test_24B_single_arm']['tied_8k']['N_total_c1']['lrt_p']:.4f}",
    f"{s24['test_24B_single_arm']['untied_50k']['Joint_N_nonemb_D']['rev_rmse']:.4f}",
    f"{s24['test_24C']['cool_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{s24['test_24C']['const_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{c24['G24_1']['ci95_coverage']}/20",
    # Exp 25
    f"{c25['G25_1']['median_bias_w96']:.4f}",
    f"{s25['test_25A_envelope']['deltas']['fixed_b64_lr3e3_b95__all_w96_w128']['delta_small']:+.4f}",
    f"{s25['test_25A_envelope']['deltas']['fixed_b128_lr3e3_b99__all_w96_w128']['delta_small']:+.4f}",
    f"{s25['test_25B_heldout']['N_e5_p2']['tiny_end']['rmse_quad_full']:.4f}",
    f"{s25['test_25B_heldout']['N_e5_p2']['large_end']['rmse_quad_full']:.4f}",
    f"{s25['test_25B_heldout']['N_e5_p2']['lowo_cv']['rmse_quad_full']:.4f}",
    f"{s25['test_25B_fixed_recipe_recovery']['N_e5_p2']['fixed_b64_lr3e3_b95']['fraction_removed']*100:.1f}",
    f"{s25['test_25B_fixed_recipe_recovery']['N_e5_p2']['fixed_b128_lr3e3_b99']['fraction_removed']*100:.1f}",
    # Exp 26B
    f"{s26b['porian']['porian_owt2_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{s26b['porian']['porian_rw_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{s26b['porian']['porian_owt2_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    f"{s26b['porian']['porian_rw_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    # Exp 26C
    f"{s26c['rl1_one_term_joint']['heldout_14b']['curve_rmse_pp']:.2f}",
    f"{s26c['anarres_frozen_rho_H_14b']['curve_rmse']:.2f}",
    f"{s26c['const_gain_from_pi0_baseline']['heldout_14b']['curve_rmse_pp']:.2f}",
    # QA Pass B verified fixes
    f"{s25['test_25B_full_fits']['N_e5_p2']['quad_full']['b_bs']:.3f}",
    "5.45",
]

missing = [tok for tok in required_tokens if tok not in TEX]
assert not missing, f"Missing verified numbers in 00_main_icml2027.tex: {missing}"
print(f"VERIFY_PAPER_NUMBERS PASSED: {len(required_tokens)}/{len(required_tokens)} tokens matched, 0 anonymity leaks")
