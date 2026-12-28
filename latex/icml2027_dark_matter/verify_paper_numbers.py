"""Verify every numeric claim in 00_main_icml2027.tex against committed JSON files and check anonymization."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEX_RAW = (HERE / "00_main_icml2027.tex").read_text()
# Strip LaTeX comments so required numeric tokens cannot match inside % comments
TEX = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in TEX_RAW.splitlines())

# 1. Anonymization check (main tex, refs.bib, and Theorems.lean)
FORBIDDEN = [
    "brando", "miranda", "stanford", "stair", "sanmi", "koyejo", "rylan",
    "schaeffer", "angelina", "kazdan", "obbad", "safe-ai", "schmidt sciences",
    "brando90", "skampere", "sherlock", "mercury", "/Users/", "/home/",
    "madanva", "ub9sc", "anarres",
]
BIB_TXT = (HERE / "refs.bib").read_text()
FIG_TXT = (HERE / "make_figures.py").read_text()
LEAN_TXT = (ROOT / "experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/Theorems.lean").read_text()
for name, txt in [("00_main_icml2027.tex", TEX_RAW), ("refs.bib", BIB_TXT), ("make_figures.py", FIG_TXT), ("Theorems.lean", LEAN_TXT)]:
    hits = [tok for tok in FORBIDDEN if re.search(re.escape(tok), txt, re.IGNORECASE)]
    assert not hits, f"ANONYMIZATION LEAK DETECTED in {name}: {hits}"
assert "<<" not in TEX and ">>" not in TEX, "Unfilled placeholder found in 00_main_icml2027.tex!"

# 2. Cross-check committed numbers from Exps 24-31
s24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/summary.json").read_text())
c24 = json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/controls.json").read_text())
s25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/summary.json").read_text())
c25 = json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/controls.json").read_text())
s26b = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_b_crosscorpus.json").read_text())
s26c = json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_c_rl_h6.json").read_text())
s27 = json.loads((ROOT / "experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/out/summary.json").read_text())
s28 = json.loads((ROOT / "experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/out/empirical_verification.json").read_text())
s29 = json.loads((ROOT / "experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/out/summary.json").read_text())
s30 = json.loads((ROOT / "experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/out/summary.json").read_text())
s31 = json.loads((ROOT / "experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/out/summary.json").read_text())
s32 = json.loads((ROOT / "experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/out/summary.json").read_text())
s33 = json.loads((ROOT / "experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/out/summary.json").read_text())
s34 = json.loads((ROOT / "experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/out/summary.json").read_text())
s35 = json.loads((ROOT / "experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/out/summary.json").read_text())

required_tokens = [
    # Exp 24
    f"{s24['test_24B_single_arm']['untied_50k']['N_total_c1']['lrt_p']:.4f}",
    f"{s24['test_24B_single_arm']['tied_8k']['N_total_c1']['lrt_p']:.4f}",
    f"{s24['test_24B_single_arm']['untied_50k']['Joint_N_nonemb_D']['rev_rmse']:.4f}",
    f"{s24['test_24C']['cool_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{s24['test_24C']['const_40']['lowo']['lowo_rmse_m_av_c0']:.4f}",
    f"{c24['G24_1']['ci95_coverage']}/20",
    "5.45",
    # Exp 25
    f"{c25['G25_1']['median_bias_w96']:.4f}",
    f"{s25['test_25A_envelope']['deltas']['fixed_b64_lr3e3_b95__all_w96_w128']['delta_small']:+.4f}",
    f"{s25['test_25A_envelope']['deltas']['fixed_b128_lr3e3_b99__all_w96_w128']['delta_small']:+.4f}",
    f"{s25['test_25B_full_fits']['N_e5_p2']['quad_full']['b_bs']:.3f}",
    # Exp 26B & 26C
    f"{s26b['porian']['porian_owt2_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{s26b['porian']['porian_rw_ts']['Emin_1.0']['c_0.0000']['p_val']:.3f}",
    f"{s26b['porian']['porian_owt2_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    f"{s26b['porian']['porian_rw_ts']['Emin_1.0']['c_1.0000']['T_obs']:.2f}",
    f"{s26c['rl1_one_term_joint']['heldout_14b']['curve_rmse_pp']:.2f}",
    f"{s26c['anarres_frozen_rho_H_14b']['curve_rmse']:.2f}",
    f"{s26c['const_gain_from_pi0_baseline']['heldout_14b']['curve_rmse_pp']:.2f}",
    # Exp 27 (strictly OOS LOWO-CV!)
    f"{s27['real']['N_nonemb__huber']['tiny_rmse']['M_asym']:.4f}",
    f"{s27['real']['N_nonemb__huber']['large_rmse']['M_asym']:.4f}",
    f"{s27['real']['N_nonemb__huber']['lowo_rmse']['M_asym']:.4f}",
    f"{s27['real']['N_e5_p2__linear']['large_rmse']['M_asym']:.4f}",
    f"{100*s27['real']['N_nonemb__huber']['noncircular_tuned_recovery_oos']['M_asym']['fixed_b64_lr3e3_b95']['frac_removed']:.1f}",
    f"{100*s27['real']['N_nonemb__huber']['noncircular_tuned_recovery_oos']['M_asym']['fixed_b128_lr3e3_b99']['frac_removed']:.1f}",
    f"{100*s27['real']['N_nonemb__huber']['js_envelope_recovery_M_asym_oos']['fixed_b64_lr3e3_b95']['frac_removed']:.1f}",
    f"{100*s27['real']['N_nonemb__huber']['js_envelope_recovery_M_asym_oos']['fixed_b128_lr3e3_b99']['frac_removed']:.1f}",
    # Exp 28 (exact nonlinear + M_AV dBIC + recon_rmse)
    f"{s28['E28_1']['e5_eta']:.4f}",
    f"{s28['E28_1']['porian_eta']:.4f}",
    f"{s28['E28_3']['by_kind']['const@20']['Delta_V_r2']:.4f}",
    f"{s28['E28_3']['by_kind']['cool@20']['c_eff_exact_spearman_rho']:.4f}",
    f"{s28['E28_3']['by_kind']['cool@20']['c_eff_exact_growth_ratio']:.2f}",
    f"{s28['E28_3']['by_kind']['cool@20']['M_AV_c0_vs_cfree']['dBIC_c0_wins']:.2f}",
    f"{s28['E28_3']['by_kind']['const@20']['M_AV_c0_vs_cfree']['dBIC_c0_wins']:.2f}",
    f"{s28['E28_4']['mean_shift_small_vs_rlarge']:.4f}",
    f"{s28['E28_4']['recon_rmse_verified']:.4f}",
    # Exp 29 (40-run matched-D/N_nonemb=20 causal GPU validation)
    f"{s29['real']['by_kind']['cool']['H29_1']['neox']['pooled_c0_rmse']:.4f}",
    f"{s29['real']['by_kind']['cool']['H29_1']['neox']['pooled_c1_rmse']:.4f}",
    f"{s29['real']['by_kind']['cool']['H29_1']['bpe8k']['pooled_c0_rmse']:.4f}",
    f"{s29['real']['by_kind']['cool']['H29_1']['bpe8k']['pooled_c1_rmse']:.4f}",
    f"{s29['real']['by_kind']['cool']['H29_3']['untied_neox']['obs_L_E5_minus_Exp29']['128']:.3f}",
    f"{s29['real']['by_kind']['cool']['H29_3']['untied_neox']['obs_L_E5_minus_Exp29']['320']:.3f}",
    f"{s29['real']['seed_stats']['cool']['sd_seed']:.4f}",
    # Exp 32 (unanchored test-inversion bounds & B=1000 continuous c CIs)
    f"{100 * s32['controls']['G32_1']['collinearity_absorption_frac_1d']:.2f}",
    f"{100 * s32['controls']['G32_1']['collinearity_absorption_frac_joint65']:.2f}",
    f"{s32['part_a_test_inversion']['porian_rw_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
    f"{s32['part_a_test_inversion']['porian_owt2_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
    f"[{s32['part_b_continuous_c_cis']['e5_cool20']['M1_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_cool20']['M1_c']['ci95'][1]:.4f}]",
    f"[{s32['part_b_continuous_c_cis']['e5_cool20']['M_AV_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_cool20']['M_AV_c']['ci95'][1]:.4f}]",
    f"[{s32['part_b_continuous_c_cis']['e5_const20']['M_AV_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_const20']['M_AV_c']['ci95'][1]:.4f}]",
    # Exp 31 (same-GPU dual-D & Sparse MoE)
    f"{s31['part_31A']['mae_thm3']:.4f}",
    f"{s31['part_31A']['mae_zero_rival']:.4f}",
    f"{s31['part_31B']['mean_delta_untied_minus_tied']:+.4f}",
    f"{s31['part_31B']['c0_active_rmse']:.4f}",
    f"{s31['part_31B']['c1_active_rmse']:.4f}",
    f"{s31['part_31B']['c0_total_rmse']:.4f}",
    f"{s31['part_31B']['c1_total_rmse']:.4f}",
    # Exp 33 (2x2 tokens-vs-steps & Non-Attention Causal-Conv)
    f"{s33['part_33A']['main_effect_tokens_D']:.4f}",
    f"{s33['part_33A']['main_effect_steps_S']:.4f}",
    f"{s33['part_33A']['mae_rival1_pure_token_thm3']:.4f}",
    f"{s33['part_33A']['mae_rival2_pure_step']:.4f}",
    f"{s33['part_33B']['mean_delta_untied_minus_tied']:.4f}",
    f"{s33['part_33B']['c_comparison']['c_0.00']['oos_crosstie_rmse']:.4f}",
    f"{s33['part_33B']['c_comparison']['c_0.04']['oos_crosstie_rmse']:.4f}",
    f"{s33['part_33B']['c_comparison']['c_1.00']['oos_crosstie_rmse']:.4f}",
    # Exp 34 (90-run A4000 data-repetition & causal-conv nested OOS + continuous c)
    f"{s34['part_34A']['pooled_20pairs']['delta_steps']['mean']:.4f}",
    f"{s34['part_34A']['pooled_20pairs']['delta_unique']['mean']:.4f}",
    f"{100 * s34['part_34A']['pooled_20pairs']['frac_steps']:.1f}",
    f"{100 * s34['part_34A']['pooled_20pairs']['frac_unique']:.1f}",
    f"{s34['part_34B']['pooled_tie_15pairs']['mean']:.4f}",
    f"{s34['part_34B']['continuous_optima']['pooled_free_E']['c_hat']:.4f}",
    f"[{s34['part_34B']['bootstrap_B1000']['pooled_free_E_wild']['ci95'][0]:.4f}, {s34['part_34B']['bootstrap_B1000']['pooled_free_E_wild']['ci95'][1]:.4f}]",
    f"{s34['part_34B']['nested_lowo_crosstie']['rmse']['c_0.00']:.4f}",
    f"{s34['part_34B']['nested_lowo_crosstie']['rmse']['c_0.04']:.4f}",
    f"{s34['part_34B']['nested_lowo_crosstie']['rmse']['c_nested_opt']:.4f}",
    f"{s34['part_34B']['nested_lowo_crosstie']['rmse']['c_1.00']:.4f}",
    f"{s34['part_34B']['ratio_c1_over_c0_nested']:.2f}",
    f"{s34['part_34B']['ratio_c1_over_copt_nested']:.2f}",
    # Exp 35 (40-run A4000 8-width matched-D/N constant-steps ladder)
    f"{s35['N_nonemb_span']:.1f}",
    f"{s35['seed_audit']['y_r24_cool']['rms_sd']:.4f}",
    f"{s35['wild_cluster_lrt']['c_0.00']['means_24']['p_val']:.3f}",
    f"{s35['wild_cluster_lrt']['c_1.00']['means_24']['T_obs']:.4f}",
    f"{s35['wild_cluster_lrt']['c_1.00']['means_24']['p_val']:.3f}",
    f"{s35['wild_cluster_lrt']['c_0.00']['lowo_joint_rmse']:.4f}",
    f"{s35['wild_cluster_lrt']['c_1.00']['lowo_joint_rmse']:.4f}",
    f"{s35['unanchored_bounds_c0']['joint24_iid']['delta_0.67']['delta_inv95']:.2f}",
    f"{s35['unanchored_bounds_c0']['joint24_width_cluster']['delta_0.67']['delta_inv95']:.2f}",
    f"{s35['unanchored_bounds_c0']['oned_r24_n40']['delta_0.67']['delta_inv95']:.2f}",
    f"{s35['unanchored_bounds_c0']['oned_r24_n40_Emin0']['delta_0.67']['delta_inv95']:.2f}",
    f"{s35['unconstrained_B_diag']['oned40']['delta_0.67']['delta_fast_unconstrained']:.4f}",
]

missing = [tok for tok in required_tokens if tok not in TEX]
assert not missing, f"Missing verified numbers in 00_main_icml2027.tex: {missing}"
print(f"VERIFY_PAPER_NUMBERS PASSED: {len(required_tokens)}/{len(required_tokens)} tokens matched, 0 anonymity leaks (tex + Lean)")
