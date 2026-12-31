"""Check selected numeric claims in 00_main_icml2027.tex against committed JSON files, enforce row-bound context, and check anonymization."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def strip_comments(tex_raw: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex_raw.splitlines())


def verify_tex_content(tex_raw: str, s_all: dict) -> int:
    tex = strip_comments(tex_raw)

    s24, c24 = s_all["s24"], s_all["c24"]
    s25, c25 = s_all["s25"], s_all["c25"]
    s26b, s26c = s_all["s26b"], s_all["s26c"]
    s27, s28, s29 = s_all["s27"], s_all["s28"], s_all["s29"]
    s31, s32, s33 = s_all["s31"], s_all["s32"], s_all["s33"]
    s34, s35, s36 = s_all["s34"], s_all["s35"], s_all["s36"]
    s37, s38 = s_all["s37"], s_all["s38"]
    s39, p39 = s_all["s39"], s_all["p39"]
    s40, s41 = s_all["s40"], s_all["s41"]
    a, b, f = s41["counting"], s41["freshness"], s41["forecast"]
    assert s41["starts"] == 40 and s41["endpoints"] == 56
    assert a["control"]["p"] < .05 and a["contrast"]["p"] >= .00125
    assert b["p"] < .00125 and max(map(abs, b["width_means"])) < .03
    assert s41["decision"]["H41a"] == "not supported" and s41["decision"]["H41b"] == "supported"
    assert not s41["decision"]["joint"] and len(b["differences"]) == 4 and b["n"] == 16
    assert all(v < 0 for row in b["differences"] for v in row)
    assert sum(v < -.03 for row in b["differences"] for v in row) == 2
    assert all(0 < x < y for x, y in zip(f["body"]["error"], f["full"]["error"], strict=True))

    # Section-level structural checks
    assert r"\section*{Impact Statement}" in tex, "Missing Impact Statement!"
    assert r"\section*{Disclosure of AI Assistance}" in tex, "Missing mandatory ICML 2027 Disclosure of AI Assistance!"
    assert (
        tex.index(r"\section*{Impact Statement}")
        < tex.index(r"\section*{Disclosure of AI Assistance}")
        < tex.index(r"\bibliography{refs}")
    ), "Section ordering violation before References!"
    assert "<<" not in tex and ">>" not in tex, "Unfilled placeholder found in 00_main_icml2027.tex!"

    e37_passed = sum(1 for c in s37["cases"].values() if c.get("numerical_gate_pass") is True)
    e37_total = len(s37["cases"])
    assert e37_passed == 3 and e37_total == 3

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
        # Exp 27 (strictly OOS LOWO-CV)
        f"{s27['real']['N_nonemb__huber']['tiny_rmse']['M_asym']:.4f}",
        f"{s27['real']['N_nonemb__huber']['large_rmse']['M_asym']:.4f}",
        f"{s27['real']['N_nonemb__huber']['lowo_rmse']['M_asym']:.4f}",
        f"{s27['real']['N_e5_p2__linear']['large_rmse']['M_asym']:.4f}",
        f"{100*s27['real']['N_nonemb__huber']['noncircular_tuned_recovery_oos']['M_asym']['fixed_b64_lr3e3_b95']['frac_removed']:.1f}",
        f"{100*s27['real']['N_nonemb__huber']['noncircular_tuned_recovery_oos']['M_asym']['fixed_b128_lr3e3_b99']['frac_removed']:.1f}",
        f"{100*s27['real']['N_nonemb__huber']['js_envelope_recovery_M_asym_oos']['fixed_b64_lr3e3_b95']['frac_removed']:.1f}",
        f"{100*s27['real']['N_nonemb__huber']['js_envelope_recovery_M_asym_oos']['fixed_b128_lr3e3_b99']['frac_removed']:.1f}",
        # Exp 28
        f"{s28['E28_1']['e5_eta']:.4f}",
        f"{s28['E28_1']['porian_eta']:.4f}",
        f"{s28['E28_3']['by_kind']['const@20']['Delta_V_r2']:.4f}",
        f"{s28['E28_3']['by_kind']['cool@20']['c_eff_exact_spearman_rho']:.4f}",
        f"{s28['E28_3']['by_kind']['cool@20']['c_eff_exact_growth_ratio']:.2f}",
        f"{s28['E28_3']['by_kind']['cool@20']['M_AV_c0_vs_cfree']['dBIC_c0_wins']:.2f}",
        f"{s28['E28_3']['by_kind']['const@20']['M_AV_c0_vs_cfree']['dBIC_c0_wins']:.2f}",
        f"{s28['E28_4']['mean_shift_small_vs_rlarge']:.4f}",
        f"{s28['E28_4']['recon_rmse_verified']:.4f}",
        # Exp 29
        f"{s29['real']['by_kind']['cool']['H29_1']['neox']['pooled_c0_rmse']:.4f}",
        f"{s29['real']['by_kind']['cool']['H29_1']['neox']['pooled_c1_rmse']:.4f}",
        f"{s29['real']['by_kind']['cool']['H29_1']['bpe8k']['pooled_c0_rmse']:.4f}",
        f"{s29['real']['by_kind']['cool']['H29_1']['bpe8k']['pooled_c1_rmse']:.4f}",
        f"{s29['real']['by_kind']['cool']['H29_3']['untied_neox']['obs_L_E5_minus_Exp29']['128']:.3f}",
        f"{s29['real']['by_kind']['cool']['H29_3']['untied_neox']['obs_L_E5_minus_Exp29']['320']:.3f}",
        f"{s29['real']['seed_stats']['cool']['sd_seed']:.4f}",
        # Exp 32
        f"{100 * s32['controls']['G32_1']['collinearity_absorption_frac_1d']:.2f}",
        f"{100 * s32['controls']['G32_1']['collinearity_absorption_frac_joint65']:.2f}",
        f"{s32['part_a_test_inversion']['porian_rw_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
        f"{s32['part_a_test_inversion']['porian_owt2_ts_c0']['delta_0.67']['delta_inv95']:.2f}",
        f"[{s32['part_b_continuous_c_cis']['e5_cool20']['M1_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_cool20']['M1_c']['ci95'][1]:.4f}]",
        f"[{s32['part_b_continuous_c_cis']['e5_cool20']['M_AV_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_cool20']['M_AV_c']['ci95'][1]:.4f}]",
        f"[{s32['part_b_continuous_c_cis']['e5_const20']['M_AV_c']['ci95'][0]:.4f}, {s32['part_b_continuous_c_cis']['e5_const20']['M_AV_c']['ci95'][1]:.4f}]",
        # Exp 31
        f"{s31['part_31A']['mae_thm3']:.4f}",
        f"{s31['part_31A']['mae_zero_rival']:.4f}",
        f"{s31['part_31B']['mean_delta_untied_minus_tied']:+.4f}",
        f"{s31['part_31B']['c0_active_rmse']:.4f}",
        f"{s31['part_31B']['c1_active_rmse']:.4f}",
        f"{s31['part_31B']['c0_total_rmse']:.4f}",
        f"{s31['part_31B']['c1_total_rmse']:.4f}",
        # Exp 33
        f"{s33['part_33A']['main_effect_tokens_D']:.4f}",
        f"{s33['part_33A']['main_effect_steps_S']:.4f}",
        f"{s33['part_33A']['mae_rival1_pure_token_thm3']:.4f}",
        f"{s33['part_33A']['mae_rival2_pure_step']:.4f}",
        f"{s33['part_33B']['mean_delta_untied_minus_tied']:.4f}",
        f"{s33['part_33B']['c_comparison']['c_0.00']['oos_crosstie_rmse']:.4f}",
        f"{s33['part_33B']['c_comparison']['c_0.04']['oos_crosstie_rmse']:.4f}",
        f"{s33['part_33B']['c_comparison']['c_1.00']['oos_crosstie_rmse']:.4f}",
        # Exp 34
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
        # Exp 35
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
        # Exp 36
        f"{s36['pillar_36A']['dgp35_mean_within_seed_cross_budget_corr']:.3f}",
        f"{100 * s36['pillar_36A']['dgp35']['null_lrt_cl_rej']['rate']:.1f}",
        f"{100 * s36['pillar_36A']['dgp35']['null_lrt_iid_rej']['rate']:.1f}",
        f"{100 * s36['pillar_36A']['dgp_porian_rw_hetero_ar1_rho07']['null_lrt_cl_rej']['rate']:.1f}",
        f"{100 * s36['pillar_36A']['dgp_porian_rw_hetero_ar1_rho07']['null_lrt_iid_rej']['rate']:.1f}",
        f"{100 * s36['pillar_36A']['dgp35']['inv_cl_rej_020']['coverage_95']:.1f}",
        f"{100 * s36['pillar_36A']['dgp35']['inv_cl_rej_005']['coverage_95']:.1f}",
        f"{s36['pillar_36B']['openlm_3corpora_1p4B']['pooled_3corpora_splitA_le154M_to_411M_1p4B']['rmse_1term_c0']:.4f}",
        f"{s36['pillar_36B']['openlm_3corpora_1p4B']['pooled_3corpora_splitA_le154M_to_411M_1p4B']['rmse_1term_c1_exact']:.4f}",
        f"{s36['pillar_36B']['openlm_3corpora_1p4B']['pooled_3corpora_splitB_le411M_to_1p4B']['rmse_1term_c0']:.4f}",
        f"{s36['pillar_36B']['openlm_3corpora_1p4B']['pooled_3corpora_splitB_le411M_to_1p4B']['rmse_1term_c1_exact']:.4f}",
        f"{s36['pillar_36B']['striped_hyena_1p9B']['wild_cluster_lrt_Emin1']['p_tol']:.3f}",
        f"{s36['pillar_36B']['striped_hyena_1p9B']['prospective_le066B_to_076B_190B']['rmse_1term']:.4f}",
        f"{s36['pillar_36B']['striped_hyena_1p9B']['prospective_le066B_to_076B_190B']['rmse_2term']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_1term_c0']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_1term_c1']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_2term_c1']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['registered_H36B3_porian_disjoint_tuned_w640_832_huber']['rmse_M_asym_c0_at_hparams']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['registered_H36B3_porian_disjoint_tuned_w640_832_huber']['rmse_M_base_c0_huber']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_sweep_w_le_480_to_unseen_large']['disjoint_tuned_large_rmse_M_asym_at_hparams']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_sweep_w_le_480_to_unseen_large']['disjoint_tuned_large_rmse_M_asym_opt_envelope']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_sweep_w_le_480_to_unseen_large']['disjoint_tuned_large_rmse_uncalibrated_M_base_c0']:.4f}",
        f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_sweep_w_le_480_to_unseen_large']['disjoint_tuned_large_rmse_uncalibrated_M_base_c1']:.4f}",
        f"{s36['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['delta_steps_shared']['mean']:.4f}",
        f"{s36['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['delta_unique_shared']['mean']:.4f}",
        f"{100 * s36['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['share_steps']:.1f}",
        f"{s36['pillar_36C']['substudy_36C1_shared_ckpt_data_rep']['pooled_12pairs']['tost_unique_margin_0030']['p_tost']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['N0_span_causal_conv']:.1f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_untying_did_21pairs']['mean']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_untying_did_7widths']['p_ttest_two_sided']:.3f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['prospective_pooled_24test']['p_signflip_12paired_blocks']:.3f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_continuous_c']['free_E_ge_1']['c_hat_conv']:.4f}",
        f"[{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_continuous_c']['free_E_ge_1']['exact_128state_paired_width_cluster_G7']['delta_c_ci95'][0]:.4f}, {s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['paired_continuous_c']['free_E_ge_1']['exact_128state_paired_width_cluster_G7']['delta_c_ci95'][1]:.4f}]",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['nested_lowo_crosstie']['dense']['rmse']['c_0.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['nested_lowo_crosstie']['dense']['rmse']['c_1.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['nested_lowo_crosstie']['causal_conv']['rmse']['c_0.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['nested_lowo_crosstie']['causal_conv']['rmse']['c_1.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['prospective_unseen_d7_d8']['dense']['crosstie_prospective_rmse_fixedE']['c_0.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['prospective_unseen_d7_d8']['dense']['crosstie_prospective_rmse_fixedE']['c_1.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['prospective_unseen_d7_d8']['causal_conv']['crosstie_prospective_rmse_fixedE']['c_0.00']:.4f}",
        f"{s36['pillar_36C']['substudy_36C2_matched_7w_arch_and_extrapolation']['prospective_unseen_d7_d8']['causal_conv']['crosstie_prospective_rmse_fixedE']['c_1.00']:.4f}",
        # Exp 37 (derived from actual pass count, not len(cases))
        f"{s37['n_evaluations']}",
        f"{s37['cases']['porian_rw']['n_margins']}",
        f"{e37_passed}/{e37_total}",
        # Exp 39 (paper-wide multiplicity audit)
        f"the {s39['primary']['M']} distinct main-text $p$-value entries that match a fixed syntax",
        f"{s39['primary']['S_survive_holm']} of the {s39['primary']['S']} entries below 0.05",
        f"{s39['primary']['S_survive_by']}/{s39['primary']['S']} under Benjamini",
        f"${s39['primary']['S_survive_holm']}/{s39['primary']['S']}$ below $0.05$ survive paper-wide Holm ($"
        f"{s39['primary']['S_survive_by']}/{s39['primary']['S']}$",
        # Exp 38
        f"{100 * s38['h38_1_leverage_shrinkage']['pooled_frac_free_lt_res0']:.1f}",
        f"{100 * s38['h38_3_paired_mcnemar_400']['arm0_false_rej_rate']:.2f}",
        f"{100 * s38['h38_3_paired_mcnemar_400']['arm3_false_rej_rate']:.2f}",
        f"{100 * s38['coverage_cells']['dgp_porian_d0_0.05']['arm3']['pointwise_acceptance_95']:.1f}",
        f"{100 * s38['h38_2_calibration_gate']['power_d0_015_rate']:.1f}",
        f"{100 * s38['power_cells']['dgp_porian_null_vs_d0_0.10']['arm3']['rate']:.1f}",
        f"{s38['real_surfaces_restricted_webb_wc']['porian_rw_ts_c0']['binary_bound_cal']:.2f}",
        f"{s38['real_surfaces_restricted_webb_wc']['porian_owt2_ts_c0']['binary_bound_cal']:.2f}",
        # Exp 40
        f"{[r for r in s40['highB_lrt'] if r['arm']=='untied_50k' and r['c']==1.0][0]['p']:.3f}",
        f"{[r for r in s40['highB_lrt'] if r['arm']=='tied_8k' and r['c']==1.0][0]['p']:.3f}",
        f"{s40['paired'][0]['p']:.4f}",
        f"{s40['paired'][1]['p']:.4f}",
        f"{s40['exact_tost']['p_exact']:.5f}",
    ]

    # Bind the quantities to the surrounding claim, including count order and signs.
    claims = [
        f"{420+s41['endpoints']} controlled training endpoints from {396+s41['starts']} distinct runs",
        f"from {f['body']['rmse']:.5f} to {f['full']['rmse']:.5f} nats",
        f"body-only null failed its control ($p={a['control']['p']:.3f}$)",
        f"$T_0={a['T0']:.4f}$ and $T_1={a['T1']:.4f}$",
        f"$T_1-T_0={a['delta']:.4f}$, {a['contrast']['exceedances']} draws",
        f"{a['control']['exceedances']} exceedances, $p={a['control']['p']:.5f}$",
        f"averaged ${b['mean']:.5f}$ nats",
        f"Mean gains rose from {-b['width_means'][0]:.4f} to {-b['width_means'][-1]:.4f} nats",
        f"still missed by {f['body']['error'][-1]:.4f} nats at the largest width",
        f"$[{b['ci95'][0]:.5f},{b['ci95'][1]:.5f}]$",
        f"one-sided tails ${b['lower']['exceedances']}/65{{,}}536$ and ${b['upper']['exceedances']}/65{{,}}536$",
        f"values were ${s41['decision']['holm'][0]:.5f}$ and ${s41['decision']['holm'][1]:.8f}$",
        f"raw cutoff $0.00125$ ($p={b['p']:.8f}$)",
        f"At {s41['ladder'][6]['body']/1e6:.1f}--{s41['ladder'][-1]['body']/1e6:.1f} million body parameters",
    ]
    for i, row in enumerate(s41["ladder"][-4:]):
        claims.append(f"{row['body']/1e6:.1f} & {row['fresh_mean']:.5f} & "
                      f"{f['body']['pred'][i]:.5f} & {f['full']['pred'][i]:.5f}")
    claims.append(f"$[{a['contrast']['mc_ci95'][0]:.5f},{a['contrast']['mc_ci95'][1]:.5f}]$")
    for claim in claims:
        assert claim in tex, f"Experiment 41 contextual mismatch: {claim}"

    missing = [tok for tok in required_tokens if tok not in tex]
    assert not missing, f"Missing verified numbers in 00_main_icml2027.tex: {missing}"

    # Row- and denominator-bound regex checks (prevent column swaps or denominator corruption)
    hyena_1 = f"{s36['pillar_36B']['striped_hyena_1p9B']['prospective_le066B_to_076B_190B']['rmse_1term']:.4f}"
    hyena_2 = f"{s36['pillar_36B']['striped_hyena_1p9B']['prospective_le066B_to_076B_190B']['rmse_2term']:.4f}"
    por_c0 = f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_1term_c0']:.4f}"
    por_c1 = f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_1term_c1']:.4f}"
    por_2t = f"{s36['pillar_36B']['e5_and_porian_prospective']['porian_ts_2d_w_le_384_to_w_gt_384']['pooled_rmse_2term_c1']:.4f}"

    contextual_patterns = [
        # Table 1 StripedHyena row: 1-term (0.1239) MUST appear before 2-term (0.1226)
        rf"StripedHyena[^\n]*&\s*\${re.escape(hyena_1)}\$\s*&\s*\${re.escape(hyena_2)}\$",
        # Prose StripedHyena order: 0.1239 (1-term...) vs. 0.1226 (2-term...)
        rf"\${re.escape(hyena_1)}\$\s*\(1-term[^\)]*\)\s*vs\.\\\s*\${re.escape(hyena_2)}\$\s*\(2-term",
        # Table 1 Porian 2D TS row: 18 trajectories, 1-term c=0 / c=1, and 2-term c=1 0.0520
        rf"Porian 2D TS[^\n]*18[^\n]*&\s*\${re.escape(por_c0)}\$\s*/\s*\${re.escape(por_c1)}\$\s*&\s*\${re.escape(por_2t)}\$",
        # Exp 38 exact numerator/denominator bindings
        r"177/220\s*=\s*80\.5\\%",
        r"43/400\s*=\s*10\.75\\%",
        r"25/400\s*=\s*6\.25\\%",
        r"192/200\s*=\s*96\.0\\%",
        r"144/200\s*=\s*72\.0\\%",
    ]
    assert s39["H39_1"]["verdict"] == "NOT SUPPORTED" and s39["H39_2"]["verdict"] == "SUPPORTED"
    assert p39["repeated_step_raw_0p000488_survives_holm"] is True
    contextual_patterns.append(r"\\texttt\{H39-1\} not supported")
    assert s40["H40_1"] == "NOT SUPPORTED" and s40["H40_2"] == "SUPPORTED" and s40["H40_3"] == "NOT SUPPORTED"
    contextual_patterns.append(r"\\texttt\{H40-1\} not supported")
    contextual_patterns.append(r"exact fresh-token TOST is \$p=0\.00439\$")
    contextual_patterns.append(r"\$B=1\{,\}999\$ \$c=1\$ LRTs are \$p=0\.055\$ and \$0\.017\$")
    contextual_patterns.append(r"paired contrasts are \$p=0\.0060\$ and \$0\.0255\$ \(Holm \$m=2\$\)")
    contextual_patterns.append(r"\\texttt\{H40-2\} supported within experiment under Holm \$m=2\$")
    contextual_patterns.append(r"exact TOST \$p=0\.00439\$ misses \$0\.00125\$")
    contextual_patterns.append(r"published \$B=500\$ budget")
    for pat in contextual_patterns:
        assert re.search(pat, tex), f"Contextual binding failed for pattern: {pat}"

    return len(required_tokens), len(contextual_patterns) + len(claims)


def main() -> None:
    tex_raw = (HERE / "00_main_icml2027.tex").read_text()

    # 1. Anonymization check (main tex, refs.bib, make_figures.py, Makefile, and Theorems.lean)
    forbidden = [
        "brando", "miranda", "stanford", "stair", "sanmi", "koyejo", "rylan",
        "schaeffer", "angelina", "kazdan", "obbad", "safe-ai", "schmidt sciences",
        "brando90", "skampere", "sherlock", "mercury", "/Users/", "/home/",
        "madanva", "ub9sc", "anarres", "18b935f", "c0f16b7", "88e97f1",
        "1cceede", "78efc4b", "eacf828", "b0276e4", "97953df", "69b4321",
    ]
    bib_txt = (HERE / "refs.bib").read_text()
    fig_txt = (HERE / "make_figures.py").read_text()
    make_txt = (HERE / "Makefile").read_text()
    lean_txt = (ROOT / "experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/Theorems.lean").read_text()
    for name, txt in [
        ("00_main_icml2027.tex", tex_raw),
        ("refs.bib", bib_txt),
        ("make_figures.py", fig_txt),
        ("Makefile", make_txt),
        ("Theorems.lean", lean_txt),
    ]:
        hits = [tok for tok in forbidden if re.search(re.escape(tok), txt, re.IGNORECASE)]
        assert not hits, f"ANONYMIZATION LEAK DETECTED in {name}: {hits}"

    # 2. Load committed JSON summaries
    s_all = dict(
        s24=json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/summary.json").read_text()),
        c24=json.loads((ROOT / "experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results/controls.json").read_text()),
        s25=json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/summary.json").read_text()),
        c25=json.loads((ROOT / "experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results/controls.json").read_text()),
        s26b=json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_b_crosscorpus.json").read_text()),
        s26c=json.loads((ROOT / "experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results/part_c_rl_h6.json").read_text()),
        s27=json.loads((ROOT / "experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/out/summary.json").read_text()),
        s28=json.loads((ROOT / "experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/out/empirical_verification.json").read_text()),
        s29=json.loads((ROOT / "experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/out/summary.json").read_text()),
        s30=json.loads((ROOT / "experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/out/summary.json").read_text()),
        s31=json.loads((ROOT / "experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/out/summary.json").read_text()),
        s32=json.loads((ROOT / "experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/out/summary.json").read_text()),
        s33=json.loads((ROOT / "experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/out/summary.json").read_text()),
        s34=json.loads((ROOT / "experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/out/summary.json").read_text()),
        s35=json.loads((ROOT / "experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/out/summary.json").read_text()),
        s36=json.loads((ROOT / "experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/out/summary.json").read_text()),
        s37=json.loads((ROOT / "experiments/37_full_grid_inversion_audit_start_30Dec2026/out/summary.json").read_text()),
        s38=json.loads((ROOT / "experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/out/summary.json").read_text()),
        s39=json.loads((ROOT / "experiments/39_paper_wide_multiplicity_audit_start_30Dec2026/out/summary.json").read_text()),
        p39=json.loads((ROOT / "experiments/39_paper_wide_multiplicity_audit_start_30Dec2026/out/posthoc_sensitivity.json").read_text()),
        s41=json.loads((ROOT / "experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/out/summary.json").read_text()),
        s40=json.loads((ROOT / "experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/out/summary.json").read_text()),
    )

    n_tok, n_bound = verify_tex_content(tex_raw, s_all)
    import sys
    sys.path.insert(0, str(ROOT / "experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026"))
    from supplement41 import render
    assert (HERE / "995_exp41.tex").read_text() == render(), "Stale endpoint tables"

    # 3. Negative-mutation self-tests (must fail loud!)
    swapped_hyena = tex_raw.replace("0.1239", "__TMP_HYENA__").replace("0.1226", "0.1239").replace("__TMP_HYENA__", "0.1226")
    bad_denom = tex_raw.replace("177/220", "177/900")
    swapped_exp40 = tex_raw.replace("$p=0.055$ and $0.017$", "$p=0.017$ and $0.055$")
    bad_e37 = json.loads(json.dumps(s_all["s37"]))
    bad_e37["cases"]["porian_rw"]["numerical_gate_pass"] = False
    s_bad_e37 = dict(s_all, s37=bad_e37)

    for label, mut_tex, mut_s in [
        ("reversed_forecasts", tex_raw.replace("0.21952 to 0.26147", "0.26147 to 0.21952"), s_all),
        ("changed_control", tex_raw.replace("107 exceedances", "106 exceedances"), s_all),
        ("reversed_shift", tex_raw.replace("-0.01765", "+0.01765"), s_all),
        ("swapped_hyena_0.1239_0.1226", swapped_hyena, s_all),
        ("corrupted_177_220_denominator", bad_denom, s_all),
        ("failed_exp37_case_gate", tex_raw, s_bad_e37),
        ("swapped_exp40_0.055_0.017", swapped_exp40, s_all),
    ]:
        try:
            verify_tex_content(mut_tex, mut_s)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Negative-mutation trap FAILED to catch {label}!")

    print(
        f"VERIFY_PAPER_NUMBERS PASSED: {n_tok}/{n_tok} tokens + {n_bound} contextual bindings + 7 negative-mutation traps, "
        f"0 anonymity leaks (tex + Lean)"
    )


if __name__ == "__main__":
    main()
