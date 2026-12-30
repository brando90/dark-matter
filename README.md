# Dark Matter 2: the missing terms of scaling laws

Scaling laws let us predict how a large model will do from a ladder of smaller, cheaper runs. The standard laws use
one power law per resource (parameters N, tokens D) and fit a single slope. This project asks what that picture
misses: the "dark matter" of scaling laws, meaning terms we feel in the small-model end of a ladder but don't
model. If the missing terms are real and measurable, small runs become trustworthy for extrapolation, and tiny models
go back on the curve instead of being dropped as outliers.

The project grew out of our Schmidt Sciences SAFE-AI 2024 proposal, **"Beyond Simple Scaling: A Multi-Dimensional
Family of Scaling Laws for Predicting Model Capabilities Under Pre-Training Interventions"**:
[grant proposal (Google Doc)](https://docs.google.com/document/d/1nHuDJUzaKybPVyJscDlqaGOM9QVHryvy5LI-HvrzCIo/edit).
The Doc is not public. Ask a team member below for access.

---

## Ranked Experiment-Impact Guide for the International Conference on Machine Learning (ICML) 2027 Paper

**As of 12-30-2026.** Ranked highest to lowest by contribution to a defensible paper, including evidence that limits its claims. This covers experiments 00–38 (`420` controlled training endpoints from `396` distinct runs: `102` `E5`, `40` `Exp 29`, `12` `Exp 31`, `16` `Exp 33`, `90` `Exp 34`, `40` `Exp 35` [120 multi-budget checkpoints], `12` `Exp 36C-1` trunks [`36` branch endpoints], and `84` `Exp 36C-2` runs); rank is an editorial recommendation, not an acceptance probability.

Current manuscript: [Where Do Scaling Laws Break at Small Scale? Analytical Mechanisms and Controlled Evidence Disentangling Embedding Accounting, Data-Budget Gradients, and Hyperparameter Mis-Tuning from Higher-Order Power Laws](latex/icml2027_dark_matter/00_main_icml2027.pdf) (ICML 2027 target; no submission identifier yet). [Chronological technical report](latex/mega_tech_report.pdf). [Honest assessment and verification status](docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-30-2026.md).

Here, an endpoint is a trained model evaluation, which can share an earlier training trunk with other branch endpoints (`Exp 36C-1`: `12` trunks -> `36` endpoints; `Exp 35`'s `40` trunks are counted as `40` runs / `120` multi-budget evaluations). Error means root-mean-square prediction error; a nat is a natural-log loss unit. The embedding weight is zero for body-only counts and one for full counts.

| Rank | Experiment folder(s) | Recommended placement | Evidence | Rationale (1–2 sentences) |
|---:|---|---|---|---|
| 1 | [`experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026`](experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/results.md) | Main: public splits, shared-checkpoint control, inference caveat | 120/120 endpoints (`96` runs); OpenLM `1.40B` rounded error 0.0211 for both laws; StripedHyena final-ckpt split 0.1239 vs 0.1226 (raw p=0.750, Holm p=1.000). | Tests billion-scale final-checkpoint extrapolation (disclosing earlier median-$D\approx 20N$ StripedHyena analysis), fixed-warmup shared-checkpoint repetition (94.6% step share, ±0.030-nat equivalence), and architecture accounting boundaries (`64.0x` dense / `61.7x` conv span). Its 86.5–89.0% pointwise true-margin acceptance failure must accompany the bounds, and its paired architecture interval (`[-0.0106, +0.0299]`) includes zero. |
| 2 | [`experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026`](experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results.md), [`experiments/11_e5_embedding_ladder_runs`](experiments/11_e5_embedding_ladder_runs/results.md) | Main: embedding/vocabulary factorial | 102 controlled runs; vocabulary-specific amplitudes cut leave-one-width-out error 30.2–30.9%. | Provides the strongest controlled parameter-accounting evidence across ten widths, three vocabularies, and tied versus untied heads. Supports `c=0` with vocabulary-specific amplitudes for cross-vocabulary and cross-tying comparisons, not a universal rule that embeddings never matter. |
| 3 | [`experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026`](experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/results.md) | Main: analytical mechanisms | Three symbolic mechanisms in SymPy plus five elementary integer-exponent Lean 4 lemmas. | Explains analytically how embedding counting, cross-vocabulary tokenization shifts, and total-parameter token budgeting manufacture apparent small-scale curvature. Keeps machine-checked integer-exponent lemmas strictly separated from continuous real-exponent asymptotic expansions. |
| 4 | [`experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026`](experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/results.md), [`experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026`](experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results.md) | Main: hyperparameter model | 566 Porian sweep runs; held-out tiny-width error falls 33.5% under the asymmetric penalty and removes 44.8–55.4% of disjoint tuned excess. | Supplies a globally convex, continuously differentiable model of scale-dependent learning-rate and batch-size mis-tuning unified at `c=0`. Evaluates out-of-sample recovery against disjoint tuned runs rather than treating selected sweep minima as unbiased optima. |
| 5 | [`experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026`](experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/results.md), [`experiments/37_full_grid_inversion_audit_start_30Dec2026`](experiments/37_full_grid_inversion_audit_start_30Dec2026/results.md), [`experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026`](experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/results.md) | Main: inference diagnosis & caveat; full grids in appendix | 153/153 numerical grid pass (0 reversals); 400-surface 4-arm comparison finds smaller minimum-width residuals under unrestricted fitting (`177/220 = 80.5%`, $p_{\mathrm{Holm}}=1.25\times 10^{-18}$) and reaches 96.0% $G=16$ Porian pointwise acceptance (`0.06`/`0.10` nats, McNemar $p_{\mathrm{Holm}}=1.21\times 10^{-4}$) at 72.0% Porian $\Delta_0=0.15$ power ($90.0\%$ acceptance on $G=8$ `DGP-35` at $\Delta_0=0.05$). | Rules out binary-search omissions and shows how switching from unrestricted to restricted-Webb wild-cluster resampling improves finite-cluster pointwise acceptance while exposing power loss and low-$G$ tail reversals. Because `H38-2`'s joint gate failed, inversion bounds remain descriptive diagnostics. |
| 6 | [`experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026`](experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results.md) | Main: test calibration; reinforcement learning in appendix | 1,200 synthetic null ladders plus cross-corpus checks; reinforcement-learning forecast error 9.52 vs 2.29 percentage points for starting-policy probes. | Justifies width-cluster testing over unclustered bootstraps and maps the additive-versus-multiplicative noise size–power frontier. Places post-training reinforcement-learning trajectories in the appendix as a scope boundary rather than pretraining evidence. |
| 7 | [`experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026`](experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/results.md) | Main: own-data limitation | 40 runs, 120 evaluations across 8 widths; joint nominal bounds 0.18/0.44 nats and no rejection at `c=0` or `c=1`. | Controls gradient steps and token-to-body-parameter ratios simultaneously across a 95.1x body-parameter span. Its wide un-swept confidence bounds prevent overclaiming a tight own-hardware fast-term exclusion. |
| 8 | [`experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026`](experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/results.md), [`experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026`](experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/results.md) | Main: intervention; sparse models in appendix | 40 matched-budget dense runs plus 12 same-device dual-budget and 4-expert top-2 sparse mixture-of-experts runs (2.5x–7.0x pooled and up to 17.11x cross-tying `c=1` error inflation). | Causally removes Phase-1 token-ratio and cross-device confounds while extending parameter-accounting checks to sparse mixture-of-experts layers. Small sparse-model sample size (`n=6`) keeps it as supporting evidence. |
| 9 | [`experiments/18_short_runs_with_without_exp02_03_04_09_start_27Nov2026_end_27Nov2026`](experiments/18_short_runs_with_without_exp02_03_04_09_start_27Nov2026_end_27Nov2026/results.md) | Main: public-data hygiene | Removing 11 reconstructed short-budget (`D/N < 1`) points shifts the fitted Chinchilla token exponent from 0.4557 to 0.3392. | Isolates a concrete data-hygiene source of apparent curvature with immediate forecasting impact (`0.2501 -> 0.0273` size-holdout error). Explicitly notes that the ColPret Chinchilla rows are figure reconstructions rather than raw training logs. |
| 10 | [`experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026`](experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/results.md) | Main summary; detailed tables in appendix | 90/90 runs; repeated-data extension share 98.3%; nested gated causal-convolution cross-tying error 6.44x–9.24x higher at `c=1`. | Provides multi-seed evidence for optimization-step dominance and non-attention embedding accounting, while its proportional warmup/cooldown schedule is superseded by Experiment 36's shared-checkpoint design. |
| 11 | [`experiments/16_two_term_lrt_calibration_chinchilla_backtest_porian_n_count_start_25Nov2026_end_26Nov2026`](experiments/16_two_term_lrt_calibration_chinchilla_backtest_porian_n_count_start_25Nov2026_end_26Nov2026/results.md), [`experiments/17_bootstrap_lrt_port_parity_calibration_start_27Nov2026_end_27Nov2026`](experiments/17_bootstrap_lrt_port_parity_calibration_start_27Nov2026_end_27Nov2026/results.md) | Appendix: estimator validity | Naive Huber chi-square tests sit 4.3e4–9.4e4x below nominal cutoffs; 220/220 parametric-bootstrap parity rows and multiplicative-noise over-rejection (0.115) verified. | Documents why naive objective-based chi-square tests and additive-noise bootstraps fail, motivating the controls-first protocol. |
| 12 | [`experiments/19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026`](experiments/19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026/results.md), [`experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026`](experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026/results.md) | Appendix: dependence and boundaries | `owt2` independent-noise `p=0.0350` softens to `0.1218` under within-width correlation; width random effects collapse to `E=0` boundaries. | Explains why early unclustered detections were fragile and why whole-width wild-cluster resampling replaced random-intercept models. |
| 13 | [`experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026`](experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/results.md) | Appendix: pilot | 16-run single-device `2x2` tokens-versus-steps (81.3% steps vs 18.7% tokens) and 4-width causal-convolution pilot. | Surfaced the batch-size/schedule and non-attention architecture questions tested with multi-seed controls in Experiments 34 and 36. |
| 14 | [`experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026`](experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/results.md) | Appendix: superseded inference | Anchored fast-band upper confidence limits (`<= 0.0459` nats) and initial `B=200` `c` intervals. | Superseded by unanchored profile-LRT inversion (Experiment 32) and realistic correlated-branch calibration (Experiment 36); retained strictly as methodological lineage. |
| 15 | [`experiments/20_e5_count_joint_return_and_forecast_start_01Dec2026`](experiments/20_e5_count_joint_return_and_forecast_start_01Dec2026/results.md), [`experiments/22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026`](experiments/22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026/results.md) | Appendix: diagnostic history | Fixed `c=0.016594` fails `rw` control gate G3 (`6/20` false wins); Phase-1 per-width `c_w` drifts negative (`p=0.0160`). | Demonstrates that a single universal scalar `c` across vocabularies and schedules is misspecified, motivating Theorem 2 and `M_{A_V}(c=0)`. |
| 16 | [`experiments/12_e1_profiled_param_count`](experiments/12_e1_profiled_param_count/results.md), [`experiments/13_e3_small_to_large_forecast`](experiments/13_e3_small_to_large_forecast/results.md), [`experiments/14_e2_token_budget_hparams_small_end`](experiments/14_e2_token_budget_hparams_small_end/results.md), [`experiments/15_e4_porian_lrt_both_counts`](experiments/15_e4_porian_lrt_both_counts/results.md), [`experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026`](experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026/results.md) | Appendix: failed controls ledger | Free `c -> 3.0` trails `drop2` (`+0.049` nats); E2 and Exp 23 fail null controls (`28/40` coverage, monotone step penalty `4.830` RMSE). | Preserves negative results and failed control gates transparently so readers can separate exploratory dead ends from validated models. |
| 17 | [`experiments/00_prepare_data_for_scaling_law_fitting`](experiments/00_prepare_data_for_scaling_law_fitting/README.md), [`experiments/01_backtest_single_vs_two_term`](experiments/01_backtest_single_vs_two_term/README.md), [`experiments/02_compute_and_joint_extrapolation`](experiments/02_compute_and_joint_extrapolation/README.md), [`experiments/03_residual_structure`](experiments/03_residual_structure/README.md), [`experiments/04_fit_stability`](experiments/04_fit_stability/README.md), [`experiments/05_synthetic_recovery`](experiments/05_synthetic_recovery/README.md), [`experiments/06_naming_convention`](experiments/06_naming_convention/README.md), [`experiments/07_power_analysis`](experiments/07_power_analysis/README.md), [`experiments/08_public_ladders`](experiments/08_public_ladders/README.md), [`experiments/09_alternative_forms`](experiments/09_alternative_forms/README.md), [`experiments/10_tiny_n_residual`](experiments/10_tiny_n_residual/README.md), [`experiments/dm1_power_analysis`](experiments/dm1_power_analysis/RESULTS.md), [`experiments/dm2_real_ladders`](experiments/dm2_real_ladders/RESULTS.md), [`experiments/dm4_embedding_ladder`](experiments/dm4_embedding_ladder/power.md), [`experiments/dm5_small_to_large`](experiments/dm5_small_to_large/RESULTS_dm5.md) | Repository archive; one ledger row | Ten CPU checks and DM-1..DM-5 audits (`corr(log A, alpha) = 0.999`; 2-term fails to beat 1-term on public holdouts, including earlier median-$D\approx 20N$ StripedHyena fits in `dm5_small_to_large`). | Establishes historical motivation, collinearity diagnostics, and data loaders superseded by the later controls-first experiments. |

---

## Motivation (from the proposal)

For the past half decade, scaling laws have predicted how frontier model capabilities change with scale. But
pretraining is no longer plain next-token prediction on a fixed corpus. Modern runs shift data mixtures, inject
synthetic data, apply targeted "tailpatches" at chosen stages, change or mask the loss (e.g. UL2-style multiple
objectives), grow the model, and ramp the batch size during training. Today's laws only see N and D, so they cannot
say what these interventions do to capability or safety, alone or combined. In practice, engineers layer them on by
intuition and trial and error. The proposal's aim is to make interventions **predictable**, with each one treated
as a dimension of the scaling law. That would move safety from reactive (patch after a problem shows up) to
proactive (predict the effect before the big run).

## Hypothesis: a multi-dimensional family of scaling laws

**1. More than one power law in N (the "dark matter" term).** The working conjecture is that loss is a sum of power
laws, not a single one:

```
L(N) = E + A · N^(-α) + B · N^(-β)        with β > α
```

- `E` is the irreducible loss. `A · N^(-α)` is the familiar slow term that dominates at scale.
- `B · N^(-β)` decays fast, so it matters only for small models. It bends the small end of a ladder and is absorbed
  into a distorted single-term fit at large N.
- If it exists, a single-term fit on small models overestimates the slope and mis-extrapolates. A two-term fit (or a
  principled cut of the smallest sizes) should predict large models better.
- Same idea in compute: `L(C) = E + Σ_i a_i · C^(-b_i)`. A variant with a cross term `F · (N·D)^(-p)` is also on
  the list.
- Convention: in this README the dark-matter term is the one with the **larger** exponent (β > α). The current
  `fit_two_term_N_only` in `py_src/scaling_laws_fit.py` constrains the opposite (β = α·sigmoid(v) < α). Aligning
  the code with this convention is an open TODO.

This is a conjecture, not a commitment. The broader goal is to find whichever functional form best explains the
residual structure in real ladders (Chinchilla, Kaplan, Pythia, and others).

**2. Pre-training interventions as extra dimensions.** The proposal's taxonomy of interventions, each a candidate
axis of the law:

| Category | Examples |
| --- | --- |
| Data changes | replacing stale sources with newer ones, re-weighting text / code / domain data, adding curated preference or synthetic data |
| Targeted and timed tailpatching | injecting curated, filtered or synthetic data at specific stages to fix a weakness |
| Modified and masked losses | multiple simultaneous objectives (e.g. UL2), token masking, control tokens for preferred behavior |
| Hyperparameter changes | batch-size scaling, growing model parameters during training |

The cheapest version of this, which we can test on existing data, is whether the fast term changes with the dataset
or the learning-rate schedule (see H4 below).

## Research questions

From the proposal:

1. How does each pre-training intervention affect model performance and safety?
2. What cumulative effects arise when interventions are combined, and how do they interact with standard scaling?
3. Can the effects of interventions be predicted and ranked within one scaling framework, to guide safer training?

The concrete hypotheses we test first, in order:

- **H1, a second term exists:** on real ladders, the two-term law beats the one-term law (Wald test on B > 2 standard
  errors and lower BIC).
- **H2, small-to-large predictability:** a one-term fit on small models mis-extrapolates; the two-term fit predicts
  the large end better (hold-out and rolling-origin tests).
- **H3, reverse ladder:** fit the large end, predict the small end. Systematic positive residuals at small N are the
  signature of the missing term, even when the two-term fit is not significant.
- **H4, the fast term depends on data and schedule:** e.g. RefinedWeb vs OpenWebText2, decay vs constant learning
  rate in the Porian et al. ladder.
- **H5, parameter-count convention:** embedding vs non-embedding counts (and known errors in reported counts) can
  create or erase a small-N term. This confound must be cleared before claiming H1.
- **H6, RL extension:** RL reward or pass@1 against policy size or RL compute is also a sum of power laws (a fast
  term for early format and easy-skill learning, a slow term for real capability), so small RL runs mis-predict large
  ones in the same way.

## Planned experiments

Status key: **planned** means not in this repo yet; **done** links to the results.

| ID | What | Compute | Status |
| --- | --- | --- | --- |
| DM-1 | **Power analysis on synthetic ladders.** Plant `L = E + A N^-α + B N^-β` with known values, add realistic noise, and vary the ladder span and points per decade. Measure when the Wald and BIC tests recover B and when they report a false one. Says what a real ladder must look like before any fit is trusted. | CPU, a few hours | done: [experiments/dm1_power_analysis](experiments/dm1_power_analysis) (RESULTS.md); LRT variant in RESULTS_DM1b.md |
| DM-2 | **Two-term fits on public ladders.** Porian et al. (OpenWebText2 / RefinedWeb), corrected Chinchilla, the CS336 IsoFLOP ladder, the ColPret families (e.g. Chinchilla, LLaMA-style, Pythia). Per ladder: one-term vs two-term fit, SE(B) from the Hessian and from the bootstrap, Hessian condition number, BIC, and the reverse-ladder test. Output: one table answering "does any public ladder show a significant second term?" | CPU, a few hours | done: [experiments/dm2_real_ladders](experiments/dm2_real_ladders) (RESULTS.md) |
| DM-3 | **Own-hardware controlled ladders.** Replaced by full GPU ladders (`300` runs across `E5`, Exps `29`, `31`, `33`, `34`, `35`; plus Wave-2 `Exp 36` testing prospective `1.40B`/`1.90B` unseen-scale extrapolation, shared-checkpoint data repetition, and matched `7`-width `dense`-vs-`causal_conv` interaction against the single-term $c=0$ conjecture). | GPU (A4000 / L40S / MPS) | complete (`Exp 36`: 120/120 CPU endpoints; no additional graphics processors): [Exps 11, 24, 29, 31, 33–36](experiments/RESULTS.md) |
| RL | **RL extension (H6).** Fit one-term vs two-term `(N, step)` laws to 32 Qwen3 Base math RL curves (`1.7B–8B -> 14B`) vs starting-policy probes. | CPU analysis | done: [Exp 26 Part C](experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results.md) |

Grant-scale validation (from the proposal): train ladders at 412M, 1.4B and 6.9B parameters under different
intervention settings, run ablations of single and combined interventions across sizes, and benchmark across NLP,
code generation and mathematical reasoning (pass@k for math and code, cross-entropy for multiple choice, plus
robustness, consistency and bias metrics for safety). The proposal also commits to releasing the fitting framework
as an open-source package.

## Repository layout

```
dark-matter2/
├── py_src/
│   ├── scaling_laws_fit.py           # fitters: joint L(N,D) = E + A/N^α + B/D^β (Huber loss on log residuals,
│   │                                 #   L-BFGS-B), two-term N-only law, likelihood-ratio test, synthetic data;
│   │                                 #   `python py_src/scaling_laws_fit.py` runs a synthetic self-test
│   └── chinchilla_verification.py    # fit + diagnostic plots (residuals, IsoFLOP frontiers, compute-optimal split)
├── experiments/
│   └── 00_prepare_data_for_scaling_law_fitting/
│       ├── 00_get_resolving_discrepencies_in_scaling_laws_data.py  # download + export the Porian et al. data
│       ├── main_fit_scalings_laws.py / .sh   # fit the joint law to a CSV and write plots to plots_out_<suffix>/
│       ├── plots_out_experiment_results_summary/   # plots from an early fit (see Known issues)
│       └── research_papers/          # reference PDFs (Pythia, Cerebras-GPT, Kaplan vs Chinchilla, CS336 A3)
├── data/
│   ├── data_resolving_discrepancies/ # Porian et al. 2024: experiment_results.pickle.xz (977 runs, 16 sizes,
│   │                                 #   ~5M-901M params, RefinedWeb + OpenWebText2) + EXPERIMENTS_RESULTS_SUMMARY.md
│   └── data_hitchhikers_guide/       # ColPret / "Hitchhiker's Guide to Scaling Law Estimation" (IBM): 65 per-family
│                                     #   CSVs + hitchhickers_guide_unified.csv.gz
├── pyproject.toml, uv.lock
└── LICENSE                           # Apache-2.0
```

## How to run what exists

The scripts use hardcoded `~/dark-matter2/...` paths, so clone into your home directory:

```bash
git clone https://github.com/brando90/dark-matter.git ~/dark-matter
cd ~/dark-matter
```

Environment. The scripts here only need numpy, scipy, pandas, matplotlib and requests:

```bash
python3 -m venv ~/venvs/dm2 && source ~/venvs/dm2/bin/activate
pip install numpy scipy pandas matplotlib requests
```

The full `uv` environment also works, but `pyproject.toml` pulls in a large shared stack (torch, vllm and more):

```bash
uv venv ~/uv_envs/dark-matter2 && source ~/uv_envs/dark-matter2/bin/activate
uv sync --active
```

1. **Synthetic self-test of the fitters** (joint law, two-term N-only law, likelihood-ratio test):

   ```bash
   python py_src/scaling_laws_fit.py
   ```

2. **Export the Porian et al. data** to `data/data_resolving_discrepancies/` (`experiment_results_summary.csv`,
   `experiment_results.json`, both gitignored):

   ```bash
   python experiments/00_prepare_data_for_scaling_law_fitting/00_get_resolving_discrepencies_in_scaling_laws_data.py
   ```

3. **Fit the joint law to a CSV** and write plots plus `README_plots.md` to
   `experiments/00_prepare_data_for_scaling_law_fitting/plots_out_<suffix>/`:

   ```bash
   python experiments/00_prepare_data_for_scaling_law_fitting/main_fit_scalings_laws.py \
     --data_csv data/data_resolving_discrepancies/experiment_results_summary.csv --plots_suffix porian
   ```

   `main_fit_scalings_laws.sh` loops the same fit over CSVs (it activates `~/uv_envs/dark-matter2`; run step 2
   first, since its default inputs are generated files).

## Known issues (to fix before DM-2)

- `chinchilla_verification` derives `N_params = width × depth`, which is not a parameter count (it should be about
  `12 · depth · width²` plus embeddings, or the size recorded per run), and it fits all checkpoints and
  hyperparameter settings together. The plots in `plots_out_experiment_results_summary/` come from that fit, so they
  are not a result about the dark-matter term.
- `fit_two_term_N_only` forces β < α (see the convention note above), uses a single starting point, and reports no
  Wald / Hessian standard errors, BIC, bootstrap or hold-out error.
- `pyproject.toml` packages `py_src/dark_matter2`, which doesn't exist, and lists many dependencies this code
  doesn't use.
- `experiments/00_prepare_data_for_scaling_law_fitting/README.md` refers to `main_chinchilla_verification.py`, which
  was removed. Use `main_fit_scalings_laws.py`.

## Team

From the proposal: **Sanmi Koyejo** (PI), **Rylan Schaeffer**, **Brando Miranda** and **Angelina Wang**.
Code in this repo: Brando Miranda, Joshua Kazdan and Elyas Obbad.

## References

- Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models" (Chinchilla, arXiv:2203.15556).
- Kaplan et al. (2020), "Scaling Laws for Neural Language Models" (arXiv:2001.08361).
- Besiroglu et al. (2024), "Chinchilla Scaling: A replication attempt" (arXiv:2404.10102).
- Porian et al. (2024), "Resolving Discrepancies in Compute-Optimal Scaling of Language Models" (arXiv:2406.19146,
  [code and data](https://github.com/formll/resolving-scaling-law-discrepancies)).
- Choshen, Zhang and Andreas (2024), "A Hitchhiker's Guide to Scaling Law Estimation" (ColPret data, arXiv:2410.11840).
- Pearce and Song (2024), "Reconciling Kaplan and Chinchilla Scaling Laws" (arXiv:2406.12907).
- Gadre et al. (2024), "Language Models Scale Reliably with Over-Training and on Downstream Tasks" (OpenLM, arXiv:2403.08540).
- Poli et al. (2023), "Hyena Hierarchy: Towards Larger Convolutional Language Models" (ICML 2023, arXiv:2302.10866).
- Biderman et al. (2023), "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling" (arXiv:2304.01373).
- Dey et al. (2023), "Cerebras-GPT: Open Compute-Optimal Language Models Trained on the Cerebras Wafer-Scale Cluster" (arXiv:2304.03208).
