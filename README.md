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

[Experiment 41](experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md) tests how counting embeddings affects curvature and forecasts beyond the previous size range. Its matched continuations compare fresh and repeated data.

[Experiment 42](experiments/42_matched_horizon_large_width_ladder_start_31Dec2026/README.md) preregisters a test of whether body-only counting improves small-to-large scaling forecasts when every width reaches the same token-to-body-parameter ratio and optimizer update count.

[Experiment 43](experiments/43_fresh_token_gain_by_width_start_01Jan2027/README.md) tests whether a size-dependent benefit from fresh training data improves gain predictions across widths, informing how scaling laws model pre-training interventions.

## Ranked Experiment-Impact Guide for the International Conference on Machine Learning (ICML) 2027 Paper

**As of 12-30-2026.** Ranked by contribution to a defensible paper, including evidence that limits its claims. Covers experiments 00–41. The `476` controlled training endpoints come from `436` distinct runs. Separate public ladders reach `1.90B` (final-checkpoint splits) and `12B` (historical Pythia). Rank is an editorial judgment, not an acceptance probability.

Manuscript: [Where Do Scaling Laws Break at Small Scale? Analytical Mechanisms and Controlled Evidence Disentangling Embedding Accounting, Data-Budget Gradients, and Hyperparameter Mis-Tuning from Higher-Order Power Laws](latex/icml2027_dark_matter/00_main_icml2027.pdf) (ICML 2027 target, no submission ID yet). [Extended draft with the 56 new observations](latex/icml2027_dark_matter/00_main_arxiv.pdf). [Chronological technical report](latex/mega_tech_report.pdf). [Honest assessment](docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-30-2026.md).

Terms: an endpoint is one trained-model evaluation; RMSE is root-mean-square prediction error; a nat is a natural-log loss unit; `c` is the embedding weight in the parameter count (`c=0` body only, `c=1` full count); LRT is likelihood-ratio test; LOWO is leave-one-width-out; TOST is two one-sided tests for equivalence. **PW✓** marks a p-value that survives the paper-wide Holm correction of [Experiment 39](experiments/39_paper_wide_multiplicity_audit_start_30Dec2026/results.md); **PW✗** marks one that does not.

| Rank | Experiment Folder & Commit | Reviewer Objection Tested | Measured Result (n, CI/p) | Section/Appendix Placement |
|---:|---|---|---|---|
| 1 | [`41_large_width_count_and_fresh_tokens_start_30Dec2026`](experiments/41_large_width_count_and_fresh_tokens_start_30Dec2026/results.md) @ [69b4321](https://github.com/brando90/dark-matter/commit/69b43214a4a9815ed36fdc8f3f4163248be0617e) | Do the counting and token-reuse claims survive above 113.5M body parameters? | 40 starts, 56 endpoints, 10 widths. On four held-out sizes (146.1–261.6M), RMSE 0.21952 body vs 0.26147 full. Paired p=0.009 misses 0.00125, body control fails (p=0.027). Fresh minus repeated loss −0.01765 nats [95% −0.02275, −0.01256], n=16 pairs, equivalence p=0.000427. **Only equivalence passes**, at 480 steps. | Main discussion and Appendix D, Figure 6 |
| 2 | [`36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026`](experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/results.md) @ `22ee157` | "Does a second fast N term help at billion scale, and is the repetition effect a warmup/cooldown artifact?" | 120/120 endpoints (96 runs). OpenLM 1.40B RMSE 0.0211 for both laws; StripedHyena 0.1239 (1-term) vs 0.1226 (2-term), sign-flip p=0.750. Repeated steps −0.3864 [−0.4397, −0.3330] nats, 12/12, raw p=0.000488 **PW✓**; fresh-token ±0.030 TOST p_Holm=0.0180 **PW✗**. | Main: public splits, shared-checkpoint control, inference caveat |
| 3 | [`40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026`](experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/results.md) @ prereg `40ce364` | "Rejection at `c=1` and non-rejection at `c=0` is not a paired contrast, and `B=500` cannot reach `p<0.00125`." | Existing E5 ladders + 12 frozen fresh-token pairs. `B=1,999`: `untied-50k` `c=1` `p=0.055` (no longer rejects at 0.05); `tied-8k` `c=1` `p=0.017`. Paired `Delta_T` `p=0.0060`/`0.0255`, Holm `m=2` (within-experiment; misses the frozen `0.00125` gate). Exact TOST `p=0.00439` misses `0.00125`. `H40-1` and `H40-3` NOT SUPPORTED; `H40-2` SUPPORTED within experiment under Holm `m=2` (`m=5` tied Holm `0.051`). | Main: Limitations; Appendix A ledger row 40 |
| 4 | [`24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026`](experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results.md) @ `c90362e` | "Is the embedding-accounting effect real across vocabularies and tying modes?" | 102 controlled runs over 10 widths, 3 vocabularies and tied/untied heads (the factorial is incomplete at the five larger widths). Vocabulary-specific amplitudes at `c=0` cut LOWO RMSE 30.2–30.9%. Original `B=500` single-arm `c=1` LRT `p=0.0459` **PW✗**; the registered Experiment 40 `B=1,999` re-test with a new seed gives `p=0.055`. Cross-tying `c=1` failures of 2.30×–17.11× come from Exps 31 and 36. | Main: embedding/vocabulary factorial |
| 5 | [`28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026`](experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/RESULTS.md) @ `7d3ac16` | "Is there a mechanism, or only curve fitting?" | 3 SymPy mechanisms (embedding counting, tokenizer shift, total-parameter budgets) + 5 elementary integer-exponent Lean 4 lemmas, 0 `sorry`. | Main: analytical mechanisms |
| 6 | [`27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026`](experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/RESULTS.md) @ `7d3ac16` (+ Exp 25) | "Is small-scale curvature just hyperparameter mis-tuning?" | 566 Porian sweep runs. Asymmetric convex penalty cuts held-out tiny-width RMSE 33.5% and removes 44.8–55.4% of disjoint tuned excess. | Main: hyperparameter model |
| 7 | [`38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026`](experiments/38_test_inversion_coverage_diagnosis_and_repair_start_30Dec2026/results.md) @ `22ee157` (+ Exps 37, 32) | "Are your 95% inversion bounds calibrated?" | 400 surfaces + 306 real cells. Minimum-width residual shrinkage 177/220 = 80.5%, p_Holm=1.25e-18 **PW✓**; restricted-Webb false rejections 10.75% → 6.25%, McNemar p_Holm=1.21e-4 **PW✓**; joint gate `H38-2` FAILED (G=8 acceptance 90.0%, Porian Δ0=0.15 power 72.0%). Exp 37: 153/153 grid margins, 0 reversals. | Main: inference caveat; grids in appendix |
| 8 | [`39_paper_wide_multiplicity_audit_start_30Dec2026`](experiments/39_paper_wide_multiplicity_audit_start_30Dec2026/results.md) @ prereg `bdd2b0c` | "38 analyses and ~40 p-values with only per-experiment Holm: which results survive?" | 40 distinct main-text p-value entries matching the pre-registered syntax (some tests appear twice, raw and adjusted); 7/18 entries below 0.05 survive paper-wide Holm (8/18 Benjamini–Yekutieli). `H39-1` NOT SUPPORTED (within-family p_Holm=0.0020 fails; raw p=0.000488 survives); `H39-2` SUPPORTED (11/18 fail). Holm does not correct selective reporting. | Main: one Limitations sentence; Appendix A ledger |
| 9 | [`26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026`](experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results.md) @ `c90362e` | "Do your LRTs hold their size under multiplicative noise and width clustering?" | 1,200 synthetic null ladders + cross-corpus checks; RL forecast error 9.52 vs 2.29 percentage points for starting-policy probes. | Main: test calibration; RL in Appendix B |
| 10 | [`35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026`](experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/results.md) @ `91900f3` | "On your own hardware, can you exclude a fast term?" | 40 runs, 120 evaluations, 8 widths, 95.1× body span. No rejection at `c=0` or `c=1`; nominal bounds 0.18/0.44 nats (too wide to exclude). | Main: own-data limitation |
| 11 | [`29_matched_dn_causal_gpu_ladder_start_25Dec2026`](experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/RESULTS.md) @ `4c6a332` (+ [`31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026`](experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/RESULTS.md) @ `1b7ec47`) | "Is the `c` effect confounded by token ratio or device?" | 40 matched-D/N dense runs + 12 same-device dual-budget and sparse mixture-of-experts runs; `c=1` pooled error 2.5×–7.0×, up to 17.11× cross-tying. Sparse n=6. | Main: intervention; sparse models in appendix |
| 12 | [`18_short_runs_with_without_exp02_03_04_09_start_27Nov2026_end_27Nov2026`](experiments/18_short_runs_with_without_exp02_03_04_09_start_27Nov2026_end_27Nov2026/results.md) @ `550cc6e` | "Do reconstructed D/N < 1 rows drive the Chinchilla curvature?" | Dropping 11 rows moves the token exponent 0.4557 → 0.3392; size-holdout RMSE 0.2501 → 0.0273. Rows are figure reconstructions. | Main: public-data hygiene |
| 13 | [`34_data_repetition_and_conv_continuous_c_start_28Dec2026`](experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/results.md) @ `91900f3` | "Is it steps or fresh tokens? Does `c` matter without attention?" | 90/90 runs. Path extension 20/20, p=1.91e-6 **PW✓** (98.3% share); untying 15/15, p=6.10e-5 **PW✓**; causal-conv cross-tie `c=1` 6.44×–9.24× worse. | Main summary; tables in appendix |
| 14 | [`16_two_term_lrt_calibration_chinchilla_backtest_porian_n_count_start_25Nov2026_end_26Nov2026`](experiments/16_two_term_lrt_calibration_chinchilla_backtest_porian_n_count_start_25Nov2026_end_26Nov2026/results.md) @ `550cc6e` (+ Exp 17) | "Why not a standard chi-square LRT?" | Naive Huber chi-square statistics sit 4.3e4–9.4e4× below cutoff; 220/220 bootstrap parity rows; multiplicative-noise over-rejection 0.115. | Appendix: estimator validity |
| 15 | [`19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026`](experiments/19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026/results.md) @ `5f72a9a` (+ Exp 21) | "Are early detections robust to within-width correlation?" | `owt2` p=0.0350 → 0.1218 under within-width correlation; random effects collapse to E=0 boundaries. | Appendix: dependence and boundaries |
| 16 | [`33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026`](experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/RESULTS.md) @ `73886a3` | Pilot for steps vs tokens and non-attention architecture | 16 runs: an 8-run tokens-vs-steps factorial (81.3% steps vs 18.7% tokens) + an 8-run, 4-width causal-conv pilot. | Appendix: pilot |
| 17 | [`30_equivalence_bounds_tost_and_c_ci_start_25Dec2026`](experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/RESULTS.md) @ `1b7ec47` | Superseded inference lineage | Anchored fast-band upper limits ≤ 0.0459 nats on Porian and E5 only (Chinchilla 0.2061; Exp 29 ladders 0.3873 and 0.4325); initial B=200 `c` intervals. | Appendix: superseded inference |
| 18 | [`20_e5_count_joint_return_and_forecast_start_01Dec2026`](experiments/20_e5_count_joint_return_and_forecast_start_01Dec2026/results.md) @ `f60cc32` (+ Exp 22) | "Is one universal `c` enough?" | Fixed `c=0.016594` fails gate G3 (6/20 false wins); per-width `c_w` drifts negative (p=0.0160). | Appendix: diagnostic history |
| 19 | [`12_e1_profiled_param_count`](experiments/12_e1_profiled_param_count/results.md) @ `1ea48ca` (+ Exps 13–15, 23) | Failed controls ledger | Fitted-count deficit vs `drop2` 0.049 nats (fixed `c=3`: 0.033); E2 and Exp 23 fail null controls (28/40 coverage; step penalty 4.830 RMSE). | Appendix: failed controls |
| 20 | [`dm5_small_to_large`](experiments/dm5_small_to_large/RESULTS_dm5.md) @ `7e44cdc` (+ Exps 00–10, DM-1..DM-4) | "Is there a second term at all on public ladders?" | `corr(log A, α) = 0.999`; 2-term fails to beat 1-term at ≥10× extrapolation on public holdouts (DM-5 H2 NOT established). | Repository archive; one ledger row |

### Falsifiable readiness verdict (12-30-2026)

- **ICML 2027 readiness: 5/10.** I would hold the current submission. The strongest claim is predictive. Including embeddings worsened all four large-width forecasts on the new ladder. The body-only null failed its control too, so we cannot identify embedding counts as the cause of the curvature. The earlier audit still has only 7/18 low p-value entries surviving Holm.
- **True target venue: Transactions on Machine Learning Research (TMLR), 7/10.** The diagnostic paper has a defensible result if it distinguishes the forecasting comparison from the failed mechanism test. These scores are editorial judgments.
- **Award: NO.** The study exposes forecast errors but has yet to validate a better law on adequately trained, newly collected large models.
- **#1 blocker experiment for the next wave.** Preregister a matched training-horizon replication. Keep the ten-width, four-start design, including the same four large targets, but train to 12 tokens per body parameter before branching to 36. Fit forecasts on the six smaller means. The 261.6M model alone needs about 9.42 billion fresh tokens for one final trajectory. Experiment 41 saw only 0.0160–0.0185 tokens per body parameter. Rounding batches to whole sequences creates the largest variation at small widths and could distort the fitted curve.
- **What changes the verdict.** Raise ICML readiness toward 6.5/10 if the body-only control stays at p ≥ 0.05, both primary tests meet two-test Holm and raw p < 0.00125, and body-only error stays lower on all four larger sizes. Otherwise keep the short-schedule result separate from any claim that counting alone produces an extra term. The 0.00125 benchmark comes from Experiment 39. Its historical family is unchanged.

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
