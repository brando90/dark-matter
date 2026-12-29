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

## Ranked Experiment Impact Guide for the ICML 2027 Paper

> **How to use this table:** Experiments (`00–35`) are sorted from **highest** to **lowest** ICML 2027 acceptance impact so Brando can triage during vacation.
> Current submission draft: [`latex/icml2027_dark_matter/00_main_icml2027.pdf`](latex/icml2027_dark_matter/00_main_icml2027.pdf) (official **`icml2027.sty`**, `<= 8` pages main body, `0` Overfull, `83/83` verified) and full chronological report: [`latex/mega_tech_report.pdf`](latex/mega_tech_report.pdf).
> Honest project assessment: [`docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-28-2026.md`](docs/PROJECT_STATE_AND_ICML2027_ASSESSMENT_12-28-2026.md).

### Tier 1 — Must-Include Main-Body Pillars (Highest Acceptance Impact)

| Rank | Experiment | Paper Placement | Key Verified Result | Why It Belongs in the Paper |
|---:|---|---|---|---|
| **1** | [Exp 24](experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/results.md) + [Exp 11 (`E5`)](experiments/11_e5_embedding_ladder_runs/) | **Main §4 (Fig. 2, Table 2)** | 102 controlled GPU runs (`1.05M–113.5M`); `c=1` triggers false LRT rejections (`p=0.0459, 0.0100`) that vanish at `c=0` (`p=1.000`); `M_AV(c=0)` beats `M_1(c)` by `dBIC +28.4 to +33.5` (`-30.2% to -30.9%` LOWO-CV RMSE); `3/3` controls PASS. | **Core empirical anchor.** Directly resolves whether embeddings manufacture fake fast terms and separates vocabulary efficiency (`A_V`) from parameter weight (`c`). |
| **2** | [Exp 28](experiments/28_analytical_dark_matter_theorems_and_empirical_verification_start_25Dec2026/RESULTS.md) | **Main §3 (Theorems 1–3, Fig. 1a)** | SymPy `3/3` continuous real-exponent proofs + Lean 4 `5/5` elementary integer-exponent lemmas (`0 sorry`); exact nonlinear `brentq` `c_eff(w)` grows `4.90x / 4.11x` (`rho=0.988/0.976`), ruling out constant `c`. | **Theoretical backbone.** Elevates the paper from an empirical audit to a clean mechanistic theory explaining *why* counting embeddings, vocabularies, and fixed `D = r N_ref` create apparent dark matter. |
| **3** | [Exp 34](experiments/34_data_repetition_and_conv_continuous_c_start_28Dec2026/results.md) | **Main §4 (Data-Repetition Arm & Causal-Conv `c` Profile)** | 90/90 preregistered RTX A4000 runs (`0` failures). Part 34A (`4 widths × 5 seeds × 3 matched-(bs, lr)` arms): extending training `3x` on repeated `U=12 N_0` tokens under the scaled WSD schedule drives `-0.7135` nats (`20/20`, exact `p=1.91e-6`, `98.3% [96.1%, 99.9%]` path share) vs. fresh `U=36 N_0` under strictly identical schedule `-0.0121` nats (`p=0.158`, `1.7% [0.1%, 3.9%]`). Part 34B (`5 smooth widths × 3 seeds` causal-conv): untying helps `-0.0334` nats (`15/15`, `p=6.1e-5`); strictly nested LOWO cross-tie OOS RMSE shows `c=1` fails **`6.44x`** vs. `c=0` (`0.2347` vs `0.0364`) and **`9.24x`** vs. nested continuous `c_hat` (`0.0254`; fixed `c=0.04` `0.0205`), with descriptive profile `c_hat = 0.0576` (unclustered wild CI `[0.0402, 0.0749]`, `G=5` 32-state caveat disclosed). | **Strongest prospective horizon & non-attention evidence.** Shows `98.3%` of short-horizon fixed-batch drops persist on repeated data and confirms `c=1` fails severely (`6.44x–9.24x`) nested OOS on gated causal-conv nets. |
| **4** | [Exp 32](experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/results.md) | **Main §6 (Table 4)** | Exact unanchored bootstrap profile-LRT test-inversion bounds `Delta_inv,95(delta)` with ZERO null-derived `alpha_1` anchor (`G32-1` exact-margin Type-I `2/30` at `SD=0.015` and `0.0377`; `93.93%` 1D vs. `83.80%` joint collinearity absorption): `0.04–0.07` nats on Porian `rw`/`owt2` TS (`B_unconstr = +0.0010/+0.0016`, zero negative-curvature artifact), `0.01` nats on cleaned Chinchilla (`delta>=0.50`); `B=1000` untruncated continuous `M_AV(c)` CI `[0.0000, 0.0234]` / `[0.0000, 0.0188]`. | **Addresses the #1 statistical reviewer objection.** Converts "failure to reject" into unanchored quantitative upper bounds on Porian tuned surfaces and shows `c=0` lies inside dense Transformer 95% CIs. |
| **5** | [Exp 27](experiments/27_asymmetric_hparam_law_and_c0_unified_recovery_start_25Dec2026/RESULTS.md) + [Exp 25](experiments/25_porian_quadratic_hparam_law_and_calibrated_sweep_start_25Dec2026/results.md) | **Main §5 (Fig. 3, Table 3)** | On 566 Porian `rw` sweep runs, JS-calibrated envelope cuts `w=96` bias `4.5x` (`-0.048 -> -0.0106`), confirming `+0.232 to +0.526` nats fixed-recipe excess; globally convex `C^1` `M_asym` unified at `c=0` (Huber) cuts tiny RMSE `33.5%` and removes `44.8%–55.4%` strictly OOS excess vs. disjoint `tuned` (`69.4%–97.3%` vs. JS envelope). | **Novel methodological contribution.** Gives practitioners a mathematically clean, non-circular, globally convex `c=0` law explaining why fixed-recipe tiny models sit above tuned curves. |
| **6** | [Exp 26 (Parts A & B)](experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results.md) | **Main §6 (Fig. 4, Table 4)** | 1,200-ladder additive vs. multiplicative noise frontier (`additive` over-rejects `0.145`, `log_param` caps worst cell `0.075`); whole-width wild-cluster LRT (`G26-B` `2/20` null, `20/20` planted under AR(1) `rho=0.8`) fails to reject at `c=0` on Porian `owt2`/`rw` (`p=0.230, 0.400`) & clean Chinchilla (`p=0.945`), while `c=1` inflates `T_obs` to `29.92–31.11` (`p=0.005`). | **Statistical calibration pillar.** Demonstrates that naive LRTs and unclustered bootstraps manufacture false discoveries, and shows monotonic `T_obs(c)` inflation as `c -> 1`. |
| **7** | [Exp 35](experiments/35_deconfounded_matched_dn_const_steps_ladder_start_28Dec2026/results.md) | **Main §6 (Table 4)** | 40/40 preregistered RTX A4000 runs (`120` WSD-cooled evals, `8` smooth widths `w=64..288`, `95.1x` `N_0` span, matched `D/N_0 in {12,24,36}` AND identical constant `S in {1104,2208,3312}`): `c=0` joint LRT fails to reject (`B=0`, tol-guarded `p=1.000`, raw `0.450`), while `c=1` joint LRT also does not reject (`T=0.0742, p=0.440`, LOWO `0.0737` vs `0.0776`); primary joint `n=24` bounds remain `0.18` (iid) / `0.44` (cluster) nats (`n=8` means `0.32/0.39`; 1D `n=40` iid diagnostic `0.06/0.14` at `E>=1/0`, negative `B_unconstr=-0.2086`, un-swept LR `RMS SD=0.0570`). | **Honest own-hardware constant-steps test.** Eliminates step-count and `D/N_0` gradients simultaneously and shows that per-width LR tuning (as in Porian TS) is required for sub-`0.07`-nat own-data bounds. |
| **8** | [Exp 29](experiments/29_matched_dn_causal_gpu_ladder_start_25Dec2026/results.md) + [Exp 31](experiments/31_same_hardware_dual_d_and_sparse_moe_gpu_start_25Dec2026/RESULTS.md) | **Main §3 (Fig. 1b) & §4** | 52 GPU runs on `mercury2`: matched `D/N_nonemb=20` confirms `c=0` beats `c=1` by `7.0x` RMSE (`neox`) & `20/20` negative shifts (`rho=+1.000`, MAE `0.11–0.19`); same-GPU dual-`D` removes hardware confound (`3/3` negative shifts, `3.56x` lower MAE); Sparse MoE FFN swap confirms `c=0` beats `c=1` by `5.62x–5.83x` (fixed-`E`) and `17.11x/16.20x` strictly OOS cross-tie. | **Prospective causal & Sparse MoE validation.** Confirms `c=1` failure on Sparse MoE FFNs and pairs historical E5 against matched-`D/N_0` interventions. |
| **9** | [Exp 18](experiments/18_short_runs_with_without_exp02_03_04_09_start_27Nov2026_end_27Nov2026/RESULTS.md) | **Main §4 (Table 1)** | Removing 11 reconstructed Chinchilla points with `D/N < 1` shifts `gamma` from `0.4557 -> 0.3392` (never reached in 200 random removals), cuts size-holdout RMSE `0.2501 -> 0.0273`, and drops quadratic `log D` `R^2` `0.320 -> 0.004`. | **High-impact public-data hygiene finding.** Immediately resonates with scaling-law reviewers and explains a major source of curvature in the widely used ColPret Chinchilla table. |

### Tier 2 — High-Value Strengthening / Key Appendix

| Rank | Experiment | Paper Placement | Key Verified Result | Rationale |
|---:|---|---|---|---|
| **10** | [Exp 33](experiments/33_tokens_vs_steps_2x2_and_ssm_architecture_start_27Dec2026/results.md) | **Main §4 brief / Superseded by Exp 34** | 16/16 MPS pilot: `2x2` `D x S` (`-0.312` steps vs `-0.132` tokens clean contrasts; `d36_s1024` `SD=0.2747`) and 4-width causal-conv (`c=1` `4.86x` worse OOS). | Valuable pilot that exposed the step confound and non-attention untying effect; now cleanly superseded in rigor by Exp 34's 90-run fixed-`(bs, lr)` data-repetition and 3-seed continuous-`c` profiling. |
| **11** | [Exp 30](experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/RESULTS.md) | **Appendix / Superseded by Exp 32** | Fast-band `UCL_95 <= 0.0459` nats on Porian/E5; `M_AV(c)` `B=200` CI `[0.000, 0.020]`. | First-pass equivalence check, cleanly superseded by Exp 32's unanchored test inversion and untruncated `B=1000` continuous `c` CIs. |
| **12** | [Exp 26 (Part C — RL H6)](experiments/26_scale_robust_lrt_phase2_cross_corpus_and_rl_h6_start_25Dec2026/results.md) | **Appendix B (Fig. 5)** | On 32 Qwen3 Base math RL trajectories (`1.7B–8B -> 14B`), pure `(N, step)` power laws incur `9.52 pp` RMSE (`B_fast=0`) vs. starting-policy probes `2.29 pp`. | Clean scope-boundary check showing where pretraining `(N, D)` scaling laws stop; keep in Appendix so main body stays focused on pretraining. |
| **13** | [Exp 16](experiments/16_two_term_lrt_calibration_chinchilla_backtest_porian_n_count_start_25Nov2026_end_26Nov2026/RESULTS.md) + [Exp 17](experiments/17_bootstrap_lrt_port_parity_calibration_start_27Nov2026_end_27Nov2026/RESULTS.md) | **Main §2 / Appendix A** | Naive chi-square LRT on Huber sits `4.3e4–9.4e4x` below cutoff; DM-1b bootstrap port parity verified and multiplicative-noise over-rejection (`0.115`) quantified. | Essential calibration justification for why our controls-first pipeline replaces naive LRTs; cite headline numbers in §2 and full ledger in Appendix A. |
| **14** | [Exp 19](experiments/19_token_budget_nested_lrt_controls_first_start_27Nov2026_end_27Nov2026/RESULTS.md) + [Exp 21](experiments/21_clustered_nested_joint_lrt_rw_owt2_counts_start_01Dec2026/RESULTS.md) | **Appendix A** | Showed `owt2` `p=0.035` fragility under `E=0` boundary and motivated Exp 26B's whole-width wild-cluster bootstrap. | Important methodological progression; superseded in main text by Exp 26B. |

### Tier 3 — Diagnostic / Negative Controls (Appendix Ledger Only)

| Rank | Experiment | Paper Placement | Key Verified Result | Rationale |
|---:|---|---|---|---|
| **15** | [Exp 22](experiments/22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026/RESULTS.md) + [Exp 20](experiments/20_e5_count_joint_return_and_forecast_start_01Dec2026/RESULTS.md) | **Appendix C / Ledger** | Body-free `c_w` goes monotonically negative (`+0.0139 -> -1.0209`, `p=0.00023`); `c_tie <= 0` on `7/7` slices. | Useful supporting diagnostic for Theorem 2; keep concise in Appendix C. |
| **16** | [Exp 12–15](experiments/RESULTS.md) + [Exp 23](experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026/RESULTS.md) | **Appendix A Ledger Only** | Documented failed controls (`E2`, naive plug-in bootstrap `28/40` coverage at `w=96`, step-penalty explosion `4.830` RMSE, unphysical `c -> 3.0`). | Demonstrates scientific honesty (controls-first gating rejected broken estimators before Exps 25–27 replaced them); do not spend main-body space. |

### Tier 4 — Early Exploratory / Superseded (Archive Only — Do Not Add to Paper)

| Rank | Experiment | Paper Placement | Key Verified Result | Rationale |
|---:|---|---|---|---|
| **17** | [Exp 00–10](experiments/RESULTS.md), [dm1](experiments/dm1_power_analysis/RESULTS.md), [dm2](experiments/dm2_real_ladders/RESULTS.md) | **Exclude (1-row summary in Appendix A)** | Early public-ladder backtests (`corr(log A, alpha) = 0.999`), naming convention (`06`), synthetic power checks. | Completely superseded by controls-first Exps 16–35; only the 4-corpus summary in Table 1 is needed in the paper. |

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
| DM-3 | **Own-hardware controlled ladders.** Replaced by full GPU ladders (`300` runs across `E5`, Exps `29`, `31`, `33`, `34`, `35`; plus Wave-2 `Exp 36` testing prospective `1.40B`/`1.90B` unseen-scale extrapolation, shared-checkpoint data repetition, and matched `7`-width `dense`-vs-`causal_conv` interaction against the single-term $c=0$ conjecture). | GPU (A4000 / L40S / MPS) | in progress (`Exp 36`): [Exps 11, 24, 29, 31, 33–36](experiments/RESULTS.md) |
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

- Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models" (Chinchilla).
- Kaplan et al. (2020), "Scaling Laws for Neural Language Models".
- Besiroglu et al. (2024), "Chinchilla Scaling: A replication attempt".
- Porian et al. (2024), "Resolving Discrepancies in Compute-Optimal Scaling of Language Models"
  ([code and data](https://github.com/formll/resolving-scaling-law-discrepancies)).
- Choshen, Zhang and Andreas (2024), "A Hitchhiker's Guide to Scaling Law Estimation" (ColPret data).
- Pearce and Song (2024), "Reconciling Kaplan and Chinchilla Scaling Laws".
- Biderman et al. (2023), "Pythia".
- Dey et al. (2023), "Cerebras-GPT".
