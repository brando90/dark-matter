# Pre-Registration: Experiment 40 — Paired `c=1` versus `c=0` Contrast, `B=1,999` Likelihood-Ratio Re-Test, and Exact Fresh-Token Equivalence on Existing Ladders (12-30-2026)

**Doc link:** <https://github.com/brandomiranda/dark-matter/blob/main/experiments/40_paired_c_contrast_and_highB_lrt_on_existing_ladders_start_30Dec2026/PREREG.md>

**TLDR:** Frozen before any Experiment 40 statistic is computed. Tests whether embedding-inclusive counting (`c=1`) produces a larger second-term likelihood-ratio statistic than body-only counting (`c=0`) on the same Experiment 24 ladders, whether those `c=1` tests can clear the Experiment 39 paper-wide Holm threshold once bootstrap resolution is `B=1,999`, and whether the Experiment 36 fresh-token equivalence survives an exact `2^12` sign-flip Two One-Sided Tests (TOST) procedure.

## 1. Status and provenance

- Written and committed to `origin/main` **before** any Experiment 40 analysis script exists and before any new likelihood-ratio test (LRT), paired contrast, or exact TOST is computed (International Conference on Machine Learning (ICML) 2027 Scientific Rigor 12).
- Inputs are already-collected, already-published endpoints. No new training, no graphics processing unit (GPU) job, no model call. Cost `$0.00`, local central processing unit (CPU) only.
- What is already visible: Experiment 24 reported separate decisions (`c=1` LRT `p=0.0459` / `0.0100`; `c=0` LRT `p=1.0000`) and Experiment 36 reported a `t`-based TOST `p=0.00600`. Experiment 39 showed those two claims fail paper-wide Holm. What is **not** yet known: the paired `Delta_T` p-values, the `B=1,999` LRT p-values, and the exact sign-flip TOST p-value.
- Reviewer objection tested: "Rejection at `c=1` and non-rejection at `c=0` is not a paired contrast. Your `B=500` tests cannot even attain `p < 0.00125`. The fresh-token equivalence is a `t`-test on `n=12`."
- This experiment is the local zero-GPU derisking step for the current `#1` blocker. It does **not** replace the later GPU confirmation above the `113.5M` body-parameter ceiling.

## 2. Frozen inputs

1. **Experiment 24 single-arm ladders.** Load Experiment 5 (E5) evaluations with `experiments/24_e5_full_ladder_d_over_n_and_vocab_deconfounding_start_25Dec2026/lib24.py` (`load_e5_evals`, `aggregate_cells`). Keep `kind == "cool@20"` only. Two arms:
   - `untied_50k`: vocabulary `V=50432`, `tie="untied"`
   - `tied_8k`: vocabulary `V=8192`, `tie="tied"`
   Each arm has 10 widths `w ∈ {128,160,224,288,320,384,480,576,640,704}`. Cell loss is the seed-mean already used by Experiment 24. Parameter counts: `N(c) = N_nonemb + c * N_emb` with `c ∈ {0, 1}`.
2. **Experiment 36C-1 endpoints.** The 12 files `experiments/36_prospective_1p9b_extrapolation_matched_arch_and_shared_ckpt_start_29Dec2026/raw/part_c1/c1_w{64,96,128}_s{0,1,2,3}/result.json`. Paired difference `d_i = y(C_fresh_shared) - y(B_rep_shared)` using `val_y_ref_nats`.
3. **Published parity targets** (gates, not new results):
   - Experiment 24 `untied_50k` `c=0`: `T=0.0`, `p=1.0`; `c=1`: `T=5.776593779859312`, `p=0.04590818363273453`
   - Experiment 24 `tied_8k` `c=0`: `T=0.0`, `p=1.0`; `c=1`: `T=7.079714130996601`, `p=0.00998003992015968`
   - Experiment 36C-1 TOST: `p_tost=0.006003842239283741`, margin `0.030` nats, `n=12`

## 3. Frozen procedures

All LRTs use `py_src.two_term_lrt.bootstrap_lr_test` and `fit_one_and_two_term`. The additive two-term law is `L(N) = E + A N^{-alpha} + B N^{-beta}` with the code constraint `beta < alpha` (`alpha` fast). Never a multiplicative form. `early_stop=False`. Detection level for reporting a reject/not-reject decision remains `0.05`; the paper-wide threshold is a separate gate.

### 3.1 Control gates (run first; stop if either fails)

- **G40-1 parity.** Recompute the four Experiment 24 Test 24B LRTs with `B=500`, `rng=20261225`, matching `run_real.py`. Pass if each `T` matches the published value within `1e-6` and each `p` matches within `1e-12` (same seed, same `B`).
- **G40-2 TOST parity.** Recompute the Experiment 36C-1 `t`-TOST on the 12 frozen differences: two one-sided `t` tests at `alpha=0.05` against `±0.030`, `p_tost = max(p_lower, p_upper)`. Pass if `p_tost` matches `0.006003842239283741` within `1e-9`.

### 3.2 Primary analyses

- **A. High-resolution LRT (`B=1,999`).** Recompute the same four ladders with `B=1999`. Seeds: `untied_50k` `c=0` → `202612300`; `untied_50k` `c=1` → `202612301`; `tied_8k` `c=0` → `202612310`; `tied_8k` `c=1` → `202612311`. Smallest attainable p-value is `1/2000 = 0.0005`, which can fall below `0.00125`.
- **B. Paired `c=1` versus `c=0` contrast.** For each arm, `Delta_T = T(c=1) - T(c=0)`, where `T` is the observed DM-1b statistic from `fit_one_and_two_term` (identical to `bootstrap_lr_test(...).T`). Null: parametric bootstrap from the fitted **one-term `c=0`** law, `B=1999` draws, seeds `202612400` (`untied_50k`) and `202612401` (`tied_8k`). Each draw uses the same simulated loss vector at both counts. One-sided p-value: `(1 + #{Delta_T* >= Delta_T_obs - 1e-12}) / (B+1)`. This asks whether the observed inflation of the second-term statistic under `c=1` exceeds the inflation produced when the true law is one-term at `c=0`.
- **C. Exact fresh-token TOST.** On the same 12 differences, exact sign-flip TOST enumerating all `2^12 = 4096` sign assignments:
  - lower one-sided test: signs on `d_i + 0.030`, p = fraction of assignments whose mean is `>=` the observed mean of `d_i + 0.030`
  - upper one-sided test: signs on `0.030 - d_i`, same rule
  - `p_exact = max(p_lower, p_upper)`
  Ties use `>=`. No continuity correction.

### 3.3 Paper-wide threshold

Experiment 39 froze `M=40` main-text entries, so `0.05/40 = 0.00125`. A result **clears paper-wide Holm** only if its Experiment 40 raw p-value is `< 0.00125`. Experiment 40 does not recompute Experiment 39's family; it reports this gate as a decision threshold with that source.

## 4. Hypotheses and decision rules

Primary family size `m=5`: two `c=1` high-`B` LRT p-values, two paired-contrast p-values, one exact TOST p-value. Holm–Bonferroni at `alpha=0.05` is applied inside this family. The two `c=0` high-`B` LRT p-values are controls, not members of the primary family.

- **H40-1 (high-`B` `c=1` LRT).** Both `c=1` `B=1999` p-values are `< 0.00125`. SUPPORTED only if both clear; otherwise NOT SUPPORTED, and each failing arm is named. The `c=0` arms must remain non-rejecting at `0.05`; if either `c=0` arm rejects at `0.05`, H40-1 is NOT SUPPORTED regardless of the `c=1` p-values.
- **H40-2 (paired contrast).** Both arms have Holm-adjusted paired-contrast p-values `< 0.05` inside the two-arm paired family (Holm `m=2` on the two paired p-values only). SUPPORTED only if both survive; otherwise NOT SUPPORTED.
- **H40-3 (exact TOST).** `p_exact < 0.00125`. SUPPORTED only if that inequality holds; otherwise NOT SUPPORTED. The original `t`-TOST is reported as a parity check, not as a second chance.

No other hypotheses. Negative and mixed outcomes are reported with the same prominence as positive ones. No post-hoc change of margin, `B`, seed, arm, or threshold.

## 5. Locked reporting rule

- Report every gate, every `T`, every p-value, both `Delta_T` values, the exact TOST components, and the Holm table for the `m=5` family.
- **Manuscript change, fixed now:** if H40-1 or H40-3 is SUPPORTED, add one Limitations sentence naming which previously failing claim now clears `0.00125` on the existing ladders, and state that widths above `113.5M` remain untested. If both fail, add one sentence that the existing-ladder re-test does not restore those claims. If H40-2 fails, the "manufactured second term" wording stays restricted to separate-test evidence. No other claim changes.
- The later GPU experiment (at least 4 widths above `113.5M`, `B>=1999`) remains the `#1` blocker unless H40-1, H40-2 and H40-3 are all SUPPORTED **and** a later wave still judges larger-scale confirmation unnecessary. Default: GPU confirmation remains required.

## 6. Tests and verification

- `test_exp40.py`: exact sign-flip TOST on a hand-computed `n=3` example; Holm on a hand example; `Delta_T` sign on a synthetic planted ladder.
- `verify_exp40.py`: recomputes `out/summary.json` from the frozen inputs and checks G40-1 / G40-2.

## 7. ICML 2027 p-hacking form answer (draft for this experiment)

> After a pre-registered paper-wide multiplicity audit, we re-tested two failing claims on the already-collected ladders under a plan frozen before computation (Experiment 40): a paired `c=1` versus `c=0` contrast, `B=1,999` likelihood-ratio tests that can attain `p < 0.00125`, and an exact sign-flip equivalence test. We report every pre-registered p-value, including failures. No new training data were generated for this re-test.

## 8. Ready-to-paste anonymous OSF / AsPredicted draft

- **Hypothesis:** On the existing E5 single-arm ladders, `c=1` produces a larger second-term LRT statistic than `c=0`; with `B=1,999` the `c=1` tests may or may not clear `p < 0.00125`; the `n=12` fresh-token equivalence may or may not clear that threshold under an exact sign-flip TOST.
- **Dependent variable:** LRT statistic `T`, paired `Delta_T`, exact TOST p-value.
- **Conditions:** two E5 arms × `{c=0, c=1}`; 12 frozen Experiment 36C-1 pairs.
- **Analyses:** parametric-bootstrap LRT; parametric paired contrast under the `c=0` one-term null; exact `2^12` TOST; Holm within the Experiment 40 family; paper-wide threshold `0.00125`.
- **Exclusions:** none. Both control gates must pass or the experiment is UNRESOLVED.
- **Sample size:** fixed by existing data (`10` widths × `2` arms; `12` paired endpoints). `B=1999`. No new data.
