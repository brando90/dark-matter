# Preregistration: Experiment 24 (Full E5 Ladder `D / N_nonemb` and Cross-Vocab Deconfounding)

Date: 12-25-2026 (committed before any real-data fit in this folder).

## Motivation

In `experiments/11_e5_embedding_ladder_runs/results.md`, E5 Phase 1 + Phase 2 (`102` runs, `w128..w704`) gave an `undetermined` verdict:
1. The pooled 1D `M1` embedding weight `c` shifted from `0.0166` (Phase 1, `w128..w320`) to `0.0387` (Combined, `w128..w704`) to `0.1598` (Phase 2 `P3`, `w384..w704`).
2. `P3` reverse extrapolation gave mean residual `-0.082 nats` (`const@20`, small models *below* the large-body curve — opposite sign to excess-loss dark matter).
3. `experiments/22_e5_phase1_multibudget_cooldown_c_invariance_start_01Dec2026/` (run before Phase 2 landed) found per-width `c_w` falling from `+0.011` (`w128`) to `-0.076` (`w320`) on `const@20`, with `M1` residuals `~6x` seed noise.

Meanwhile, E5 budgeted training data in bytes via `D_bytes = 20 * N_ref * bpt_ref` where `N_ref` is the `50k`-tied count, creating a `6.5x` overtraining gradient in tokens per non-embedding parameter (`D_ref_tok / N_nonemb` falls from `143` at `w128` to `26.3` at `w704`; `D_native_tok / N_nonemb` up to `170` for `bpe8k` at `w128`).

## Hypotheses & Tests

### Test 24A: Full 10-width additive joint `(N_eff, D)` law (`D / N_nonemb` confound)
- **Model (additive Chinchilla form, never multiplicative):**
  `L(w, V, t, D) = E_V + A * ((N_nonemb + c * N_emb) / 1e6)^(-alpha) + G * (D_ref / 1e9)^(-gamma)`
  where `D_ref = bytes / bpt_ref` (byte-matched reference tokens across vocabularies; sensitivity also reported with native `tokens`), `E_V >= 0`, `A >= 0`, `G >= 0`, `alpha, gamma in [0.02, 2.0]`, `c in [0, 3]`.
- **Surfaces:**
  - Primary: Full 10-width annealed surface `cool@{5, 10, 20}` (`120` cells: `30` Phase-1 cells × `3` budgets + `10` Phase-2 cells × `3` budgets).
  - Replication: Full 10-width constant-LR surface `const@{2.5, 5, 10, 20}` (`160` cells) and `const@{5, 10, 20}` (`120` cells).
- **Predictions & Decision Criteria:**
  - **H24A-1 (Reverse-ladder P3 sign fix):** Fitting the additive joint `(N_eff, D)` law on Phase 2 (`w384..w704`, `30` cool cells) and predicting Phase 1 `cool@20` (`20` cells in `8k` and `50k`) reduces `|mean_resid|` relative to the 1D `N`-only `P3` baseline (`-0.0487` cool / `-0.0825` const) or eliminates the negative overtraining bias (moving `mean_resid` toward `0`, within `±0.05 nats`).
  - **H24A-2 (Phase 1 vs Combined `c` reconciliation):** Under the joint `(N_eff, D)` law, `c` on Phase 1 (`90` cool cells) and Combined (`120` cool cells) stay consistent (overlapping 95% profile sets) and remain `< 0.10`.
  - **H24A-3 (Two-term fast `N` test at real residual SD — closing Exp 22 Next Step #3):** Test `M1_joint` vs `M2_joint` (+ fast term `B * N_eff^(-beta)`, `beta > alpha`) on the `120`-point annealed surface with parametric bootstrap (`B = 300` real, `B = 200` controls) and check planted `+0.15 nat` power at BOTH seed SD (`0.006`) AND real residual SD (`0.0377`).

### Test 24B: Single-arm 10-width ladders (zero cross-vocabulary confounding)
- Fit `untied-50k` alone (`10` widths `w128..w704`) and `tied-8k` alone (`10` widths `w128..w704`) on both `cool@20` (`10` points each) and `cool@{5,10,20}` (`30` points each, joint `(N, D)`):
  - Compare `N_nonemb` (`c=0`), `N_total` (`c=1`), and joint `(N_nonemb, D)` on:
    (i) Forward extrapolation: fit Phase 1 (`w128..w320`), predict Phase 2 (`w384..w704`) RMSE and mean residual.
    (ii) Reverse extrapolation: fit Phase 2 (`w384..w704`), predict Phase 1 (`w128..w320`) RMSE and mean residual.
    (iii) Two-term vs one-term calibrated bootstrap LRT (`py_src.two_term_lrt.lr_test`, `B = 500`) on each 10-point single-arm ladder.

### Test 24C: Cross-vocabulary scale-dependent gap vs. true embedding weight `c` & body-curvature-free `c_w`
- **C1 (Cross-vocab gap across all 10 widths):** Compute `Delta_V(w) = L(tied-8k, w) - L(untied-50k, w)` for all 10 widths (`w128..w704`) on `const@20` and `cool@20`; test monotone decay with Spearman rank correlation.
- **C2 (`M1(c)` vs `M_AV(c=0)` comparator):** Compare on all 40 combined points (`const@20` and `cool@20`) and all 120 annealed points:
  - `M1(c)`: `E_V + A * (N_nonemb + c * N_emb)^(-alpha)` (`k = 6` on 1D: 3 `E_V`, `A`, `alpha`, `c`).
  - `M_AV(c=0)`: `E_V + A_V * N_nonemb^(-alpha)` (`k = 7` on 1D: 3 `E_V`, 3 `A_V`, `alpha`; zero embedding weight!).
  - `M_AV_joint(c=0)`: `E_V + A_V * N_nonemb^(-alpha) + G * D_ref^(-gamma)` vs `M1_joint(c)` (`k = 9` vs `k = 8`).
  - Evaluate in-sample RSS, BIC, and strict leave-one-width-out cross-validation (10-fold LOWO-CV) RMSE!
- **C3 (Body-curvature-free per-width `c_w` across all 10 widths — closing Exp 22 Next Steps #1 and #2):**
  - Replace the single power-law body curve in Exp 22 Check 2 with a **width-free baseline** `mu_w` (one intercept per body width `w`, absorbing 100% of any body-scaling curvature!), and test within-width embedding effect:
    - Phase 1 (`w128..w320`, 6 arms per width): within-width `tied` vs `untied` (`c_tie(w)`) and cross-vocab residual slope, free of body curvature.
    - Full ladder (`w128..w704`): fit `L(w, V, t) = mu_w + E_V + s_w * c_w * N_emb` where `s_w = dL/dN_nonemb` is the local body slope, testing whether `c_w` still turns negative at `w320` and `w384..w704` once body curvature is removed!

## Synthetic Control Gates (must run BEFORE real data)
1. **G24-1 (Joint recovery):** On `20` synthetic `120`-point E5-design replicates with true `c = 0.04, E_V, A, alpha = 0.25, G, gamma = 0.30` and noise `sd = 0.006`, median `|c_hat - 0.04| <= 0.015` and 95% profile set covers `0.04` in `>= 17/20`.
2. **G24-2 (Joint null & planted fast-N at seed SD `0.006` and real residual SD `0.0377`):**
   - Null (`B = 0`, `20` reps, `B_boot = 200`): false detections `<= 4/20` at both SDs.
   - Planted (`+0.15 nat` at `w128`, `20` reps): report exact detection rate at `sd = 0.006` (gate `>= 16/20`) and at `sd = 0.0377` (diagnostic power measurement per Exp 22 Next Step #3).
3. **G24-3 (Model selection `M1(c)` vs `M_AV(c=0)` discrimination):** On `10` synthetic replicates generated from `M1(c=0.05)` and `10` generated from `M_AV(c=0, A_8k != A_50k)`, LOWO-CV correctly picks the generating model in `>= 8/10` each.
