# Preregistration: Experiment 26 (Scale-Robust LRT, Phase-2 Cross-Corpus Wild-Cluster Sensitivity, and RL Hypothesis 6)

Date: 12-25-2026 (committed before any real-data fit in this folder).

## Part 26A: Scale-Robust Log-Scale & Wild-Bootstrap LRT (fixing Exp 17 multiplicative-noise over-rejection)
- **Benchmark:** Exact Exp 17 setup (`600` additive-noise null ladders: `200` each across loss ranges `[2, 3.4]`, `[2, 5.5]`, `[2, 10]`; `600` log-normal multiplicative-noise null ladders at relative SD `0.005` across the same 3 loss ranges; plus `40` strong and `40` weak planted two-term alternatives).
- **Candidate calibrators (compared against existing `additive` parametric bootstrap in `py_src/two_term_lrt.py`):**
  1. `additive` (current default): fit on `L`, bootstrap `mu_1 + sig * eps`.
  2. `log_param` (log-scale parametric bootstrap): fit `log L` or multiplicative residual `mu_1 * exp(sig_log * eps)` where `sig_log = std(log(L / mu_1))`.
  3. `wild_rademacher` (heteroscedastic Rademacher/normal wild bootstrap): fit on `L`, resample `mu_1 + r_1 * w_i` with `w_i ~ N(0, 1)` (automatically adapts to BOTH constant-variance additive noise AND heteroscedastic multiplicative noise!).
- **Gate G26-A:** A candidate calibrator is promoted as an opt-in mode in `py_src/two_term_lrt.py` iff pooled null rejection is inside `[0.025, 0.075]` on BOTH additive (`600` ladders) AND multiplicative (`600` ladders) null banks, with worst-cell rejection `<= 0.095`, while retaining `>= 36/40` detection on the strong planted alternative.

## Part 26B: Phase-2 `c` Sensitivity, Whole-Width Wild-Cluster Bootstrap, and Physical `E >= E_min` Bound
- **Corpora:** Porian `rw` & `owt2` (`TS`, `65` points, `16` widths; `BC`, `59` runs, `16` widths) and clean Chinchilla (`234` runs with `D/N >= 1`).
- **Grid:** `c in {0.0, 0.0166, 0.0387, 0.0607, 1.0}` (spanning non-embedding, E5 Phase 1, E5 Phase 2, upper 95% CI, and tied).
- **Whole-width wild-cluster bootstrap (fixing Exp 21 Caveat #2):** For the nested joint-law LRT (`M1_joint` vs `M2_joint` with fast `N` term), multiply the entire residual vector of each width `w` by a single shared Mammen/Rademacher/Gaussian cluster weight `w_g` (`B = 200` draws), preserving arbitrary within-width trajectory correlation along `D` (both intercept and slope!).
- **Physical floor sensitivity:** Report `E >= 0` (unbounded) alongside `E >= 1.0` (physical floor) to check whether Exp 21's `E = 0` boundary artifact on `TS e5_c` changes any detection verdict.
- **Control Gate G26-B:** On `20` synthetic Porian-`owt2`-TS null replicates with strong within-width trajectory correlation (`rho = 0.8` AR(1) along `D`), wild-cluster bootstrap keeps false rejections `<= 4/20` while detecting a `+0.30 nat` planted fast term in `>= 16/20`.

## Part 26C: Hypothesis 6 (RL Scaling) / Anarres `#122` Stage 1 CPU Test
- **Data (read-only):** `~/anarres/experiments/mathematics/environment-utility/results/g1/{1p7b_4b_curves.csv, 8b_curves.csv, 14b_curves.csv}` (`32` controlled Qwen3 Base RL trajectories: `4` scales `1.7B, 4B, 8B, 14B` × `4` quadrants `HH, HL, LH, LL` × `6` steps `{16, 32, 48, 64, 96, 128}` × `2` seeds).
- **Protocol:**
  1. Fit on `1.7B, 4B, 8B` ONLY (`14B` strictly held out):
     - **Model RL-1 (1-term error power law):** `err(N, env, step) = 1 - pass@1 = E_env + A_env * N^(-alpha) + G_env * step^(-gamma)` (and N-only final-step `step = 128` 1-term vs 2-term power law).
     - **Model RL-2 (2-term N power law):** add fast term `B * N^(-beta)` (`beta > alpha`).
     - **Baseline comparator:** Anarres's frozen `(rho, H)` predictor (`2.29` pp held-out `14B` RMSE, `77.8%` pairwise rank accuracy, `0.29` pp mean allocation regret across the 3 evaluation budgets).
  2. **Predictions:** Because `1.7B, 4B, 8B` provides only `3` distinct model sizes for training (under-identified for a 5-parameter 2-term N law), test BOTH:
     - Scale-only extrapolation (`1.7B, 4B, 8B` -> `14B` across all 4 environments × 6 steps = `24` held-out cell-step targets) for `1-term` N-only and additive joint `(N, step)` power laws, and
     - Within-scale RL step-compute scaling (`6` steps -> `1-term` vs `2-term` in step compute; note `6 < MIN_POINTS_LRT = 7`, so check if pooling across 4 environments gives enough degrees of freedom, and report honestly whether a 2-term N law is identifiable on a 3-scale RL ladder!).
  3. **Decision criterion (Anarres `#122` Stage 2 RFC gate):** Recommend RFC promotion of `dark-matter` RL scaling into Anarres `packages/` ONLY if the pure `(N, step)` power-law predictor matches or beats Anarres's `(rho, H)` `2.29`-pp RMSE and `0.29`-pp regret on held-out `14B` without peeking.
