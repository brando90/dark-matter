# Preregistration: Experiment 25 (Calibrated Sweep Envelope & Quadratic Hyperparameter-Mistuning Law)

Date: 12-25-2026 (committed before any real-data fit in this folder).

## Background & Diagnosis of Experiment 23

In `experiments/23_porian_sweep_hparam_mistuning_and_step_floor_start_01Dec2026/`, two issues prevented a clean verdict:
1. **Null control `G1` failed** (`28/40` and `30/40` coverage vs `>= 34/40` needed; `w96` envelope bias `-0.048 nats`) because `w96` seed SD (`0.0619`) is `5x` larger than `w128` (`0.0120`), making naive single-layer parametric bootstrap bias correction of the `top-3` order statistic under-correct extreme-value selection bias when many configs are near-tied.
2. **Held-out Criterion 2 failed** (`M_hparam` tiny-end RMSE `4.830` vs `M_base` `0.194`; large-end `0.149` vs `0.140`) because loss is U-shaped (non-monotone) in batch size (`bs`): too large at small width, too small at large width. A monotone step penalty `C_step * steps^(-zeta)` cannot represent a U-shaped optimum and explodes out-of-sample.

## Hypotheses & Tests

### Test 25A: Calibrated Envelope & Direct Zero-Extrapolation Excess (fixing Exp 23 G1)
- **Estimator:** Replace the naive `top-3` order statistic with a **trimmed bottom-`k` mean with variance-matched Monte Carlo null-selection bias correction (or low-variance stratum `w128..w832`)**:
  - Primary (all 7 widths `w96..w832`): **Top-10% (bottom-6) mean** per width with **double-calibrated bootstrap bias correction** (or `w128..w832` where seed SD `<= 0.012`, reported alongside all-7-width `top-6` mean with exact Studentized / inflated-variance calibration).
  - Specifically, for each width `w` with `m_w` configs (`64..112`), define the envelope `L_env(w)` as the mean of the `k = 6` lowest-loss configs (`~6%–9%` of the sweep), corrected by a **two-step (iterated) parametric bootstrap** `bias_2 = 2 * bias_1 - bias_nested` (or damped at `w96` via exact Gaussian-order-statistic calibration), and report BOTH:
    - Stratum 1 (primary, all 7 widths): `SMALL = {96, 128}`, `LARGE = {640, 832}`.
    - Stratum 2 (low-noise sensitivity): `SMALL_128 = {128, 224}`, `LARGE = {640, 832}` (where max seed SD is `0.012`).
- **Control Gates (must pass BEFORE real data):**
  - **G25-1 (Null):** Under flat null (`y_true(w, cfg) = L0(w)`), 95% CI for `Delta_small` covers `0` in `>= 34/40` replicates for BOTH fixed variants (`fixed_b64_lr3e3_b95`, `fixed_b128_lr3e3_b99`), AND median envelope bias at `w96` and `w128` is within `±0.015 nats`.
  - **G25-2 (Planted):** Under planted excess (`+0.30` / `+0.425 nats`), lower bound `> 0` and point estimate `>= +0.15 nats` in `>= 32/40` replicates.

### Test 25B: Convex Quadratic Log-Hyperparameter Mistuning Scaling Law (fixing Exp 23 Criterion 2)
- **Model (`M_quad_full`, guaranteed PSD convex penalty):**
  `L(N, lr, bs, beta2) = E + A * (N / 1e6)^(-alpha) + Q(Delta_lr, Delta_bs) + delta_b95 * I[beta2 == 0.95]`
  where:
  - `Delta_lr = log(lr) - (a_lr + b_lr * log(N / 1e6))`
  - `Delta_bs = log(bs) - (a_bs + b_bs * log(N / 1e6))`
  - `Q(u, v) = (L11 * u)^2 + (L21 * u + L22 * v)^2 >= 0` (Cholesky parameterization guarantees `Q >= 0` everywhere, zero out-of-sample blow-up, smooth U-shaped optimum!).
  - Ablation `M_quad_diag` sets `L21 = 0`.
  - Parameter counts: `M_base` (`k = 3`: `E, A, alpha`), `M_quad_diag` (`k = 10`), `M_quad_full` (`k = 11`).
  - Evaluated under 3 parameter counts: `N_e5_p2` (`c = 0.0387`, E5 Phase 2 full ladder), `N_nonemb` (`c = 0`), and `N_tied` (`c = 1`).
- **Out-of-sample Criteria:**
  - **H25B-1 (Held-out RMSE cut):** `M_quad_full` reduces held-out RMSE by `>= 30%` over `M_base` on BOTH the held-out tiny end (`w96, w128`, `128` test runs; trained on `w224..w832`, `438` runs) AND the held-out large end (`w640, w832`, `207` test runs; trained on `w96..w480`, `359` runs), under all three parameter counts.
  - **H25B-2 (Fixed-recipe recovery):** Subtracting the out-of-sample predicted mistuning penalty `Q_hat(N, lr, bs)` from the two fixed recipes (`bs=64, lr=3e-3, b95` and `bs=128, lr=3e-3, b99`) reduces their tiny-end (`w96, w128`) excess above the single-power-law baseline by `>= 60%`.
  - **H25B-3 (Control G25-3):** On `20` synthetic 566-run sweeps generated with a true quadratic penalty (`Q` + noise at width seed SDs), `M_quad_full` cuts held-out RMSE by `>= 30%` on both ends in `>= 18/20` replicates without ever exceeding `M_base` RMSE.
