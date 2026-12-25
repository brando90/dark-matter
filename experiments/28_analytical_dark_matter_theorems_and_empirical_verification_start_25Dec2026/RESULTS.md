# Experiment 28 Results: Analytical Dark-Matter Theorems (Theorems 1–3), Machine-Checked Proofs (SymPy + Lean 4), and Empirical Verification

- **Date:** 2026-12-25
- **Preregistration:** [PREREG.md](PREREG.md)
- **Symbolic verification (SymPy):** [verify_theorems_sympy.py](verify_theorems_sympy.py)
- **Formal verification (Lean 4, zero `sorry`):** [Theorems.lean](Theorems.lean)
- **Empirical verification:** [verify_theorems_empirical.py](verify_theorems_empirical.py) | **Output:** [out/empirical_verification.json](out/empirical_verification.json)

## 1. Machine-Checked Proofs (SymPy + Lean 4)

- **SymPy (`verify_theorems_sympy.py`):** **3/3 PASS** for arbitrary continuous real exponents $\alpha, \gamma, \eta > 0$:
  - **Theorem 1:** Verified $N_0 = N_c(1 - y - (\eta-1)y^2 + O(y^3))$ where $y = c\kappa_V N_c^{-\eta}$, yielding exact expansion
    $$L(N_0(N_c)) = E + A N_c^{-\alpha} + \alpha A c \kappa_V N_c^{-(\alpha+\eta)} + \frac{\alpha(\alpha+2\eta-1)}{2} A(c\kappa_V)^2 N_c^{-(\alpha+2\eta)} + O(N_c^{-(\alpha+3\eta)}),$$
    and global strict positivity $\partial/\partial c [A(N_0^{-\alpha} - N_c^{-\alpha})] > 0$. (SymPy caught the exact sign of $+2\eta - 1$ in the second-order remainder prior to empirical testing.)
  - **Theorem 2:** Verified $\partial \Delta_V / \partial N_0 < 0$, exact log-log slope $-\alpha$, and exact width-growing effective weight $\hat{c}_{\text{eff}}(N_0) = \frac{A_{V_1}-A_{V_2}}{\alpha A_{V_2}(\kappa_{V_2}-\kappa_{V_1})} N_0^{+\eta}$ with $\partial \hat{c}_{\text{eff}} / \partial N_0 > 0$.
  - **Theorem 3:** Verified $\partial(D/N_0)/\partial N_0 < 0$, global negativity $\Delta_{\text{ot}}(N_0) < 0$, and strict monotonicity $\partial \Delta_{\text{ot}} / \partial N_0 > 0$ (strongest negative shift at smallest $N_0$).
- **Lean 4 (`Theorems.lean`):** **6/6 theorems compiled cleanly (`lean Theorems.lean`, exit code `0`, zero `sorry`, zero external dependencies)** verifying the exact algebraic and order-theoretic structural theorems over cleared-denominator positive integer/rational forms: `theorem1_spurious_excess_pos`, `theorem1_binomial_linear_lower_bound`, `theorem2_delta_v_strict_decay`, `theorem2_no_constant_c`, `theorem3_overtraining_ratio_strict_decay`, and `theorem3_negative_overtraining_shift`.

## 2. Quantitative Empirical Verification (`4/4` Preregistered Criteria PASS)

| Criterion | Metric | Predicted / Threshold | Observed Value | Status |
|---|---|---:|---:|---|
| **`E28-1`** (Scaling exponent $\eta$) | E5 `N_emb / N_nonemb` vs `N_nonemb` | $\eta = 2/3 = 0.6667 \pm 0.08$ | **$\hat{\eta} = 0.6330$** ($R^2 = 0.9993$) | **PASS** |
| **`E28-1`** (Scaling exponent $\eta$) | Porian `N_emb / N_nonemb` vs `N_nonemb` | $\eta = 2/3 = 0.6667 \pm 0.08$ | **$\hat{\eta} = 0.6454$** ($R^2 = 0.9992$) | **PASS** |
| **`E28-2`** (Theorem 1) | Porian `owt2` / `rw` $T_{\text{obs}}(c)$ vs analytical RMS excess | Spearman $\rho > 0.95$ | **$\rho = 1.000$** (`0.30 -> 29.92` / `0.12 -> 31.11`) | **PASS** |
| **`E28-2`** (Theorem 1) | E5 single-arm `untied-50k` / `tied-8k` $T_{\text{obs}}(c=1) > T_{\text{obs}}(c=0)$ | $T(c=1) > T(c=0)$ | **`5.78 > 0.00`** ($p=0.0459$) / **`7.08 > 0.00`** ($p=0.0100$) | **PASS** |
| **`E28-3`** (Theorem 2) | E5 $\log \Delta_V(w)$ vs $\log N_0(w)$ (`cool@20` / `const@20`) | $R^2 > 0.95$, slope $< 0$ | **$R^2 = 0.9576$** (slope `-0.3028`) / **$R^2 = 0.9682$** (`-0.3028`) | **PASS** |
| **`E28-3`** (Theorem 2) | E5 per-width $\hat{c}_{\text{eff}}(w)$ growth (`w128 -> w704`, `cool@20`) | Spearman $\rho > 0.90$ | **`0.0827 -> 0.3542`** (**4.28x**, $\rho = +0.9636$, $p = 7.3\times 10^{-6}$) | **PASS** |
| **`E28-4`** (Theorem 3) | E5 `untied-50k` closed-form $\Delta_{\text{ot}}(w)$ vs observed 1D reverse resid | Shift $< 0$, 2D reduces $|\text{resid}|$ | Predicted **`-0.3773 nats`** raw; 1D resid **`-0.0644`** $\to$ 2D **`+0.0090`** | **PASS** |
