# Experiment 28 Results: Analytical Dark-Matter Theorems (Theorems 1–3), Symbolic (SymPy) & Elementary Lean 4 Verification, and Quantitative Empirical Checks

- **Date:** 2026-12-25 (updated with QA-verified exact nonlinear `brentq` root solve, `M_AV(c=0)` vs `M_AV(c free)`, exact permutation p-values, and explicit `D_SCALE` reconstruction check)
- **Preregistration:** [PREREG.md](PREREG.md)
- **Symbolic verification (SymPy, continuous real exponents):** [verify_theorems_sympy.py](verify_theorems_sympy.py)
- **Elementary order lemmas (Lean 4, integer exponents, zero `sorry`):** [Theorems.lean](Theorems.lean)
- **Empirical consistency checks:** [verify_theorems_empirical.py](verify_theorems_empirical.py) | **Output:** [out/empirical_verification.json](out/empirical_verification.json)

## 1. Symbolic Verification (SymPy) and Elementary Lean 4 Scope

- **SymPy (`verify_theorems_sympy.py`):** **3/3 PASS** for arbitrary continuous real exponents $\alpha, \gamma, \eta > 0$:
  - **Theorem 1:** Verified $N_0 = N_c(1 - y - (\eta-1)y^2 + O(y^3))$ where $y = c\kappa_V N_c^{-\eta}$, yielding exact asymptotic expansion
    $$L(N_0(N_c)) = E + A N_c^{-\alpha} + \alpha A c \kappa_V N_c^{-(\alpha+\eta)} + \frac{\alpha(\alpha+2\eta-1)}{2} A(c\kappa_V)^2 N_c^{-(\alpha+2\eta)} + O(N_c^{-(\alpha+3\eta)}),$$
    and global strict positivity $\partial/\partial c [A(N_0^{-\alpha} - N_c^{-\alpha})] > 0$.
  - **Theorem 2:** Verified $\partial \Delta_V / \partial N_0 < 0$ (log-log slope $-\alpha$), exact global limits $\lim_{x \to 0^+} g(x) = \lim_{x \to \infty} g(x) = 0$ for the hump-shaped normalized $M_1(c)$ gap $g(x) = (1+c\kappa_{V_1}x)^{-\alpha} - (1+c\kappa_{V_2}x)^{-\alpha}$ (so no constant $c$ can match a constant positive ratio $(A_{V_1}-A_{V_2})/A_{V_2}$ globally or across the large-$N_0$ asymptote), and leading-order asymptotic weight $\hat{c}_{\text{eff}}(N_0) \sim \frac{A_{V_1}-A_{V_2}}{\alpha A_{V_2}(\kappa_{V_2}-\kappa_{V_1})} N_0^{+\eta}$ with $\partial \hat{c}_{\text{eff}}/\partial N_0 > 0$.
  - **Theorem 3:** Verified $\partial(D/N_0)/\partial N_0 < 0$, exact algebraic identity $\Delta_{\text{ot}} = -G r^{-\gamma} N_0^{-\gamma}[1 - (1+\kappa_{\text{ref}} N_0^{-\eta})^{-\gamma}] < 0$ globally, and strict monotonicity $\partial \Delta_{\text{ot}}/\partial N_0 > 0$.
- **Lean 4 (`Theorems.lean`):** **5/5 elementary cleared-denominator integer-exponent monotonicity lemmas compiled cleanly (`lean Theorems.lean`, exit code `0`, zero `sorry`, explicit positivity preconditions)**. Explicitly scoped as elementary `Nat` order lemmas (the continuous real-exponent $\alpha, \gamma, \eta \in (0, 1)$ series and global limits are checked symbolically in SymPy, not Lean 4).

## 2. Quantitative Empirical Consistency Checks (`4/4` PASS)

| Check | Metric | Observed Value | Status |
|---|---|---:|---|
| **`E28-1`** (Architectural $\eta$ arithmetic) | E5 / Porian `N_emb / N_nonemb` vs `N_nonemb` | **$\hat{\eta} = 0.6330$** ($R^2 = 0.9993$) / **$0.6454$** ($R^2 = 0.9992$) vs $2/3$ | **PASS** |
| **`E28-2`** (Theorem 1 monotonicity) | Porian `owt2` / `rw` $T_{\text{obs}}(c)$ across $c \in [0, 1]$; E5 single-arm $c=0 \to 1$ | Monotone (`0.30 -> 29.92`, `0.12 -> 31.11`); E5 `0.00 -> 5.78` ($p=0.0459$) & `0.00 -> 7.08` ($p=0.0100$) | **PASS** |
| **`E28-3`** (Theorem 2 exact nonlinear `c_eff` & controlling `M_AV` BIC) | E5 $\Delta_V(w)$ (`cool@20` / `const@20`); exact `brentq` $\hat{c}_{\text{eff}}(w)$; `M_AV(c=0)` vs `M_AV(c free)` | `const@20` $R^2 = 0.9684$, exact perm $p = 5.51\times 10^{-7}$; exact $\hat{c}_{\text{eff}}(w)$ grows **`4.90x`** (`cool@20`, $\rho=0.9879$) / **`4.11x`** (`const@20`, $\rho=0.9758$); **`M_AV(c=0)` beats `M_AV(c=0.005)` by $\Delta\text{BIC} = +3.01$ (`cool@20`) / $+3.47$ (`const@20`)** | **PASS** |
| **`E28-4`** (Theorem 3 shift + explicit `D_SCALE=1e9` check) | Runtime reconstruction `recon_rmse`; raw $\Delta_{\text{ot}}(w)$ vs observed 1D $\to$ 2D reverse resid | **`recon_rmse = 0.0169 nats`**; predicted raw shift **`-0.3773 nats`**; observed 1D resid **`-0.0644`** $\to$ 2D **`+0.0090`** | **PASS** |
