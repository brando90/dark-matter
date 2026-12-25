# Experiment 28 Preregistration: Analytical Dark-Matter Theorems (Theorems 1–3), Machine-Checked Proofs (SymPy + Lean 4), and Quantitative Empirical Verification

- **Date:** 2026-12-25 (preregistered before running empirical verification scripts)
- **Repository:** `brando90/dark-matter`

## 1. Theoretical Claims to Prove and Verify

We formalize three exact analytical mechanisms explaining all observed "dark matter" (small-$N$ higher-order curvature) artifacts in neural scaling laws:

1. **Theorem 1 (Spurious Dark Matter from Embedding Counting):**
   Let true loss obey a single-term power law in non-embedding parameters $N_0 > 0$:
   $$L(N_0) = E + A N_0^{-\alpha} \qquad (A, \alpha > 0),$$
   and let embedding parameters scale as $N_{\text{emb}}(N_0) = \kappa_V N_0^{1-\eta}$ ($\kappa_V > 0$, $\eta \in (0, 1)$, with $\eta = 2/3$ for constant-aspect-ratio transformers where $d \propto w \implies N_0 \propto w^3$ and $N_{\text{emb}} \propto V w \propto V N_0^{1/3}$). Re-expressing $L$ in terms of $N_c = N_0 + c N_{\text{emb}}$ ($c > 0$) yields:
   - **Global strict positivity:** $L(N_0(N_c)) > E + A N_c^{-\alpha}$ for all $N_0 > 0, c > 0$.
   - **Asymptotic expansion (for $x = c\kappa_V N_0^{-\eta} < 1$):**
     $$L(N_0(N_c)) = E + A N_c^{-\alpha} + \underbrace{\alpha A c \kappa_V}_{B_{\text{fake}}(c) > 0} N_c^{-(\alpha + \eta)} + \frac{\alpha(\alpha + 2\eta - 1)}{2} A (c\kappa_V)^2 N_c^{-(\alpha + 2\eta)} + O\left(N_c^{-(\alpha + 3\eta)}\right).$$
   Thus counting embeddings ($c > 0$) provably manufactures a strictly positive fast second power-law term of exponent $\beta_{\text{fake}} = \alpha + \eta \approx \alpha + 2/3$ whose amplitude scales linearly in $c$ and $V$.

2. **Theorem 2 (Cross-Vocabulary Tokenization Artifact & Impossibility of a Constant $c$):**
   Suppose two vocabularies $V_1 < V_2$ share irreducible entropy $E$ in common reference units (nats per reference token or byte) and obey $L_V(N_0) = E + A_V N_0^{-\alpha}$ with $A_{V_1} > A_{V_2} > 0$. Then:
   - The per-width loss gap $\Delta_V(w) := L_{V_1}(N_0(w)) - L_{V_2}(N_0(w)) = (A_{V_1} - A_{V_2}) N_0(w)^{-\alpha}$ is strictly positive and strictly decreasing in $w$ with log-log slope $-\alpha$.
   - Conversely, any single-amplitude embedding-count model $M_1(c): E + A (N_0 + c N_{\text{emb}}(V))^{-\alpha}$ predicts a leading gap $\alpha A c (\kappa_{V_2} - \kappa_{V_1}) N_0^{-(\alpha + \eta)}$ decaying at rate $-(\alpha + \eta)$. Matching the true gap therefore requires a width-growing effective weight
     $$\hat{c}_{\text{eff}}(w) \sim \frac{A_{V_1} - A_{V_2}}{\alpha A_{V_2}(\kappa_{V_2} - \kappa_{V_1})} N_0(w)^{+\eta} \propto w^{3\eta},$$
     so **no constant $c$ can fit both small and large widths whenever $\eta > 0$**.

3. **Theorem 3 (Overtraining-Gradient Sign Inversion Under Reference-Count Token Budgets):**
   Suppose true loss obeys the additive joint law $L(N_0, D) = E + A N_0^{-\alpha} + G D^{-\gamma}$ ($A, G, \alpha, \gamma > 0$), and an experiment fixes the token budget to $D(w) = r N_{\text{ref}}(w) = r(N_0 + \kappa_{\text{ref}} N_0^{1-\eta})$ ($r > 0, \kappa_{\text{ref}} > 0$). Then:
   - The effective body overtraining ratio $D(w)/N_0(w) = r(1 + \kappa_{\text{ref}} N_0^{-\eta})$ is strictly decreasing in $w$.
   - Relative to the large-$N_0$ matched-$D/N_0$ asymptote $L_{\text{asymp}}(N_0) = E + A N_0^{-\alpha} + G (r N_0)^{-\gamma}$, every finite width has a strictly negative shift:
     $$\Delta_{\text{ot}}(w) := L(N_0(w), D(w)) - L_{\text{asymp}}(N_0(w)) = G r^{-\gamma} N_0(w)^{-\gamma}\left[(1 + \kappa_{\text{ref}} N_0(w)^{-\eta})^{-\gamma} - 1\right] < 0,$$
     whose magnitude grows strictly as $N_0 \to 0$. Extrapolating a large-$N_0$ 1D $N_0$-only fit downward to small widths therefore provably yields strictly negative residuals.

## 2. Machine-Verification Criteria

- **SymPy (`verify_theorems_sympy.py`):** Must symbolically verify all three theorems for arbitrary real exponents $\alpha, \gamma, \eta > 0$ (exact Taylor series to order $O(x^3)$, exact remainder coefficient $\alpha(\alpha+1-2\eta)/2$, exact monotonicity signs, and exact $\hat{c}_{\text{eff}}(w) \propto N_0^{+\eta}$ scaling) with `0` failed assertions.
- **Lean 4 (`Theorems.lean`):** Must compile cleanly (`lean Theorems.lean`, exit code `0`, **zero `sorry`**) verifying the exact algebraic and order-theoretic structural theorems (strict positivity of excess, binomial leading coefficient $k c E$, strict decay of $\Delta_V$, impossibility of constant $c$ across two scales, strict decay of $D/N_0$, and strict negativity of the overtraining shift).

## 3. Preregistered Empirical Verification Criteria (`verify_theorems_empirical.py`)

- **`E28-1` (Empirical $\eta$ vs $2/3$):** On both E5 (`w128..w704`) and Porian (`w96..w832`), the log-log slope of $N_{\text{emb}}/N_{\text{nonemb}}$ vs $N_{\text{nonemb}}$ is within $\pm 0.08$ of $-\eta = -2/3$ ($R^2 > 0.99$).
- **`E28-2` (Theorem 1 quantitative prediction):** On E5 (`untied-50k`, `cool@20`) and Porian (`owt2`, `rw`), the analytical excess amplitude $\Delta L_{\text{excess}}(c) = \text{RMS}_w[A(N_0^{-\alpha} - N_c^{-\alpha})]$ correlates monotonically ($\rho > 0.95$) with the measured LRT statistic $T_{\text{obs}}(c)$ across $c \in [0, 1]$.
- **`E28-3` (Theorem 2 quantitative prediction):** On E5 (`8k` vs `50k`), $\log \Delta_V(w)$ vs $\log N_0(w)$ has $R^2 > 0.95$ with negative slope $-\hat{\alpha}_\Delta$ matching the body scaling exponent, and the empirical per-width $\hat{c}_{\text{eff}}(w)$ grows strictly with width (Spearman $\rho > 0.90$).
- **`E28-4` (Theorem 3 quantitative prediction):** Using Experiment 24's fitted joint $(G, \gamma)$ on E5 (`untied-50k`, `cool@20`), Theorem 3's closed-form overtraining shift $\Delta_{\text{ot}}(w)$ predicts a strictly negative small-width shift of the same sign and order of magnitude as E5's measured reverse-ladder residual (`P3 = -0.082 nats`).
