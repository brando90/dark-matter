# Experiment 32 Preregistration: Exact Unanchored Neyman--Pearson Test-Inversion Equivalence Bounds and Untruncated Continuous Bootstrap CIs on $c$

- **Date:** 2026-12-27 (preregistered prior to running any real-data fits)
- **Repository:** `brando90/dark-matter`
- **Motivation:** Round-3 dual-family QA (`claude_icml_r3_rescore.md` and `agy_exp30_31_qa.md`) identified three specific methodological limitations in Experiment 30:
  1. Experiment 30's $\mathrm{UCL}_{95}$ anchored $\alpha \ge 0.7\hat{\alpha}_1$ using the 1-term null fit $\hat{\alpha}_1$ and used a percentile bootstrap at the $B = 0$ boundary (where `G30-1`'s `ucl95 >= 0` check was tautological).
  2. Experiment 30 did not test Type-I error directly **at the equivalence margin itself** ($\Delta_{\text{true}} = 0.05$ nats) or at E5's real residual SD (`0.0377` nats).
  3. Experiment 30B searched $c$ on a discrete `0.005` grid capped at `0.15` with $B=200$ and unscaled residuals.

## 1. Preregistered Protocol

### Part 32A: Exact Unanchored Neyman--Pearson Test-Inversion Equivalence Bounds
- **Preregistered equivalence margins:** $\Delta_{\text{margin}} = 0.05$ nats (primary), $0.10$ nats (secondary) at $N_{\min}$.
- **Fixed physical fast-excess grid (ZERO null-derived $\hat{\alpha}_1$ anchor):** $\delta \in \{0.35, 0.50, 0.67, 1.00\}$ (covering slow-excess $\delta=0.35$ through Theorem 1's $\eta = 2/3 \approx 0.67$ and steep $\delta = 1.00$), with unconstrained $\alpha \in [0.02, 1.5]$.
- **Constrained null hypothesis $H_0(\Delta_0)$:** $\Delta L_{\text{fast}}(N_{\min}) = \Delta_0$ at fixed $\delta$, fitted by minimizing
  $$\mathrm{RSS}(\Delta_0) = \min_{\alpha \in [0.02, 1.5],\, E \ge E_{\min},\, A \ge 0\, (,\, G \ge 0,\, \gamma \in [0.02, 1.5])} \left\| y - \Delta_0 (N / N_{\min})^{-(\alpha+\delta)} - \big(E + A N^{-\alpha} (+ G D^{-\gamma})\big) \right\|_2^2.$$
  Because $\Delta_0$ is fixed at a small candidate value, $A=0$ slow-slope label-switching is mathematically prevented without any $\hat{\alpha}_1$ anchor.
- **One-sided profile LRT statistic:** $T(\Delta_0) = n \ln(\mathrm{RSS}(\Delta_0) / \mathrm{RSS}_{\text{free}}) \cdot \mathbf{1}[\hat{\Delta}_{\text{free}} < \Delta_0]$.
- **Calibration:** $p(\Delta_0)$ computed via $B = 250$ whole-width Rademacher wild-cluster (Porian TS) or residual wild (Chinchilla / E5 / Exp 29) bootstrap resamples generated directly under $H_0(\Delta_0)$ with DOF-scaled residuals.
- **Exact 95% test-inversion upper bound:** $\Delta_{\text{inv},95}(\delta) = \inf \{ \Delta_0 \in \{0.00, 0.01, \dots, 0.50\} : p(\Delta_0) < 0.05 \}$.
- **Non-tautological Control Gate `G32-1` (verified BEFORE real data, $30$ replicates each at $\delta = 0.67$):**
  1. **Exact-margin Type-I error ($\Delta_{\text{true}} = 0.05$ nats, $\mathrm{SD} = 0.015$):** falsely declaring equivalence ($p(0.05) < 0.05$) in $\le 4/30$ replicates.
  2. **Exact-margin Type-I error at real E5 SD ($\Delta_{\text{true}} = 0.05$ nats, $\mathrm{SD} = 0.0377$):** falsely declaring equivalence ($p(0.05) < 0.05$) in $\le 4/30$ replicates.
  3. **Planted coverage ($\Delta_{\text{true}} = 0.08$ nats, $\mathrm{SD} = 0.015$):** $p(0.08) \ge 0.05$ (i.e., $\Delta_{\text{inv},95} \ge 0.08$) in $\ge 26/30$ replicates.
  4. **Equivalence power ($\Delta_{\text{true}} = 0.00$ nats, $\mathrm{SD} = 0.015$):** correctly declaring equivalence ($p(0.05) < 0.05$) in $\ge 24/30$ replicates.

### Part 32B: Untruncated Continuous DOF-Scaled Bootstrap 95% CIs on $c$ ($B = 1{,}000$)
- Optimize $c \in [0.0, 1.0]$ continuously via bounded Brent minimization (`minimize_scalar`, NO `0.15` cap, NO `0.005` grid), using DOF-scaled residuals $\sqrt{n / (n - k)}$ and $B = 1{,}000$ resamples (`25` resamples per 2.5% tail) for $M_1(c)$ vs. $M_{A_V}(c)$ on E5 `cool@20`, E5 `const@20`, and Exp 29 `cool`.
