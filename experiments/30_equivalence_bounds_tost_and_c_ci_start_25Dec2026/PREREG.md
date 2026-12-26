# Experiment 30 Preregistration: Formal Equivalence Bounds (TOST), 95% Upper Confidence Limits on Dark-Matter Amplitude $\Delta L_{\text{fast}}(N_{\min})$ in Nats, and Exact 95% CIs on $c$

- **Date:** 2026-12-25 (preregistered prior to running real-data bounds)
- **Repository:** `brando90/dark-matter`

## 1. Scientific Motivation

A central statistical critique from our opposite-family Area Chair review (`claude_final_rescore.md`) is that failure to reject $H_0: B = 0$ is absence of evidence rather than quantitative evidence of absence. Experiment 30 replaces pure null non-rejection with **formal equivalence testing (TOST) and 95% upper confidence limits ($\text{UCL}_{95}$) on the physical dark-matter effect at the smallest scale**,
$$\Delta L_{\text{fast}}(N_{\min}) := B \cdot N_{\min}^{-(\alpha + \delta)} \quad (\text{nats}),$$
across all five major corpora at $c = 0$ ($N_{\text{nonemb}}$), directly comparing $\text{UCL}_{95}$ against the measured magnitudes of hyperparameter mis-tuning (`+0.232 to +0.526 nats`) and embedding-counting distortion (`0.359 nats` RMSE).

In addition, Part 30B computes **exact 400-resample bootstrap 95% confidence intervals on embedding weight $c$** under $M_{A_V}(c)$ vs $M_1(c)$ on E5 (`cool@20`, `const@20`) and Experiment 29 (`20` cells), directly resolving how E5's $M_1(c)$ interval `[0.020, 0.061]` reconciles with $c = 0$ once vocabulary-specific amplitude $A_V$ is allowed.

## 2. Controls-First Gate `G30-1` (Run Before Real Data)

On 40 synthetic null ladders ($B = 0$, $\sigma = 0.015$, 10 widths matching E5) and 40 synthetic planted ladders ($\Delta L_{\text{fast}}(N_{\min}) = 0.08$ nats, $\delta = 0.67$, $\sigma = 0.015$):
- Bootstrap $\text{UCL}_{95}$ (95th percentile of $\widehat{\Delta L}_{\text{fast}}^*(N_{\min})$ across `B = 200` resamples, physical fast excess $\delta \in [0.25, 2.0]$) must achieve coverage $\ge 85\%$ ($\ge 34/40$) under **both** null and planted regimes.
- Under the planted `0.08 nat` signal, the equivalence test at margin $\epsilon = 0.05$ nats ($\text{UCL}_{95} < \epsilon$) must correctly refuse to declare equivalence in $\ge 80\%$ ($\ge 32/40$) of replicates.

## 3. Real-Data Analyses

- **Part 30A (`B = 400` resamples per corpus, physical $\delta \in [0.25, 2.0]$):**
  1. Clean Chinchilla ($n = 234$, $D/N \ge 1$, joint `(N, D)` wild bootstrap).
  2. Porian `owt2` TS ($c = 0$, $E \ge 1.0$, whole-width Rademacher wild-cluster bootstrap).
  3. Porian `rw` TS ($c = 0$, $E \ge 1.0$, whole-width Rademacher wild-cluster bootstrap).
  4. E5 single-arm 10-width `untied-50k` & `tied-8k` (`cool@20`, $c = 0$, residual bootstrap).
  5. Exp 29 matched-$D/N_{\text{nonemb}} = 20$ (`neox` & `bpe8k`, `cool`, $c = 0$, residual bootstrap).
  By duality of one-sided 95% confidence bounds and TOST (since $\Delta L_{\text{fast}} \ge 0$ is non-negative), $\text{UCL}_{95}$ is the exact smallest equivalence margin $\epsilon_{95}^*$ at which $H_1: \Delta L_{\text{fast}}(N_{\min}) \ge \epsilon^*$ is rejected at $\alpha = 0.05$.
- **Part 30B (`B = 400` residual bootstrap resamples):**
  Compute 95% CIs on $c \in [0, 0.20]$ for both $M_1(c)$ and $M_{A_V}(c)$ on E5 (`cool@20`, `const@20`) and Exp 29 (`cool`, `const`).
