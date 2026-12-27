# Experiment 32 Results: Exact Unanchored Neyman--Pearson Test-Inversion Equivalence Bounds and Untruncated Continuous Bootstrap CIs on $c$

- **Date:** 2026-12-27
- **Script:** `experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/run_exp32.py`
- **Summary JSON:** `experiments/32_unanchored_test_inversion_equivalence_start_27Dec2026/out/summary.json`

## 1. Control Gate `G32-1` (Exact Margin $\Delta_{\text{true}} = 0.05$, Verified Before Real Data)

Using exact one-sided profile LRT test inversion with unrestricted-residual wild bootstrap under $H_0(\Delta_0)$ (**zero null-derived $\hat{\alpha}_1$ anchor**, **zero boundary percentile bootstrap**):
- **Collinearity absorption diagnostic (noiseless $+0.05$ nat fast term at $\delta=0.67$):**
  - 10-point 1D ladder: free 1-term $(E, A, \alpha)$ absorbs **`93.93%`** (`orth_rms = 0.00118` nats).
  - 65-point Porian `rw` joint $(N, D)$ surface: free 1-term $(E, A, \alpha, G, \gamma)$ absorbs **`83.80%`** (`orth_rms = 0.00164` nats).
- **Exact-margin Type-I error ($\Delta_{\text{true}} = 0.05$, $\mathrm{SD}=0.015$):** **`2/30`** (`6.7%`, PASS $\le 4/30$).
- **Exact-margin Type-I error at real E5 SD ($\Delta_{\text{true}} = 0.05$, $\mathrm{SD}=0.0377$):** **`2/30`** (`6.7%`, PASS $\le 4/30$).
- **Planted coverage ($\Delta_{\text{true}} = 0.08$, $\mathrm{SD}=0.015$):** **`29/30`** (`96.7%`, PASS $\ge 26/30$).
- **Unanchored 1D power ($\Delta_0 = 0.25$, $\mathrm{SD}=0.005$):** **`28/30`** (`93.3%`, PASS $\ge 24/30$).
- **Unanchored 65-point joint power ($\Delta_0 = 0.15$, $\mathrm{SD}=0.015$):** **`28/30`** (`93.3%`, PASS $\ge 24/30$).
- **Gate `G32-1`:** **PASS (`5/5`)**.

## 2. Part 32A: Exact Unanchored 95% Test-Inversion Upper Bounds $\Delta_{\text{inv},95}(\delta)$ at $c=0$ ($B=250$)

| Corpus ($c=0$) | $\delta = 0.35$ | $\delta = 0.50$ | **$\delta = 0.67$ ($\eta=2/3$)** | $\delta = 1.00$ | Notes |
|---|---:|---:|---:|---:|---|
| **Porian `rw` TS** ($E \ge 1.0$, wild-cluster) | **`0.04`** | **`0.04`** | **`0.05`** | **`0.07`** | Unconfounded tuned surface |
| **Porian `owt2` TS** ($E \ge 1.0$, wild-cluster) | **`0.04`** | **`0.06`** | **`0.07`** | **`0.07`** | Unconfounded tuned surface |
| **Chinchilla clean** ($n=234, D/N \ge 1, E \ge 1.0$) | `> 0.50` | **`0.01`** | **`0.01`** | **`0.01`** | Tight for $\delta \ge 0.50$ |
| E5 `untied-50k` (`cool@20`, 10-width) | `0.01` | `0.01` | `0.01` | `0.01` | Caveat: Thm 3 depression |
| E5 `tied-8k` (`cool@20`, 10-width) | `0.01` | `0.01` | `0.01` | `0.01` | Caveat: Thm 3 depression |
| Exp 29 `neox` / `bpe8k` (5-width, high SD) | `> 0.50` | `> 0.50` | `> 0.50` | `> 0.50` | Noise-dominated (`SD=0.063`) |

## 3. Part 32B: Untruncated Continuous $c \in [0, 1]$ DOF-Scaled Bootstrap 95% CIs ($B = 1{,}000$)

| Dataset | Model | $\hat{c}$ | **95% Bootstrap CI** | Includes $c=0$? | Frac. exact $c=0$ | Max boot $c$ |
|---|---|---:|---|---|---:|---:|
| E5 `cool@20` ($n=40$) | $M_1(c)$ (shared $A$) | `0.0368` | `[0.0197, 0.0593]` | No | `0.0%` | `0.0718` |
| E5 `cool@20` ($n=40$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.0062`** | **`[0.0000, 0.0234]`** | **YES** | **`14.1%`** | `0.0334` |
| E5 `const@20` ($n=40$) | $M_1(c)$ (shared $A$) | `0.0387` | `[0.0205, 0.0640]` | No | `0.0%` | `0.0783` |
| E5 `const@20` ($n=40$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.0026`** | **`[0.0000, 0.0188]`** | **YES** | **`28.3%`** | `0.0292` |
| Exp 29 `cool` ($n=20$) | $M_1(c)$ (shared $A$) | `0.0108` | `[0.0000, 0.0300]` | **YES** | `10.4%` | `0.0443` |
| Exp 29 `cool` ($n=20$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.0140`** | **`[0.0000, 0.0427]`** | **YES** | **`13.6%`** | `0.0725` |
