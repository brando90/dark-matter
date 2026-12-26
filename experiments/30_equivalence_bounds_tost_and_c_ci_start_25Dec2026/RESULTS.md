# Experiment 30 Results: Equivalence Bounds (95% UCLs in Nats) and Exact Bootstrap 95% CIs on $c$

- **Date:** 2026-12-25 / 2026-12-26
- **Script:** `experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/run_exp30.py`
- **Summary JSON:** `experiments/30_equivalence_bounds_tost_and_c_ci_start_25Dec2026/out/summary.json`

## 1. Control Gate `G30-1` (Verified Before Real Data)

Using the identifiable fast-band constraint ($\alpha \ge \max(0.05, 0.7 \hat{\alpha}_1)$ and $\delta \in [0.40, 2.0]$, covering Theorem 1's $\eta = 2/3 \approx 0.67$ while preventing $A = 0$ label-switching of the slow term into $B$) across 40 null ($B=0$) and 40 planted ($+0.08$ nat at $N_{\min}$) synthetic 10-width ladders ($\mathrm{SD}=0.015$):
- **Null 95% UCL coverage:** `40/40` (`100%`; note transparently that `nnls` enforces $B \ge 0$, so $\mathrm{UCL}_{95} \ge 0$ holds identically under the null—the non-tautological calibration checks are planted coverage and planted equivalence rejection below).
- **Planted $+0.08$ nat 95% UCL coverage:** `40/40` (`100%`, pass threshold $\ge 34/40$).
- **Planted rejection of $0.05$ nat equivalence margin:** `40/40` (`100%`, pass threshold $\ge 32/40$).
- **Gate `G30-1`:** **PASS** (and in Part 30B, maximum 95% CI upper bound across all 6 fits is `0.060 << 0.15`, confirming zero `c`-grid truncation).

## 2. Part 30A: 95% Upper Confidence Limits (TOST Equivalence Bounds) on $\Delta L_{\text{fast}}(N_{\min})$ at $c=0$ ($B=400$)

| Corpus ($c=0$) | $\hat{\alpha}_1$ | Point Est. (nats) | 90% UCL (nats) | **95% UCL (nats)** | Equivalence $< 0.05$ nats? |
|---|---:|---:|---:|---:|---|
| Porian `rw` ($E \ge 1.0$, wild-cluster) | `0.110` | `0.0000` | `0.0300` | **`0.0328`** | **YES (`< 0.05` nats)** |
| Porian `owt2` ($E \ge 1.0$, wild-cluster) | `0.110` | `0.0129` | `0.0411` | **`0.0459`** | **YES (`< 0.05` nats)** |
| E5 `untied-50k` (`cool@20`, 10-width) | `0.071` | `0.0000` | `0.0255` | **`0.0343`** | **YES (`< 0.05` nats)** |
| E5 `tied-8k` (`cool@20`, 10-width) | `0.077` | `0.0000` | `0.0252` | **`0.0343`** | **YES (`< 0.05` nats)** |
| Chinchilla clean ($n=234, D/N \ge 1, E \ge 1.0$) | `0.350` | `0.0000` | `0.1806` | **`0.2061`** | Wider (`< 0.21` nats) |
| Exp 29 `neox` (5-width, $D/N_0=20$, high SD) | `0.267` | `0.0000` | `0.3249` | **`0.3873`** | Wider (`< 0.39` nats) |
| Exp 29 `bpe8k` (5-width, $D/N_0=20$, high SD) | `0.270` | `0.0000` | `0.3571` | **`0.4325`** | Wider (`< 0.44` nats) |

*Sensitivity note:* Without the identifiable slow-slope anchor ($\alpha \ge 0.02, \delta \ge 0.25$), `Porian rw` (`0.0405`), `E5 untied-50k` (`0.0350`), `E5 tied-8k` (`0.0431`), and `Porian owt2` (`0.0746`) remain tight, whereas `Chinchilla clean` (`0.8526`) and noisy 5-width `Exp 29` (`2.1512 / 3.5641`) inflate because unconstrained NNLS sets $A=0$ and relabels the slow power law $N^{-\alpha_1}$ as $B N^{-(0.02+\delta)}$. Anchoring $\alpha \ge \max(0.05, 0.7 \hat{\alpha}_1)$ and $\delta \in [0.40, 2.0]$ eliminates this label-switching while keeping `40/40` coverage on `G30-1`.

## 3. Part 30B: Exact Bootstrap 95% CIs on $c$ for $M_{A_V}(c)$ vs. $M_1(c)$ ($B=200$)

| Dataset | Model | $\hat{c}$ | **95% Bootstrap CI** | Includes $c=0$? | Frac. at $c=0$ |
|---|---|---:|---|---|---:|
| E5 `cool@20` ($n=40$) | $M_1(c)$ (shared $A$) | `0.040` | `[0.025, 0.060]` | No | `0.0%` |
| E5 `cool@20` ($n=40$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.005`** | **`[0.000, 0.020]`** | **YES** | **`33.5%`** |
| E5 `const@20` ($n=40$) | $M_1(c)$ (shared $A$) | `0.040` | `[0.025, 0.060]` | No | `0.0%` |
| E5 `const@20` ($n=40$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.005`** | **`[0.000, 0.020]`** | **YES** | **`30.0%`** |
| Exp 29 `cool` ($n=20$) | $M_1(c)$ (shared $A$) | `0.010` | `[0.000, 0.025]` | **YES** | `13.0%` |
| Exp 29 `cool` ($n=20$) | **$M_{A_V}(c)$ (per-vocab $A_V$)** | **`0.015`** | **`[0.000, 0.035]`** | **YES** | **`12.0%`** |

## 4. Takeaways

1. **Formal equivalence within `< 0.046` nats:** Across both Porian corpora (`0.0328` and `0.0459` nats) and both E5 10-width single arms (`0.0343` and `0.0343` nats), any fast higher-order term $\Delta L_{\text{fast}}(N_{\min})$ at $c=0$ is bounded below `0.05` nats at 95% confidence.
2. **Exact $c=0$ inside 95% CI:** Once per-vocabulary scaling amplitude $A_V$ is allowed, the apparent $c \approx 0.040\ [0.025, 0.060]$ collapses to $\hat{c} = 0.005\ [0.000, 0.020]$ (`30.0%`–`33.5%` of bootstrap resamples hit exact $c=0$).
