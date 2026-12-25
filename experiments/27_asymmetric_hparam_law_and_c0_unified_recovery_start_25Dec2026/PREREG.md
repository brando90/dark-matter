# Experiment 27 Preregistration: Asymmetric Convex Hyperparameter-Mistuning Scaling Law Unified at $c = 0$ ($N_{\text{nonemb}}$) and Non-Circular Tuned-Envelope Recovery

- **Date:** 2026-12-25 (preregistered before running any real fits on Porian et al. `rw` sweep)
- **Repository:** `brando90/dark-matter`

## 1. Motivation

Experiment 25 demonstrated that a symmetric positive semidefinite (PSD) quadratic hyperparameter-mistuning law (`M_quad`, $k=11$) on the Porian et al. RefinedWeb sweep (`n=566`, 7 widths `w96..w832`) explains a large fraction of the tiny-width excess of fixed-recipe ladders, cutting held-out tiny (`w96, w128`) RMSE by `37.4%` under Huber loss at $c=0$ (`N_nonemb`), while under unweighted L2 loss the high-LR instability cliff distorted the symmetric quadratic curvature (`-18.7%` at $c=0$, `-16.3%` at `N_e5_p2`). Furthermore, evaluating fixed-recipe excess against the sweep's own top-$k$ envelope raised a potential circularity concern.

Experiment 27 tests two upgrades directly under our **recommended $c = 0$ ($N_{\text{nonemb}}$) parameter count** (eliminating any Section 4 vs Section 5 parameter-count tension; we also report `N_e5_p2` and `N_tied` for full transparency):

1. **Identifiable, globally convex $C^1$ asymmetric piecewise-quadratic law `M_asym` ($k = 13$, strictly nesting `M_quad` at $\Delta_{\text{lr}} = \Delta_{\text{bs}} = 0$):**
   $$L(N, \mathrm{lr}, \mathrm{bs}, \beta_2) = E + A N^{-\alpha} + Q_{\text{asym}}(u, v) + \delta_{95}\mathbf{1}[\beta_2 = 0.95]$$
   where $u = \log(\mathrm{lr}) - (a_{\text{lr}} + b_{\text{lr}}\log N)$, $v = \log(\mathrm{bs}) - (a_{\text{bs}} + b_{\text{bs}}\log N)$, $N$ is in millions, and
   $$Q_{\text{asym}}(u, v) = (L_{11} u)^2 + (L_{21} u + L_{22} v)^2 + \max(0, \Delta_{\text{lr}}) u_+^2 + \max(0, -\Delta_{\text{lr}}) u_-^2 + \max(0, \Delta_{\text{bs}}) v_+^2 + \max(0, -\Delta_{\text{bs}}) v_-^2$$
   with $u_+ = \max(0, u)$, $u_- = \max(0, -u)$, $v_+ = \max(0, v)$, $v_- = \max(0, -v)$, $L_{11}, L_{22} \ge 0$, and $L_{21}, \Delta_{\text{lr}}, \Delta_{\text{bs}} \in \mathbb{R}$.
   Because $\max(0, \pm t)^2$ is $C^1$ and globally convex on $\mathbb{R}$, $Q_{\text{asym}}(u, v)$ is **globally convex and $C^1$ everywhere on $\mathbb{R}^2$**, uniquely minimized at $(u, v) = (0, 0)$ whenever $L_{11} L_{22} > 0$, strictly nests `M_quad` at $\Delta_{\text{lr}} = \Delta_{\text{bs}} = 0$, and captures asymmetric high-LR / large-BS cliffs with only $+2$ parameters ($k=13$ vs $k=11$). We also test the diagonal variant `M_asym_diag` ($L_{21}=0$, $k=12$).

2. **Non-circular tuned-envelope recovery:**
   We evaluate fixed-recipe excess (`fixed_b64_lr3e3_b95` and `fixed_b128_lr3e3_b99`) against **Porian et al.'s completely disjoint `tuned` (`warmup="short"`, `decay="const"`, `dataset="rw"`) runs** (which have zero run-index overlap with the 312-run `sweep` table used to fit `M_asym`), in addition to the James-Stein calibrated sweep envelope from Experiment 25.

## 2. Controls-First Gates (Run Before Real Fits)

- **Unit tests (`test_exp27.py`):**
  1. Global convexity of $Q_{\text{asym}}$ verified via the midpoint inequality $Q(\frac{1}{2}(x_1+x_2)) \le \frac{1}{2}(Q(x_1) + Q(x_2)) + 10^{-12}$ on $10,000$ random pairs across positive and negative $(\Delta_{\text{lr}}, \Delta_{\text{bs}})$ regimes.
  2. Exact nesting: `predict_m_asym` with $\Delta_{\text{lr}} = \Delta_{\text{bs}} = 0$ matches `predict_m_quad` to `< 1e-12`.
  3. Zero run-index overlap between the 312-run `sweep` table and Porian's disjoint `tuned/short/const` baseline runs.
- **Gate `G27-1` (Asymmetric planted synthetic sweep):** On synthetic 312-run data generated with asymmetric high-LR cliff ($\Delta_{\text{lr}} = +0.18 > 0$, $\Delta_{\text{bs}} = +0.08 > 0$, noise $\sigma = 0.015$), `M_asym` recovers both positive asymmetry signs ($\hat{\Delta}_{\text{lr}} > 0$, $\hat{\Delta}_{\text{bs}} > 0$) and beats `M_quad` on held-out tiny (`w96, w128`), held-out large (`w640, w832`), and 7-fold LOWO-CV RMSE.
- **Gate `G27-2` (Symmetric planted synthetic sweep):** On synthetic 312-run data generated with $\Delta_{\text{lr}} = \Delta_{\text{bs}} = 0$ (noise $\sigma = 0.015$), `M_asym` yields $|\hat{\Delta}_{\text{lr}}| < 0.05$, $|\hat{\Delta}_{\text{bs}}| < 0.05$, and does not degrade 7-fold LOWO-CV RMSE by more than `5%` relative to `M_quad`.

## 3. Preregistered Real-Data Hypotheses (Primary Count: `N_nonemb` [$c=0$])

- **`H27-1`:** On the real Porian `rw` sweep (`n=312`) under `N_nonemb` (`c=0`), `M_asym` improves held-out tiny (`w96, w128`), held-out large (`w640, w832`), and 7-fold LOWO-CV RMSE relative to both `M_base` and symmetric `M_quad`, under both `linear` (L2) and `huber` (`f_scale=0.05`) objectives (reporting exact % reductions honestly whether or not each reaches `30%`).
- **`H27-2`:** Against the **non-circular** Porian `tuned/short/const` baseline, subtracting `M_asym`'s predicted mistuning penalty $Q_{\text{asym}}$ (fitted strictly on `sweep` at $c=0$) removes the majority (`> 50%`) of the tiny-vs-large excess $\Delta_{\text{small}}$ on both fixed recipes (`bs=64` and `bs=128`).
