# Experiment 35 Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** COMPLETE (`40/40` runs, `120` WSD-cooled `(N, D)` evaluations, `0` failures)
**Last updated:** 12-28-2026 17:15 CST (post Round-5 Dual-Family QA reconciliation)
**Preregistration:** [PREREG.md](PREREG.md) (`PREREG.md` and `train_exp35.py` committed prior to GPU execution at `2c4392e`; analysis script `run_exp35.py` added at `9801966` and updated after Round-5 QA)
**Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`0, 1, 3, 8, 9`; `assert len(devices) == 1`; all 5 `tmux` workers exited cleanly)
**Script:** [run_exp35.py](run_exp35.py) | **Summary JSON:** [out/summary.json](out/summary.json)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py` (`2c4392e`); `run_exp35.py` (`9801966`) | — | DONE |
| GPU Training | 8 widths (`w=64..288`, `95.1×` $N_0$ span) × 5 seeds, exact constant `S ∈ {1104, 2208, 3312}` at `r ∈ {12, 24, 36}` | 40 / 40 (`120` evals, `0` failed) | DONE |
| Controls & Analysis | `G35-1`, whole-width wild-cluster LRT, unanchored $\Delta_{\text{inv},95}$, LOWO RMSE, $E \ge 0$ sensitivity | — | DONE |

---

## 1. Control Gate `G35-1` (Exact Margin $\Delta_{\text{true}} = 0.05$ & Synthetic Null Bound)

- **Exact-margin Type-I error ($\Delta_{\text{true}} = 0.05$, $n_{\text{rep}}=30$, homogeneous synthetic draws):**
  - Joint `8w × 3D` (`n = 24`, `se = 0.003`): iid = **`4/30`** (`13.3%`, exact 95% binomial CI `[3.8%, 30.7%]`), width-cluster = **`4/30`** (`13.3%`, `[3.8%, 30.7%]`).
  - 1D `r = 24` (`n = 40`, at real `RMS SD = 0.0570`): iid = **`3/30`** (`10.0%`).
- **Synthetic null unanchored bound at `SD_seed = 0.005` (`se = 0.00224`, $\delta=0.67$):** iid = **`0.04` nats** (`<= 0.05`), width-cluster = **`0.03` nats** (`<= 0.05`).
- **Controls-first rejection logged transparently (Round-5 QA):** A post-hoc 1D width-cluster bootstrap on `n = 40` (`test_h0_1d_cluster`) was audited and **REJECTED** (`23.3%` synthetic Type-I error due to doubling within-width sum of squares in bootstrap denominators) and removed from all reported bounds. We also note that `n_rep = 30` provides wide binomial uncertainty (`3.8%–30.7%`) and homogeneous synthetic noise differs from real width-dependent variance.

---

## 2. Deconfounded Ladder Summary (`40/40` Runs, Zero $D/N_0$ Confound, Zero Step-Count Confound)

All 8 smooth constant-aspect-ratio widths (`d = w // 32`, `h/w ∈ [2.50, 2.75]`, `95.1×` $N_{\text{nonemb}}$ span) match **both** $D/N_{\text{nonemb}} \in [23.85, 24.06]$ (`±0.62%`, slightly outside `PREREG.md`'s nominal `±0.60%` at `w=96`) **and** identical gradient steps $S = 2{,}208 \ge 2{,}000$ at $r = 24$ (and `1,104` at `r=12`, `3,312` at `r=36`):

| Width (`d`) | $N_{\text{nonemb}}$ | `bs` / `lr` | `r=12 (S=1104)` Mean (SD) | **`r=24 (S=2208)` Mean (SD)** | `r=36 (S=3312)` Mean (SD) |
|---:|---:|---|---:|---:|---:|
| `64` (`2`) | `0.094M` | `4 / 8.48e-3` | `7.6106 (0.1775)` | `7.2913 (0.1326)` | `7.1081 (0.1085)` |
| `96` (`3`) | `0.332M` | `14 / 6.93e-3` | `6.6875 (0.0073)` | `6.4639 (0.0069)` | `6.3579 (0.0043)` |
| `128` (`4`) | `0.803M` | `34 / 6.00e-3` | `6.4032 (0.0067)` | `6.1162 (0.0238)` | `5.9112 (0.0381)` |
| `160` (`5`) | `1.510M` | `64 / 5.37e-3` | `6.0853 (0.0415)` | `5.7030 (0.0515)` | `5.5194 (0.0739)` |
| `192` (`6`) | `2.654M` | `113 / 4.90e-3` | `5.8131 (0.0094)` | `5.3896 (0.0544)` | `5.2269 (0.0348)` |
| `224` (`7`) | `4.265M` | `181 / 4.54e-3` | `5.5612 (0.0674)` | `5.1572 (0.0402)` | `5.0259 (0.0326)` |
| `256` (`8`) | `6.226M` | `264 / 4.24e-3` | `5.2967 (0.0290)` | `4.9790 (0.0188)` | `4.8638 (0.0179)` |
| `288` (`9`) | `8.958M` | `380 / 4.00e-3` | `5.1562 (0.0305)` | `4.8489 (0.0146)` | `4.7364 (0.0087)` |
| **RMS SD** | — | — | `0.0705` | **`0.0570`** | `0.0517` |

- **Verdict on `H35-1` (`rms_sd < 0.015`):** **NOT PASSED** (`RMS SD = 0.0570` at `r=24`; `0.0517` at `r=36`), though `w=288` achieves `SD = 0.0146` (`r=24`) and `0.0087` (`r=36`). Holding $S = 2{,}208$ constant across a `95.1×` span forces `bs = 4..380` under a single un-swept LR schedule.

---

## 3. Primary Joint Inference (`H35-2`) & Full Unanchored Test-Inversion Bounds (`H35-3`)

### Whole-Width Wild-Cluster Nested LRT & LOWO-CV Joint Prediction ($E \ge 1.0$, Primary 2D Surface `n = 24` Means)

| Convention | Joint $T_{\text{obs}}$ (`24` means) | Raw $p$ / Tol-Guarded $p$ | Joint $T_{\text{obs}}$ (`120` runs) | Reject? | **LOWO-CV Joint RMSE** |
|---|---:|---|---:|---|---:|
| **`c = 0.00` ($N_{\text{nonemb}}$)** | `3.43e-7` (`B=0`) | `0.450` / **`1.000`** | `1.65e-7` (`p=0.430` / `1.000`) | No | `0.0776` |
| `c = 0.04` | `1.52e-7` (`B=0`) | `0.545` / **`1.000`** | `2.42e-8` (`p=0.845` / `1.000`) | No | `0.0764` |
| **`c = 1.00` ($N_{\text{total}}$)** | **`0.0742`** (`B=0.034`) | **`0.440` / `0.440`** | `0.2105` (`p=0.440`) | **No** | `0.0737` |

- **Honest verdict on `H35-2`:** **PARTIAL SUPPORT.** At $c=0$, the joint wild-cluster LRT cleanly fails to reject (`B=0`; solver-tolerance `T=3.43e-7`, tol-guarded $p=1.000$, raw $p=0.450$). However, at $c=1.00$, the 2D joint wild-cluster LRT **also fails to reject** (`T=0.0742, p=0.440`), and LOWO-CV joint RMSE across these 8 un-swept widths is slightly lower at $c=1$ (`0.0737`) than at $c=0$ (`0.0776`). In a fixed-ratio 1D effective-curvature diagnostic at `r=24` (`n=40`, where $D=rN$ blends parameter and data terms), $c=0$ fits $\hat{\Delta}_{\text{fast}}=0.0000$ while $c=1$ fits $+0.6751$ nats (reducing 1D RMSE by only `0.0003` nats, `T=0.370`).

### Exact Unanchored Test-Inversion Upper Bounds $\Delta_{\text{inv},95}(\delta)$ at $c = 0$ ($B = 250$)

| Design / Floor / Bootstrap | $\delta = 0.35$ | $\delta = 0.50$ | **$\delta = 0.67$** | $\delta = 1.00$ | Unconstrained $\hat{B}(\delta=0.67)$ |
|---|---:|---:|---:|---:|---:|
| **Primary 2D Joint `n=24` means ($E \ge 1.0$, width-cluster)** | `> 0.50` | `> 0.50` | **`0.44`** | **`0.23`** | `-0.1319` |
| **Primary 2D Joint `n=24` means ($E \ge 1.0$, iid wild)** | `> 0.50` | `0.48` | **`0.18`** | **`0.17`** | `-0.1319` |
| 1D `r=24` `n=8` width means ($E \ge 1.0$, iid wild) | `> 0.50` | `0.41` | **`0.32`** | **`0.24`** | `-0.2086` |
| 1D `r=24` `n=8` width means ($E \ge 0.0$, iid wild) | `> 0.50` | `0.50` | **`0.39`** | `0.29` | `-0.2086` |
| 1D `r=24` `n=40` runs ($E \ge 1.0$, iid wild — diagnostic) | `0.05` | `0.05` | **`0.06`** | **`0.06`** | `-0.2086` |
| 1D `r=24` `n=40` runs ($E \ge 0.0$, iid wild — diagnostic) | `0.25` | `0.18` | **`0.14`** | **`0.12`** | `-0.2086` |

- **Honest verdict on `H35-3` (`<= 0.05` nats on our own data):** **NOT PASSED.** On the primary joint `n=24` surface, unanchored bounds are **`0.18` (iid) / `0.44` (width-cluster)** at $\delta=0.67$ (`0.32`/`0.39` on `n=8` width means), because un-swept LR variance across `bs=4..380` creates `0.0646`-nat structural residuals (`RMS SD = 0.0570`). The tighter 1D `n=40` iid diagnostic (`0.06` at $E \ge 1.0$, rising to `0.14` at $E \ge 0.0$) is sensitive to both the floor constraint and negative unconstrained curvature ($\hat{B}=-0.2086$). Thus our tightest assumption-robust bounds remain Porian's tuned surfaces (`0.05–0.07` nats, unconstrained $\hat{B}=+0.0010/+0.0016$), while Exp 35 demonstrates the practical importance of per-width LR tuning even when step counts and $D/N_0$ are strictly controlled.

**TLDR-end:** [dark-matter: Exp 35] `40/40` RTX A4000 runs (`120` evals, `0` failures) reconciled post Round-5 QA: `G35-1` passes homogeneous checks (`4/30` T1, `0.03–0.04` synthetic null bound; uncalibrated 1D cluster bootstrap rejected & removed); `H35-2` partial (`c=0` joint LRT `B=0, p=1.000` tol-guarded; `c=1` joint LRT also non-rejecting `T=0.0742, p=0.440`, LOWO `0.0737` vs `0.0776`); `H35-3` not met on primary joint surface (`0.18` iid / `0.44` cluster; `n=8` means `0.32/0.39`; 1D `n=40` iid diagnostic `0.06` at $E\ge 1$, `0.14` at $E\ge 0$, negative $\hat{B}=-0.2086$).
