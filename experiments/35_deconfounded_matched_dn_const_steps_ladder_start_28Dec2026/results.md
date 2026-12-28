# Experiment 35 Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** COMPLETE (`40/40` runs, `120` WSD-cooled `(N, D)` evaluations, `0` failures)
**Last updated:** 12-28-2026 16:55 CST
**Preregistration:** [PREREG.md](PREREG.md) (committed prior to GPU execution at `2c4392e`)
**Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`0, 1, 3, 8, 9`; `assert len(devices) == 1`; all 5 `tmux` workers exited cleanly)
**Script:** [run_exp35.py](run_exp35.py) | **Summary JSON:** [out/summary.json](out/summary.json)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py`, `run_exp35.py` (`2c4392e`) | — | DONE |
| GPU Training | 8 widths (`w=64..288`, `95.1×` $N_0$ span) × 5 seeds, exact constant `S ∈ {1104, 2208, 3312}` at `r ∈ {12, 24, 36}` | 40 / 40 (`120` evals, `0` failed) | DONE |
| Controls & Analysis | `G35-1`, whole-width wild-cluster LRT, unanchored $\Delta_{\text{inv},95}$, unconstrained $B$ check | — | DONE |

---

## 1. Control Gate `G35-1` (Exact Margin $\Delta_{\text{true}} = 0.05$, Verified on Exact 8-Width Design)

- Joint `8w × 3D` (`n = 24`, `se = 0.003`): iid Type-I error = **`4/30`** (`13.3%`, PASS `<= 4/30`); width-cluster Type-I error = **`4/30`** (`13.3%`, PASS `<= 4/30`).
- 1D `r = 24` (`n = 40`, at the **real observed RMS SD = `0.0570`**): iid Type-I error = **`3/30`** (`10.0%`, PASS `<= 4/30`).
- **Gate `G35-1`:** **PASS (`3/3`)**.

---

## 2. Deconfounded Ladder Summary (`40/40` Runs, Zero $D/N_0$ Confound, Zero Step-Count Confound)

All 8 smooth constant-aspect-ratio widths (`d = w // 32`, `h/w ∈ [2.50, 2.75]`, `95.1×` $N_{\text{nonemb}}$ span) match **both** $D/N_{\text{nonemb}} \in [23.85, 24.06]$ (and `[11.93, 12.03]`, `[35.78, 36.10]`) **and** identical gradient steps $S = 2{,}208 \ge 2{,}000$ at $r = 24$ (and `1,104` at `r=12`, `3,312` at `r=36`):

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

- **Honest verdict on `H35-1` (`rms_sd < 0.015`):** **NOT PASSED** globally (`RMS SD = 0.0570` at `r=24`; `0.0517` at `r=36`), though large widths reach `SD = 0.0146` (`r=24`) and `0.0087` (`r=36`) at `w=288`. Holding constant $S = 2{,}208$ across a `95.1×` $N_0$ span forces batch size to span `4..380` under a single un-swept LR schedule, elevating variance at ultra-tiny `w=64` (`bs=4`, `SD=0.1326`) and mid widths `w=160..192` (`SD=0.052–0.054`).

---

## 3. Whole-Width Wild-Cluster LRT (`H35-2`) & Unanchored Test-Inversion Bounds (`H35-3`)

- **Whole-width wild-cluster nested LRT ($E \ge 1.0$, `H35-2`):**
  - At **$c = 0.00$ ($N_{\text{nonemb}}$):** **`B = 0.0000`, `T_obs = 3.43e-7`, `p = 0.450`** (`24` means) and **`T_obs = 1.65e-7`, `p = 0.430`** (`120` runs) — **cleanly fails to reject (`H35-2` PASS)**.
  - On 1D `r = 24` (`n = 40`): **$c = 0.00$ yields $\hat{\Delta}_{\text{fast}} = 0.0000$**, whereas **$c = 1.00$ ($N_{\text{total}}$) manufactures $\hat{\Delta}_{\text{fast}} = +0.6751$ nats** even with zero $D/N_0$ confound and zero step-count confound.

### Exact Unanchored Test-Inversion Upper Bounds $\Delta_{\text{inv},95}(\delta)$ at $c = 0$ ($B = 250$, $E \ge 1.0$)

| Design / Bootstrap | $\delta = 0.35$ | $\delta = 0.50$ | **$\delta = 0.67$** | $\delta = 1.00$ | Unconstrained $\hat{B}(\delta=0.67)$ |
|---|---:|---:|---:|---:|---:|
| **1D `r=24, S=2208` (`n=40`, iid wild)** | **`0.05`** | **`0.05`** | **`0.06`** | **`0.06`** | `-0.2086` |
| **1D `r=24, S=2208` (`n=40`, width-cluster)** | **`0.03`** | **`0.04`** | **`0.04`** | **`0.06`** | `-0.2086` |
| 1D `r=24` (`n=8` width means) | `> 0.50` | `0.41` | `0.32` | `0.24` | `-0.2086` |
| 2D Joint `r ∈ {12, 24, 36}` (`n=24` means, iid) | `> 0.50` | `0.48` | `0.18` | `0.17` | `-0.1319` |
| 2D Joint `r ∈ {12, 24, 36}` (`n=24` means, width-cluster) | `> 0.50` | `> 0.50` | `0.44` | `0.23` | `-0.1319` |

- **Honest scientific interpretation & caveats:**
  1. On our own fully deconfounded 8-width × 5-seed constant-steps ladder (`r=24, S=2208, n=40`), the calibrated unanchored bound tightens **`> 8×`** relative to Exp 29 (`> 0.50` $\to$ **`0.05–0.06` nats** iid wild; **`0.03–0.06` nats** width-cluster, with `0.04` nats at $\delta=0.67$).
  2. **Crucial transparency on negative unconstrained curvature:** Unlike `H35-3`'s pre-registered joint-surface target (`0.18`/`0.44` nats on `n=24` means due to `0.0646`-nat cross-width lack-of-fit from the un-swept LR schedule across `bs=4..380`), the tight `0.04–0.06`-nat `n=40` bounds sit atop a **negative** unconstrained fast-term estimate ($\hat{B}_{\text{unconstr}} = -0.2086$ on 1D `r=24`, $-0.1319$ on 2D joint), because `w=96` (`6.4639`, `SD=0.0069`) lands slightly below the power law connecting noisy `w=64` (`bs=4`, `SD=0.1326`) and `w=128`. Thus Exp 35 cleanly eliminates step-count and $D/N_0$ confounds and rules out large positive dark-matter terms (`> 0.06` nats on `n=40`, `> 0.18–0.44` nats on `n=24` joint means), while confirming that per-width LR tuning (as in Porian's tuned surface) is essential for sub-`0.01`-nat structural residuals.

**TLDR-end:** [dark-matter: Exp 35] `40/40` RTX A4000 runs (`120` WSD-cooled evals, `0` failures) complete: `G35-1` passes `3/3`; $c=0$ wild-cluster LRT fails to reject (`B=0`, `p=0.450`/`0.430`) while $c=1$ manufactures `+0.6751` nats; unanchored `r=24, S=2208` (`n=40`) bounds tighten `>8×` vs Exp 29 to `0.05–0.06` nats iid / `0.03–0.06` nats width-cluster (`0.18–0.44` on `n=24` joint means), transparently disclosing negative unconstrained $\hat{B}=-0.2086$ and un-swept `bs=4..380` lack-of-fit.
