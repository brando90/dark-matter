# Experiment 35 Preregistration: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

- **Date:** 2026-12-28 (committed to `main` prior to GPU execution)
- **Hardware:** Identical NVIDIA RTX A4000 GPUs on SNAP `mercury2` (`bfloat16`, `bpe8k` $V=8{,}192$, `ctx=256`, `z_loss=1e-4`, independent weight decay `1e-4/lr`, `beta2=0.99`, WSD linear warmup `100` steps + constant LR + `15%` linear cooldown branches).
- **Motivation:** Directly closes Round-4 ICML 2027 Area Chair Major Critiques #7 and #8:
  1. Exp 29 varied gradient steps with width (at fixed batch size) and had only `366` steps at $w_{\min}=128$, yielding `SD=0.063` nats and an unanchored bound `> 0.50` nats on our own data.
  2. All `< 0.07`-nat unanchored bounds previously rested on third-party Porian tuned surfaces or confounded E5.

---

## Design (Simultaneously Eliminating ALL 4 Confounds)

- **Architecture:** Dense SwiGLU Transformer (`bpe8k`, untied, exact constant aspect ratio `d = w // 32`, smooth multiple-of-32 FFN width `h = 32 * round(8*w / 96)` with `h/w ∈ [2.50, 2.75]`).
- **8 Widths (`95.1×` span in $N_{\text{nonemb}}$):**
  `w ∈ {64 (d=2, 0.094M), 96 (d=3, 0.332M), 128 (d=4, 0.803M), 160 (d=5, 1.510M), 192 (d=6, 2.654M), 224 (d=7, 4.265M), 256 (d=8, 6.226M), 288 (d=9, 8.958M)}`.
- **5 Independent Seeds per Width:** `seed ∈ {0, 1, 2, 3, 4}` (`40` full WSD runs).
- **Simultaneously Matched $D/N_{\text{nonemb}}$ AND Constant Gradient Steps $S$ across ALL 8 Widths:**
  - Every run executes `S_max = 3,312` main-trunk steps with three lightweight WSD linear-cooldown branches (`15%` linear decay to `0`) ending at:
    - **`r = 12`:** $D / N_{\text{nonemb}} = 12.0 \pm 0.6\%$, **`S = 1,104`** steps identically at ALL 8 widths;
    - **`r = 24`:** $D / N_{\text{nonemb}} = 24.0 \pm 0.6\%$, **`S = 2,208` ($\ge 2{,}000$)** steps identically at ALL 8 widths (including $w_{\min}=64$);
    - **`r = 36`:** $D / N_{\text{nonemb}} = 36.0 \pm 0.6\%$, **`S = 3,312`** steps identically at ALL 8 widths.
  - Yields **40 independent runs** at the primary matched-`r=24`, constant-`S=2,208` 1D slice AND **`120` evaluated `(N, D)` WSD-cooled points (`24` 5-seed cell means)** across the deconfounded 2D surface!

---

## Pre-Registered Controls & Hypotheses

- **Control Gate `G35-1` (Verified before real analysis):** Synthetic power check on the exact 8-width `N_nonemb` grid and `3`-budget `(12, 24, 36)` surface confirms exact-margin Type-I error $\le 4/30$ at $\Delta_{\text{true}} = 0.05$ and unanchored bound $\Delta_{\text{inv},95}(\delta=0.67) \le 0.05$ nats at `SD_seed <= 0.006`.
- **`H35-1` (Noise reduction):** Empirical 5-seed SD at $r=24, S=2{,}208$ drops dramatically below Exp 29's `0.0634` nats (target `< 0.015` nats).
- **`H35-2` (Calibrated null at $c=0$ vs. $c=1$):** Whole-width wild-cluster nested LRT ($E \ge 1.0$) fails to reject at $c=0$ ($p > 0.05$) while $c=1$ inflates $T_{\text{obs}}$ / rejects.
- **`H35-3` (Unanchored bound `< 0.05` nats on our own deconfounded data):** Using Exp 32's exact unanchored bootstrap profile-LRT test inversion (`B = 250`, `0.01`-nat grid, `E >= 1.0`, zero $\hat{\alpha}_1$ anchor) on our deconfounded 8-width × 3-budget surface (and 1D `r=24` slice), test whether $\Delta_{\text{inv},95}(\delta=0.67) \le 0.05$ nats (reported honestly regardless of outcome, including both `1D n=40` and `2D joint width-cluster` bounds and unconstrained sign of $\hat{B}$).
