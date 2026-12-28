# Experiment 35 Live Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** STAGED / QUEUED AFTER EXP 34 (started 12-28-2026 13:55 CST)
**Last updated:** 12-28-2026 13:55 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs (empty GPUs only)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py`, `jobs.json` | — | DONE |
| GPU Training | 8 widths (`w=64..288`) × 5 seeds, WSD cooldowns at `r ∈ {12, 24, 36}` (`S ∈ {1104, 2208, 3312}`) | 0 / 40 | PENDING |
| Analysis & Verification | `run_exp35.py` (unanchored $\Delta_{\text{inv},95}$, wild-cluster LRT, $c=0$ vs $c=1$) | — | PENDING |

**TLDR-end:** [dark-matter: Exp 35] Preregistered and staged 40 deconfounded matched-$D/N_{\text{nonemb}}$ constant-steps WSD runs (120 `(N, D)` evaluations); queued on empty `mercury2` GPUs immediately after Exp 34.
