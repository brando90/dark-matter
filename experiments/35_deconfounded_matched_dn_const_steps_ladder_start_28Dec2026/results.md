# Experiment 35 Live Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** RUNNING (started 12-28-2026 14:53 CST; prereg commit `2c4392e`)
**Last updated:** 12-28-2026 15:21 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs `0, 1, 3, 8, 9` (`tmux` sessions `dm_exp3435_g0/g1/g3/g8/g9`; 96%–100% GPU util; all 5 `w=288` seeds active first, `0` failures)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py`, `run_exp35.py` (`2c4392e`) | — | DONE |
| GPU Training | 8 widths (`w=64..288`) × 5 seeds, WSD cooldowns at `r ∈ {12, 24, 36}` (`S ∈ {1104, 2208, 3312}`) | 0 / 40 (`5` `w=288` active, `0` failed) | IN PROGRESS |
| Analysis & Verification | `run_exp35.py` (unanchored $\Delta_{\text{inv},95}$, wild-cluster LRT, $c=0$ vs $c=1$) | — | PENDING |

**TLDR-end:** [dark-matter: Exp 35] Running cleanly on 5 `mercury2` RTX A4000 GPUs (`0, 1, 3, 8, 9`, 96%–100% util); all 5 largest `w=288` seeds in progress (`0` failures).
