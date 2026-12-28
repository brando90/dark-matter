# Experiment 34 Live Results: Data-Repetition Arm (60 Runs) & Causal-Conv Continuous $c$ Profile (30 Runs)

**Status:** RUNNING (started 12-28-2026 13:46 CST; prereg commit `2c4392e`)
**Last updated:** 12-28-2026 13:49 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs `1, 8, 9` (`tmux` sessions `dm_exp3435_g1`, `dm_exp3435_g8`, `dm_exp3435_g9`, verified 86%–97% GPU util)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp34.py`, `run_exp34.py` (`2c4392e`) | — | DONE |
| Part 34A | 4 widths × 3 matched-(bs,lr) arms × 5 seeds | 1 / 60 | IN PROGRESS |
| Part 34B | 5 smooth widths × {tied, untied} × 3 seeds (`NonAttentionCausalConvLM`) | 0 / 30 | IN PROGRESS |
| Analysis & Verification | `run_exp34.py`, continuous $c$ profile + $B=1{,}000$ CI | — | PENDING |

**TLDR-end:** [dark-matter: Exp 34] Running 90 controlled RTX A4000 runs on `mercury2` GPUs `1, 8, 9` (86%–97% util; first run `p34a_w128_A_short_1x_s0` done `val=6.8360` in `62.2s`).
