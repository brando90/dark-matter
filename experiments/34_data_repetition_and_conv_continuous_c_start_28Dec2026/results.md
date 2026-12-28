# Experiment 34 Live Results: Data-Repetition Arm (60 Runs) & Causal-Conv Continuous $c$ Profile (30 Runs)

**Status:** RUNNING (started 12-28-2026 13:46 CST; prereg commit `2c4392e`)
**Last updated:** 12-28-2026 14:01 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs `1, 8, 9` (`tmux` sessions `dm_exp3435_g1`, `dm_exp3435_g8`, `dm_exp3435_g9`, verified 96%–97% GPU util, `0` failures)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp34.py`, `run_exp34.py` (`2c4392e`) | — | DONE |
| Part 34A + 34B (interleaved) | 60 data-rep + 30 causal-conv runs | 19 / 90 (`0` failed) | IN PROGRESS |
| Analysis & Verification | `run_exp34.py`, continuous $c$ profile + $B=1{,}000$ CI | — | PENDING |

**TLDR-end:** [dark-matter: Exp 34] Running cleanly on `mercury2` RTX A4000 GPUs `1, 8, 9` (96%–97% util): `19/90` complete (`0` failures).
