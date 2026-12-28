# Experiment 34 Live Results: Data-Repetition Arm (60 Runs) & Causal-Conv Continuous $c$ Profile (30 Runs)

**Status:** STAGED / LAUNCHING (started 12-28-2026 13:55 CST)
**Last updated:** 12-28-2026 13:55 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs (empty GPUs only)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp34.py`, `jobs.json` | — | DONE |
| Part 34A | 4 widths × 3 matched-(bs,lr) arms × 5 seeds | 0 / 60 | PENDING |
| Part 34B | 5 smooth widths × {tied, untied} × 3 seeds (`NonAttentionCausalConvLM`) | 0 / 30 | PENDING |
| Analysis & Verification | `run_exp34.py`, continuous $c$ profile + $B=1{,}000$ CI | — | PENDING |

**TLDR-end:** [dark-matter: Exp 34] Preregistered and staged 90 controlled RTX A4000 runs (60 data-repetition + 30 causal-conv continuous-c); launching on empty `mercury2` GPUs.
