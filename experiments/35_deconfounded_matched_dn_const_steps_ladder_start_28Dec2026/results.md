# Experiment 35 Live Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** RUNNING (started 12-28-2026 14:53 CST; prereg commit `2c4392e`)
**Last updated:** 12-28-2026 16:34 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs `0, 1, 3, 8, 9` (`tmux` sessions `dm_exp3435_g0/g1/g3/g8/g9`; 90%–98% GPU util, `0` failures)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py`, `run_exp35.py` (`2c4392e`) | — | DONE |
| GPU Training | 8 widths (`w=64..288`) × 5 seeds, WSD cooldowns at `r ∈ {12, 24, 36}` (`S ∈ {1104, 2208, 3312}`) | 15 / 40 (`w=288, 256, 224` done, `w=192` active, `0` failed) | IN PROGRESS |
| Analysis & Verification | `run_exp35.py` (unanchored $\Delta_{\text{inv},95}$, wild-cluster LRT, $c=0$ vs $c=1$) | — | PENDING |

### Interim Completed Widths (`5/5` seeds each)
- `w=288` (`8.958M`): `r12 5.1562 (SD 0.0306)`, `r24 4.8489 (SD 0.0146)`, `r36 4.7364 (SD 0.0088)`
- `w=256` (`6.226M`): `r12 5.2966 (SD 0.0289)`, `r24 4.9790 (SD 0.0188)`, `r36 4.8638 (SD 0.0179)`
- `w=224` (`4.265M`): `r12 5.5612`, `r24 5.1571`, `r36 5.0259` (`954–960s` each)

**TLDR-end:** [dark-matter: Exp 35] `15/40` complete (`w=288, 256, 224` all `5/5` done, `0` failures); `w=192` running on `mercury2` GPUs `0, 1, 3, 8, 9` (~15 min to `40/40`).
