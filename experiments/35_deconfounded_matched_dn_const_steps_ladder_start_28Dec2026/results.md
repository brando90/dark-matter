# Experiment 35 Live Results: Deconfounded Matched-$D/N_{\text{nonemb}}$ + Controlled-Steps Ladder (8 Widths × 5 Seeds × 3 Budgets)

**Status:** RUNNING (started 12-28-2026 14:53 CST; prereg commit `2c4392e`)
**Last updated:** 12-28-2026 15:48 CST
**Preregistration:** [PREREG.md](PREREG.md)
**Hardware:** SNAP `mercury2` RTX A4000 GPUs `0, 1, 3, 8, 9` (`tmux` sessions `dm_exp3435_g0/g1/g3/g8/g9`; 84%–94% GPU util, `0` failures)

## Phase Tracker

| Phase | Scope | Runs | Status |
|---|---|---:|---|
| Setup & Prereg | `PREREG.md`, `train_exp35.py`, `run_exp35.py` (`2c4392e`) | — | DONE |
| GPU Training | 8 widths (`w=64..288`) × 5 seeds, WSD cooldowns at `r ∈ {12, 24, 36}` (`S ∈ {1104, 2208, 3312}`) | 5 / 40 (`w=288` 5/5 done, `w=256` 5/5 active, `0` failed) | IN PROGRESS |
| Analysis & Verification | `run_exp35.py` (unanchored $\Delta_{\text{inv},95}$, wild-cluster LRT, $c=0$ vs $c=1$) | — | PENDING |

### Interim `w=288` (`N_0 = 8.958M`, `5/5` seeds, `2875–2899s` each)
- `r=12 (S=1104)`: mean `5.1562`, SD `0.0306`
- `r=24 (S=2208)`: mean `4.8489`, SD `0.0146` (`SE 0.0065`)
- `r=36 (S=3312)`: mean `4.7364`, SD `0.0088` (`SE 0.0039`)

**TLDR-end:** [dark-matter: Exp 35] `5/40` complete (`w=288` 5/5 done, `r36 SD=0.0088`, `r24 SD=0.0146`); all 5 `w=256` seeds running cleanly on `mercury2` GPUs `0, 1, 3, 8, 9` (`0` failures).
