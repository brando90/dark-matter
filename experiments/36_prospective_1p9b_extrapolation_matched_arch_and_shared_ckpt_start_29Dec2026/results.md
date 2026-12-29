# Experiment 36 Live Results: Realistic Correlated-Branch Calibration (`n_rep=200`), Prospective Billion-Scale (`1.40B` / `1.90B`) Extrapolation, Shared-Checkpoint Fixed-Warmup Data Repetition (`36` Endpoints), and Matched `7`-Width Dense-vs-Causal-Conv Interaction (`84` Runs)

**Status:** RUNNING (started 12-29-2026 13:42 CST; `PREREG.md` frozen on `origin/main` prior to execution)
**Last updated:** 12-29-2026 13:42 CST
**Preregistration:** [PREREG.md](PREREG.md)

## Phase Table

| Phase | Scope | Target Count | Status |
|---|---|---:|---|
| 0. Pre-registration | Commit & push `PREREG.md` (with OSF/AsPredicted draft & ICML 2027 form answer) before execution | 1 / 1 | DONE |
| 1. Pillar 36A | Realistic heteroskedastic + $3\times 3$ correlated-branch calibration (`DGP-35` & `DGP-Porian`) | 200 / 200 replicates | PENDING |
| 2. Pillar 36B | Prospective unseen-scale extrapolation: OpenLM `1.40B` (`3` corpora), StripedHyena `1.90B` (`26` runs), `E5` P1$\to$P2, Porian `w<=480 -> tuned 640/832` | 4 sub-studies | PENDING |
| 3. Pillar 36C-1 | Shared-checkpoint, fixed-`100`-warmup, matched-`120`-cooldown data-repetition GPU runs (`mps` `bfloat16`) | 36 endpoints (`12` trunks) | PENDING |
| 4. Pillar 36C-2 | Matched `7`-width exact-cubic (`w=32..128`, $G=7$, $128$ states) `dense` vs. `causal_conv` $\times$ `{tied, untied}` $\times$ `3` paired seeds (`mps` `bfloat16`) | 84 GPU runs | PENDING |
| 5. Verification & QA | `pytest` (`test_exp36.py`), ICML 2027 `<=8p` PDF, `mega_tech_report.pdf`, Ranked `README.md`, Companion Google Doc, Dual-Family QA | All gates | PENDING |

**TLDR-end:** [dark-matter: Exp 36] Pre-registration `PREREG.md` locked and pushed prior to execution; launching Pillars 36A, 36B, and 36C (`120` uniform-GPU endpoints).
