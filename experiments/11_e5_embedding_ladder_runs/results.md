# E5 results (2026-11-30)

**Dark matter is Rylan's one question: why do the tiniest models live off the scaling curve, and what correction brings them back?
E5 tests the embedding-accounting answer (N = N_nonemb + c N_emb) on a ladder we train.**

Status, 2026-11-30 10:20 PST: **phase 1 partly collected: 85 of 92 const rows (424 evals incl. cool legs and the bpe50k control). Interim c statement only, no dark-matter verdict (P3 needs phase 2).**
Harness and model: analysis code and run by ub9sc (Claude Code, claude-sonnet-5-5); training `train.py` on Sherlock L40S (pool job array 53727060, 20 tasks x 6 h; tasks 0-6 hit the 6 h limit, 7-19 completed). Host of analysis: the agent's Linux machine. The 7 missing rows (111, 134, 158, 165 no result; 117, 141, 160 resumable) are resubmitted as Slurm array 54186174 (3 h, running 10:20, not finished).

## Phase 1 result on 85 rows (`out/phase1_85rows/analysis.md`, 1,000 bootstrap refits)
- **Gate G1 passes:** untied-50k seed mean 4.732 at w128 (window [4.695, 4.795]) and 4.561 at w160 (window [4.501, 4.601]), 3 seeds each. w224/w288/w320 sit 0.03-0.035 below Porian (raw, offset about 0.05 expected). G2 (w480) needs phase 2.
- **c is near zero.** Primary (const leg, D/N=20, 30 seed-mean points): M2 c = 0.015, 95% set [0.007, 0.025] (one interval, P1 holds); M1 c = 0.016, set [0.005, 0.030]. Replication (cool@20, 28 points): M2 c = 0.012, M1 c = 0.014. So embedding parameters count about 1-2% of a body parameter in N under both models.
- **No second-term detection (P2 fails).** Wald z(B) = 1.38, dBIC (M1 minus M2) = 0.41 (replication -1.13). The bootstrap reads z = 12.0 and 95% [0.063, 0.087], which disagrees with the Wald read: M2's beta sits at 4.07 (alpha + 4.0, the edge of the profile grid), i.e. B n^-beta only absorbs the smallest bodies, so the bootstrap z is not a detection and should not be read as one.
- **T0 (untied minus tied, nats, paired by seed):** about 0 at 8k vocab (-0.016 to -0.005, all intervals contain 0); +0.006 to +0.02 at 32k/50k, significant at w160-50k (+0.012), w288-50k (+0.022), w320 (+0.011 to +0.012).
- **Tokenizer control:** one pair (w128 tied seed 0): own bpe50k 4.674 vs neox 4.728 (-0.054); not fitted.
- **P3 (reverse ladder):** not run, needs phase 2 (N_nonemb >= 17.7M).
- Caveat: 7 of 92 rows missing (cells with 2 or 1 seeds: w224-50k untied/tied pairs 2, w288-32k pair 1), so the fits use seed means over fewer seeds there.

## What is verified (analysis code, before any real data)
Analysis code written by ub9sc (Claude Code, model claude-sonnet-5-5) on 2026-11-30; it runs the PREREG analysis (DM-4 addendum, Amendments 1-2).
Controls on synthetic ladders in `train.py`'s result.json format (30 points: 5 bodies x 3 vocab x tied/untied, 3 seeds, noise sd 0.006
per seed; true c = 0.4; `verify_out/verify.txt`, 100 bootstrap refits):
- Positive control (second term B = 3.0, beta 1.1): M2 c = 0.398, 95% set [0.399, 0.401] contains the true 0.4; Wald z(B) = 4.60, dBIC = 86.8, bootstrap z = 8.77: second term detected.
- Null control (B = 0): Wald z(B) = 0.08, dBIC = -4.57, bootstrap z = 1.60: P2 fails as it must; M1's c = 0.396, 95% set [0.39, 0.40] contains the true 0.4.
- Smoke: the 90 evals of the four exploratory A4000 result folders (run before Amendment 2) load; T0 and G1 run on them.
These are tests of the code on made-up numbers, not results about models.

## Phase 1 (training: `train.py` on Sherlock L40S)
Raw result.json of the 85 finished rows: `raw/phase1/run<idx>/result.json`. Full tables: `out/phase1_85rows/analysis.md` and `analysis.json`; a no-bootstrap copy is in `out/phase1_interim_85rows/`.

## Next
1. When Slurm 54186174 ends: `collect.sh 1 $SCRATCH/dm4/phase1 raw` on Sherlock, copy down, rerun `analyze.py --runs raw/phase1 --out out/phase1 --nboot 1000` on all 92 rows.
2. Phase 2 (20 rows, widths 384-704, about 95 L40S-h) only after Brando confirms its GPU-hours; it also gives G2 and P3.
